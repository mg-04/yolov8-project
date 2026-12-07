#!/afs/ece.cmu.edu/usr/mgong2/.pyenv/versions/3.11.9/bin/python3
"""Accumulator width for an exact (or small-threshold) ABFT check with FP16 operands.

Per conv layer: exponent range of weights and input activations, the largest
sum of |products| seen, the bits an exact fixed-point accumulator needs, and
the worst-case checksum mismatch if the window is truncated to W bits.

Usage:  ./acc_width.py [n_images]     -> results/fp16_acc_width.csv
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "coco-val2017-sub127.yaml")
PT = os.path.join(ROOT, "yolov8n.pt")

import math, csv
import numpy as np, torch, torch.nn.functional as F
import fi_lib
from ultralytics import YOLO
n_img=int(sys.argv[1]) if len(sys.argv)>1 else 32
imgs=fi_lib.dataset_images(DATA, n_img)
core=YOLO(PT).model.eval().float().cuda()
detect=fi_lib.make_detector(core, device="cuda")
def exps(t):
    # unbiased exponent of FP16 values (subnormals -> -14), nonzero only
    t=t.half().float().abs(); t=t[t>0]
    return torch.clamp(torch.floor(torch.log2(t)), min=-14)
st={}
def mk(n):
    def f(mod, inp, out):
        x=inp[0].detach().half().float()
        w=mod.weight.detach().half().float()
        e=exps(x)
        d=st.setdefault(n, dict(h=torch.zeros(40,dtype=torch.long), mx=0.0, os=[]))
        d['h']+=torch.bincount((e+14).long().cpu(), minlength=40)[:40]
        s=F.conv2d(x.abs().double(), w.abs().double(), None, mod.stride, mod.padding, mod.dilation, mod.groups)
        d['mx']=max(d['mx'], float(s.max()))
        d['os'].append(float(out.detach().abs().median()))
    return f
convs={n:m for n,m in core.named_modules() if isinstance(m, torch.nn.Conv2d)}
hs=[m.register_forward_hook(mk(n)) for n,m in convs.items()]
for p in imgs: detect(p)
for h in hs: h.remove()
rows=[]
for n,m in convs.items():
    d=st[n]; w=m.weight.detach()
    ew=exps(w); ewmax=int(ew.max()); ewmin=int(ew.min())
    live=np.nonzero(d['h'].numpy())[0]-14
    eamax=int(live.max()); eamin=int(live.min())
    c=np.cumsum(d['h'].numpy()); tot=c[-1]
    ea01=int(np.searchsorted(c, tot*0.001))-14   # 0.1 percentile exponent
    ew01=int(torch.quantile(ew.cpu().double().flatten()[:10_000_000], 0.001))
    N=w[0].numel()
    msb=math.floor(math.log2(d['mx']))+1
    lsb=(ewmin-10)+(eamin-10)
    exact=msb-lsb+1+3
    osc=float(np.median(d['os']))
    thr={W: 8*N*2.0**(msb-W)/osc for W in (24,32,40,48)}
    rows.append(dict(layer=n,N=N,ew_min=ewmin,ew_p01=ew01,ew_max=ewmax,ea_min=eamin,ea_p01=ea01,ea_max=eamax,
                     acc_msb=msb,exact_bits=exact,out_scale=osc,**{f"thr_W{W}":thr[W] for W in thr}))
wr=csv.DictWriter(open(os.path.join(ROOT,"results","fp16_acc_width.csv"),"w",newline=""), fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
print(f"{'layer':<28}{'N':>5} {'ew[min,p.1,max]':>16} {'ea[min,p.1,max]':>16} {'msb':>4} {'exact':>6} {'thrW24':>9} {'thrW32':>9} {'thrW40':>9}")
for r in rows:
    print(f"{r['layer']:<28}{r['N']:>5} {str([r['ew_min'],r['ew_p01'],r['ew_max']]):>16} {str([r['ea_min'],r['ea_p01'],r['ea_max']]):>16} {r['acc_msb']:>4} {r['exact_bits']:>6} {r['thr_W24']:>9.1e} {r['thr_W32']:>9.1e} {r['thr_W40']:>9.1e}")
ex=np.array([r['exact_bits'] for r in rows])
print("exact bits: min %d median %d max %d"%(ex.min(),np.median(ex),ex.max()))
for W in (24,32,40,48):
    t=np.array([r[f'thr_W{W}'] for r in rows]); print(f"W={W}: worst threshold {t.max():.2e} x out_scale, median {np.median(t):.2e}")
