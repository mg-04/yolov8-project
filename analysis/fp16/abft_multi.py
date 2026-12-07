#!/afs/ece.cmu.edu/usr/mgong2/.pyenv/versions/3.11.9/bin/python3
"""ABFT row checksum under multi-bit faults, exact arithmetic.

Flips 1-16 accumulator bits, scattered across rows or all in one row, and
reports how often the checksum flags them.

Usage:  ./abft_multi.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "coco-val2017-sub127.yaml")
PT = os.path.join(ROOT, "yolov8n.pt")

import numpy as np, torch
import fi_lib
from ultralytics import YOLO
rng=np.random.default_rng(0)
LAYER='model.15.m.0.cv1.conv'
core=YOLO(PT).model.eval().float(); det=fi_lib.make_detector(core,device='cpu')
imgs=fi_lib.dataset_images(DATA,4)
mod=dict(core.named_modules())[LAYER]; k=mod.kernel_size[0]
cap={'a':[]}
h=mod.register_forward_hook(lambda m,i,o: cap['a'].append(i[0].detach().numpy()[0][:,:24,:24].astype(np.float64)) if len(cap['a'])<1 else None)
for p in imgs[:1]: det(p)
h.remove()
W=core.state_dict()[LAYER+'.weight'].detach().numpy().astype(np.float16).astype(np.float64)
B=W.reshape(W.shape[0],-1).T
a=cap['a'][0]; C_,H,Wd=a.shape
A=np.array([a[:,y-k//2:y+k//2+1,x-k//2:x+k//2+1].ravel()
            for y in range(k//2,H-k//2) for x in range(k//2,Wd-k//2)])[:128]
C0=A@B; P,Cout=C0.shape
chk=A@B.sum(1)                                   # row checksum reference
print(f"{LAYER}  C({P}x{Cout})  row checksum, EXACT arithmetic (fixed-point proxy)\n")

def flip_bits(C, sites):
    Cf=C.copy()
    for (r,c,b) in sites:
        v=np.float32(Cf[r,c]).view(np.uint32) ^ np.uint32(1<<b)
        Cf[r,c]=np.float32(v.view(np.float32))
    return Cf

def run(nflip, same_row, trials=3000, tau=0.0):
    anyd=alld=0
    for _ in range(trials):
        r0=int(rng.integers(P))
        sites=[]
        for _ in range(nflip):
            r = r0 if same_row else int(rng.integers(P))
            sites.append((r,int(rng.integers(Cout)),int(rng.integers(16,31))))
        Cf=flip_bits(C0,sites)
        if not np.all(np.isfinite(Cf)): continue
        d=np.abs(Cf.sum(1)-chk)
        rows_hit={s[0] for s in sites}
        flagged={i for i in rows_hit if d[i]>tau}
        anyd += len(flagged)>0
        alld += len(flagged)==len(rows_hit)
    return 100*anyd/trials, 100*alld/trials

print(f"{'flips':>6} | {'scattered rows':>22} | {'all in ONE row':>22}")
print(f"{'':>6} | {'any':>10}{'all':>12} | {'any':>10}{'all':>12}")
for nf in [1,2,3,4,8,16]:
    a1,b1=run(nf,False); a2,b2=run(nf,True)
    print(f"{nf:>6} | {a1:>9.2f}%{b1:>11.2f}% | {a2:>9.2f}%{b2:>11.2f}%")
print("\n'any' = at least one corrupted row flagged.  'all' = every corrupted row flagged.")
print("Bits 16-30 of the FP32 accumulator (exponent + high mantissa) are flipped.")
