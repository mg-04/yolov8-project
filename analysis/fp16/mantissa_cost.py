#!/afs/ece.cmu.edu/usr/mgong2/.pyenv/versions/3.11.9/bin/python3
"""Accuracy cost of stealing the low n mantissa bits of every conv weight.

No faults injected. The stolen bits are zeroed, rounded away, or randomised;
truncation biases every weight downward and overstates the cost, so compare
all three. Verdicts are fi_lib.outcome against the unmodified FP16 model.

Usage:  ./mantissa_cost.py [n_images]
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "coco-val2017-sub127.yaml")
PT = os.path.join(ROOT, "yolov8n.pt")

import collections
import numpy as np, torch
import fi_lib
from ultralytics import YOLO
imgs=fi_lib.dataset_images(DATA,int(sys.argv[1]) if len(sys.argv)>1 else 127)
rng=np.random.default_rng(0)
def build(n,mode):
    core=YOLO(PT).model.eval().float()
    nw=0
    with torch.no_grad():
        for _,m in core.named_modules():
            if isinstance(m,torch.nn.Conv2d):
                r=m.weight.detach().numpy().astype(np.float16).view(np.uint16).astype(np.uint32)
                nw+=r.size
                if n:
                    lo=(1<<n)-1; hi=0xFFFF ^ lo
                    if mode=='trunc': r=r & hi
                    elif mode=='round': r=(r+(1<<(n-1))) & hi
                    elif mode=='rand': r=(r & hi) | rng.integers(0,lo+1,r.shape,dtype=np.uint32)
                m.weight.copy_(torch.from_numpy(r.astype(np.uint16).view(np.float16).astype(np.float32)))
    return core.to('cuda'),nw
core,nw=build(0,None); det=fi_lib.make_detector(core,device='cuda')
base={p:det(p) for p in imgs}; print('weights touched',nw,'gold dets',sum(len(v[0]) for v in base.values()))
for n in (2,5):
    for mode in ('trunc','round','rand'):
        core,_=build(n,mode); det=fi_lib.make_detector(core,device='cuda')
        v=collections.Counter(); lost=ph=cf=0
        for p in imgs:
            d,nn,ni=det(p); o=fi_lib.outcome(base[p][0],d,nn,ni)
            v[o[0]]+=1; lost+=o[2]; ph+=o[3]; cf+=o[4]
        print(n,mode,dict(v),'lost',lost,'phantom',ph,'flip',cf)
