#!/afs/ece.cmu.edu/usr/mgong2/.pyenv/versions/3.11.9/bin/python3
"""ABFT row checksum on one conv layer: mismatch with no fault, by arithmetic.

The clean mismatch is the detection threshold. Rounded accumulation needs a
tolerance; exact (fixed-point) accumulation does not.

Usage:  ./abft_threshold.py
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
np.random.seed(0)
LAYER='model.15.m.0.cv1.conv'
imgs=fi_lib.dataset_images(DATA,4)
core=YOLO(PT).model.eval().float()
det=fi_lib.make_detector(core,device='cpu')
mod=dict(core.named_modules())[LAYER]; k=mod.kernel_size[0]
cap={'a':[], 'os':[]}
def f(m,i,o):
    if len(cap['a'])<2: cap['a'].append(i[0].detach().numpy()[0][:,:26,:26].astype(np.float64))
    cap['os'].append(float(o.detach().abs().median()))
h=mod.register_forward_hook(f)
for p in imgs: det(p)
h.remove()
W=core.state_dict()[LAYER+'.weight'].detach().numpy().astype(np.float16).astype(np.float64)
B=W.reshape(W.shape[0],-1).T                       # (N, Cout)
pats=[]
for a in cap['a']:
    C,H,Wd=a.shape
    for y in range(k//2,H-k//2):
        for x in range(k//2,Wd-k//2): pats.append(a[:,y-k//2:y+k//2+1,x-k//2:x+k//2+1].ravel())
A=np.array(pats[:200]); oscale=float(np.median(cap['os']))
N,Cout=B.shape; P=A.shape[0]
print(f"{LAYER}  GEMM A({P}x{N}) @ B({N}x{Cout})   output scale={oscale:.4g}")
print(f"cancellation sum|p|/|sum p| = {np.median(np.abs(A[:,:,None]*B[None,:,:]).sum(1))/np.median(np.abs(A@B)):.1f}x\n")

def rnd(x,m):                                        # round-to-nearest at m mantissa bits
    mt,ex=np.frexp(x); s=2.0**(m+1); return np.ldexp(np.rint(mt*s)/s,ex)
def acc_dot(X,Y,m):                                  # accumulate with rounding at m bits
    if m is None: return X@Y
    out=np.zeros((X.shape[0],Y.shape[1]))
    for i in range(X.shape[1]): out=rnd(out+rnd(X[:,i:i+1]*Y[i:i+1,:],m),m)
    return out

print(f"{'accumulate':>12} {'eps':>9} | {'clean |C.1 - A.b| / scale':>26} | {'tau (p99.9)':>12} | {'min detectable err':>19}")
for name,m in [('FP16 (m=10)',10),('bf16 (m=7)',7),('FP32 (m=23)',23),('exact',None)]:
    C=acc_dot(A,B,m)
    b1=B.sum(1,keepdims=True) if m is None else rnd(B.sum(1,keepdims=True),m)
    c=acc_dot(A,b1,m)
    Cs=C.sum(1,keepdims=True) if m is None else acc_dot(C,np.ones((Cout,1)),m)
    d=np.abs(Cs-c).ravel()/oscale
    tau=np.percentile(d,99.9)
    print(f"{name:>12} {2.0**-(m+1) if m else 0:>9.2e} | med {np.median(d):>8.2e}  max {d.max():>8.2e} | "
          f"{tau:>11.3g}x | {max(tau,1e-12):>18.3g}x scale")
print("\nmin detectable error = the tolerance tau; anything smaller is indistinguishable")
print("from accumulated rounding. Compare against this layer's damage onset of 10x scale.")
