#!/afs/ece.cmu.edu/usr/mgong2/.pyenv/versions/3.11.9/bin/python3
"""Per-layer FP16 activation-exponent census, and what a bound catches there.

The companion to weight_census.py, and the reason the chip does NOT bound-check
its activation region. Weights are fixed, so a bound on them is exact and free.
Activations are data-dependent, so the bound is an estimate from a sample --
loose enough to leak, or tight enough to clip legitimate values on unseen input.

Reports, per conv layer: the union of exponent bits ever set, the spread, and
the detection rate of a Ranger-style bound set at the observed per-layer max.

Hooks are registered on the core model through fi_lib.make_detector. Going
through YOLO.predict() would orphan them -- see the note in fi_lib.

Usage:  ./act_census.py [n_images]
"""
import os, sys, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import fi_lib                                                    # noqa: E402
from ultralytics import YOLO                                     # noqa: E402

DATA = "coco-val2017-sub127.yaml"


def main():
    n_img = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    imgs = fi_lib.dataset_images(os.path.join(ROOT, DATA), n_img)
    core = YOLO(os.path.join(ROOT, "yolov8n.pt")).model.eval().float()
    detect = fi_lib.make_detector(core, device="cpu")

    hist = {}

    def mk(name):
        def f(mod, inp, out):
            e = ((inp[0].detach().numpy().astype(np.float16).ravel().view(np.uint16)) >> 10) & 0x1F
            hist[name] = hist.get(name, np.zeros(32, np.int64)) + np.bincount(e, minlength=32)
        return f

    hs = [m.register_forward_hook(mk(n))
          for n, m in core.named_modules() if isinstance(m, torch.nn.Conv2d)]
    for p in imgs:
        detect(p)
    for h in hs:
        h.remove()

    gmask = 0
    for h in hist.values():
        for e in np.nonzero(h)[0]:
            if e:
                gmask |= int(e)
    forbidden = [b for b in range(5) if not (gmask >> b) & 1]
    print(f"images {len(imgs)}   conv layers {len(hist)}")
    print(f"global union of activation exponents: 0b{gmask:05b}   "
          f"forbidden bits: {forbidden or 'NONE'}")

    b4 = sum(1 for h in hist.values()
             if not any(((e >> 4) & 1) and h[e] for e in range(1, 32)))
    spreads = []
    tot = np.zeros(5, np.int64)
    caught = np.zeros(5, np.int64)
    for h in hist.values():
        live = np.nonzero(h)[0]
        live = live[live != 0]
        if live.size == 0:
            continue
        emax = int(live.max())
        spreads.append(emax - int(live.min()))
        for e in live:
            n = int(h[e])
            for b in range(5):
                if (e >> b) & 1:
                    continue
                tot[b] += n
                if (int(e) | (1 << b)) > emax:
                    caught[b] += n
    print(f"layers where activation bit 4 is never set: {b4}/{len(hist)}")
    print(f"per-layer exponent spread: min {min(spreads)}  "
          f"median {int(np.median(spreads))}  max {max(spreads)}\n")
    print(f"{'bit':>4} {'magnitude':>10} {'0->1 flips':>16} {'caught by per-layer emax':>26} {'missed':>16}")
    for b in [4, 3, 2, 1, 0]:
        print(f"{b:>4} {'2^' + str(2**b):>10} {tot[b]:>16,} "
              f"{caught[b]:>18,} ({100*caught[b]/max(tot[b],1):5.1f}%) {tot[b]-caught[b]:>15,}")
    T, C = tot.sum(), caught.sum()
    print(f"\nper-layer bound: caught {100*C/T:.2f}%   missed {100*(T-C)/T:.2f}%")


if __name__ == "__main__":
    main()
