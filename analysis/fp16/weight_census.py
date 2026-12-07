#!/afs/ece.cmu.edu/usr/mgong2/.pyenv/versions/3.11.9/bin/python3
"""Exhaustive FP16 weight-exponent census across detector checkpoints.

../sentry/coverage_census.py asks what a per-unit bound catches in FP32. This
asks a narrower question in FP16, the format the chip actually uses: is there an
exponent bit that NO trained weight ever sets?

If one exists it is a check with zero stored metadata and no accuracy cost --
a correct weight cannot set a bit it never had -- so it costs one AND gate and
cannot itself be corrupted, unlike a bound table that has to be TMR'd.

Only 0->1 flips are counted. A 1->0 exponent flip shrinks the weight, which is
benign; the damaging direction is the one that explodes it.

Usage:  ./weight_census.py [model.pt ...]     (default: all checkpoints present)
"""
import os, sys, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT = ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x",
           "yolov9e", "yolov10x", "yolo11x", "rtdetr-l"]


def census(path):
    m = torch.load(path, map_location="cpu", weights_only=False)["model"].float().state_dict()
    tot = np.zeros(5, np.int64)      # damaging flips per exponent bit
    glob = np.zeros(5, np.int64)     # caught by the free global forbidden-bit test
    tab = np.zeros(5, np.int64)      # caught only by a per-output-channel emax
    ch = bad = nw = 0
    for k, v in m.items():
        if not k.endswith(".weight") or v.ndim != 4:
            continue
        w = v.detach().numpy().astype(np.float16)
        oc = w.shape[0]
        e = ((w.reshape(oc, -1).view(np.uint16)) >> 10) & 0x1F
        live = e != 0                                    # drop zeros and subnormals
        nw += int(live.sum())
        emax = np.where(live, e, 0).max(axis=1)
        ch += oc
        bad += int((((np.where(live, e, 0) >> 4) & 1).any(axis=1)).sum())
        for b in range(5):
            cand = live & ((e & (1 << b)) == 0)
            if not cand.any():
                continue
            ep = e | (1 << b)
            tot[b] += int(cand.sum())
            g = cand & (((ep >> 4) & 1) == 1)
            glob[b] += int(g.sum())
            tab[b] += int((cand & ~g & (ep > emax[:, None])).sum())
    return ch, bad, nw, tot, glob, tab


def main():
    models = sys.argv[1:] or DEFAULT
    print(f"{'model':<12} {'weights':>12} {'channels':>9} {'|w|>=2 chans':>13} "
          f"{'free gate':>10} {'+table':>8} {'missed':>8}")
    agg = None
    for name in models:
        p = os.path.join(ROOT, name if name.endswith(".pt") else name + ".pt")
        if not os.path.exists(p):
            continue
        ch, bad, nw, tot, glob, tab = census(p)
        T, G, B = tot.sum(), glob.sum(), tab.sum()
        print(f"{os.path.basename(p)[:-3]:<12} {nw:>12,} {ch:>9,} {bad:>13} "
              f"{100*G/T:>9.2f}% {100*B/T:>7.2f}% {100*(T-G-B)/T:>7.2f}%")
        agg = (tot, glob, tab) if agg is None else tuple(a + b for a, b in zip(agg, (tot, glob, tab)))
    if agg is None:
        return
    tot, glob, tab = agg
    print(f"\nper-bit, all models pooled ({tot.sum():,} damaging 0->1 flips)")
    print(f"{'bit':>4} {'magnitude':>10} {'flips':>14} {'free gate':>12} {'+table':>12} {'missed':>12}")
    for b in [4, 3, 2, 1, 0]:
        print(f"{b:>4} {'2^' + str(2**b):>10} {tot[b]:>14,} {glob[b]:>12,} "
              f"{tab[b]:>12,} {tot[b]-glob[b]-tab[b]:>12,}")


if __name__ == "__main__":
    main()
