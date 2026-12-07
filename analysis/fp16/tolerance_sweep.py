#!/afs/ece.cmu.edu/usr/mgong2/.pyenv/versions/3.11.9/bin/python3
"""How large an output error each conv layer tolerates before detections change.

Any claim that a protection scheme is "too leaky" is meaningless without this
number. A detector only has to be tighter than the network's own tolerance, and
the activation-clipping literature reports coverage against injected faults
rather than against measured tolerance -- so nobody publishes the denominator.

Perturbs one element of one conv's OUTPUT by a multiple of that layer's median
|y| and classifies the result with fi_lib.outcome(). Reports the fraction of
image-site pairs that stop being `masked`.

Errors are injected through the core model, not YOLO.predict(): a hook added
after predict() lands on the AutoBackend's private copy and silently never
fires, which reads as perfect fault tolerance.

Usage:  ./tolerance_sweep.py [--images N] [--sites N] [--layers all|picked]
                             [--out CSV] [--device cuda|cpu]
"""
import argparse, csv, os, sys, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import fi_lib                                                    # noqa: E402
from ultralytics import YOLO                                     # noqa: E402

DATA = "coco-val2017-sub127.yaml"
MAG = [1, 3, 10, 30, 100, 300, 1000, 3000]
WANT = [27, 64, 144, 256, 288, 576, 1152, 2304]     # representative fan-ins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=64)
    ap.add_argument("--sites", type=int, default=4)
    ap.add_argument("--layers", default="all", choices=["all", "picked"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "fp16_tolerance.csv"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    imgs = fi_lib.dataset_images(os.path.join(ROOT, DATA), a.images)
    core = YOLO(os.path.join(ROOT, "yolov8n.pt")).model.eval().float().to(a.device)
    detect = fi_lib.make_detector(core, device=a.device)
    convs = [(n, m) for n, m in core.named_modules() if isinstance(m, torch.nn.Conv2d)]
    info = [(n, m.in_channels * m.kernel_size[0] * m.kernel_size[1]) for n, m in convs]
    if a.layers == "picked":
        sel = []
        for w in WANT:
            c = min(info, key=lambda t: (abs(t[1] - w), t[0]))
            if c[0] not in [s[0] for s in sel]:
                sel.append(c)
    else:
        sel = info
    cmap = dict(convs)

    scale, shape = {}, {}
    hs = []
    for n, _ in sel:
        def f(mod, inp, out, n=n):
            scale.setdefault(n, []).append(float(out.detach().abs().median()))
            shape[n] = tuple(out.shape)
        hs.append(cmap[n].register_forward_hook(f))
    for p in imgs[:4]:
        detect(p)
    for h in hs:
        h.remove()
    scale = {k: float(np.median(v)) for k, v in scale.items()}

    gold = {p: detect(p) for p in imgs}
    rng = np.random.default_rng(0)
    rows = []
    print(f"{len(sel)} layers x {len(MAG)} magnitudes x {a.images} images x {a.sites} sites "
          f"= {len(sel)*len(MAG)*a.images*a.sites:,} inferences on {a.device}\n")
    print(f"{'layer':<26}{'N':>6}{'scale':>9}  " + "".join(f"{str(m)+'x':>7}" for m in MAG))
    for n, N in sel:
        if n not in scale:
            continue
        _, C, H, W = shape[n]
        sites = [(int(rng.integers(C)), int(rng.integers(H)), int(rng.integers(W)))
                 for _ in range(a.sites)]
        st = {"mag": 0.0, "site": sites[0]}

        def post(mod, inp, out, st=st, sc=scale[n]):
            if st["mag"] > 0:
                c, y, x = st["site"]
                o = out.clone()
                o[0, c, y, x] += st["mag"] * sc
                return o
        h = cmap[n].register_forward_hook(post)
        res = []
        for mg in MAG:
            st["mag"] = mg
            bad = tot = 0
            for s in sites:
                st["site"] = s
                for p in imgs:
                    d, nn, ni = detect(p)
                    g, _, _ = gold[p]
                    cat = fi_lib.outcome(g, d, nn, ni)
                    tot += 1
                    if (cat[0] if isinstance(cat, tuple) else cat) != "masked":
                        bad += 1
            res.append(100 * bad / tot)
            rows.append(dict(layer=n, fan_in=N, scale=round(scale[n], 6),
                             magnitude=mg, n_trials=tot, pct_changed=round(res[-1], 3)))
        h.remove()
        print(f"{n:<26}{N:>6}{scale[n]:>9.3g}  " + "".join(f"{v:>6.0f}%" for v in res), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nwrote {a.out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
