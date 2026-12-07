#!/afs/ece.cmu.edu/usr/mgong2/.pyenv/versions/3.11.9/bin/python3
"""Interval-arithmetic shadow datapath: how coarse can it be and still detect?

CosmIC (Tang et al., HPEC 2025) checks an FFT with a reduced-precision interval
copy. It works there because a twiddle is a known constant in [0,1], so a
multiply does not widen the interval, and a radix-8 butterfly has 3 ops per
output. A conv has hundreds, and signed products cancel: the interval tracks
sum|p_i| while the answer is |sum p_i|, a factor of ~sqrt(N) apart. Measured at
17-33x for N=288 against sqrt(288)=17.0 for purely random signs; real conv
products cancel somewhat harder than that.

So the question is not whether the interval is numerically tight -- it is not --
but whether it is tighter than the network's own tolerance, which
tolerance_sweep.py measures. A detector's precision only has to beat the
application's, and that is a much lower bar than soundness suggests.

Two implementation notes that decide the answer:
  - the shadow accumulator must be WIDE. Rounding it to m bits makes the width
    compound multiplicatively, 3.5e12 % at m=2 over 288 taps.
  - both operands are intervals. A trained weight is not exactly representable
    in the shadow format, so unlike a twiddle it contributes width too.

Usage:  ./shadow_sim.py [--layer NAME | --all] [--positions N] [--out CSV]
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
MS = [1, 2, 3, 4, 6, 8, 10]


def rd(x, m):
    mt, ex = np.frexp(x)
    s = 2.0 ** (m + 1)
    return np.ldexp(np.floor(mt * s) / s, ex)


def ru(x, m):
    mt, ex = np.frexp(x)
    s = 2.0 ** (m + 1)
    return np.ldexp(np.ceil(mt * s) / s, ex)


def analyse(w, acts, oscale):
    """Return cancellation ratio and {m: half-width / oscale}."""
    y0 = acts @ w
    prods = acts * w[None, :]
    canc = float(np.median(np.abs(prods).sum(1)) / max(np.median(np.abs(y0)), 1e-12))
    out = {}
    for m in MS:
        wl, wu = rd(w, m), ru(w, m)
        al, au = rd(acts, m), ru(acts, m)
        c = np.stack([wl * al, wl * au, wu * al, wu * au])
        lo = rd(c.min(0), m).sum(1)          # wide (exact) shadow accumulator
        hi = ru(c.max(0), m).sum(1)
        assert np.all((y0 >= lo - 1e-9) & (y0 <= hi + 1e-9)), f"unsound at m={m}"
        out[m] = float(np.median((hi - lo) / 2) / oscale)
    return canc, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", default="model.15.m.0.cv1.conv")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--positions", type=int, default=250)
    ap.add_argument("--images", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "fp16_shadow.csv"))
    a = ap.parse_args()

    imgs = fi_lib.dataset_images(os.path.join(ROOT, DATA), a.images)
    core = YOLO(os.path.join(ROOT, "yolov8n.pt")).model.eval().float()
    detect = fi_lib.make_detector(core, device="cpu")
    convs = {n: m for n, m in core.named_modules() if isinstance(m, torch.nn.Conv2d)}
    targets = list(convs) if a.all else [a.layer]

    cap = {}

    def mk(n):
        def f(mod, inp, out):
            d = cap.setdefault(n, {"a": [], "os": []})
            if len(d["a"]) < 2:
                d["a"].append(inp[0].detach().numpy()[0][:, :26, :26].astype(np.float64))
            d["os"].append(float(out.detach().abs().median()))
        return f
    hs = [convs[n].register_forward_hook(mk(n)) for n in targets]
    for p in imgs:
        detect(p)
    for h in hs:
        h.remove()

    sd = core.state_dict()
    rows = []
    print(f"{'layer':<26}{'N':>6}{'canc':>7}  " + "".join(f"{'m'+str(m):>8}" for m in MS))
    for n in targets:
        k = convs[n].kernel_size[0]
        w = sd[n + ".weight"].detach().numpy().astype(np.float16)[0].ravel().astype(np.float64)
        pats = []
        for arr in cap[n]["a"]:
            C, H, W = arr.shape
            for y in range(k // 2, H - k // 2):
                for x in range(k // 2, W - k // 2):
                    pats.append(arr[:, y - k // 2:y + k // 2 + 1, x - k // 2:x + k // 2 + 1].ravel())
        acts = np.array(pats[:a.positions])
        if acts.size == 0 or acts.shape[1] != w.size:
            continue
        oscale = float(np.median(cap[n]["os"]))
        canc, th = analyse(w, acts, oscale)
        rows.append(dict(layer=n, fan_in=w.size, out_scale=round(oscale, 6),
                         cancellation=round(canc, 2),
                         **{f"m{m}": round(th[m], 4) for m in MS}))
        print(f"{n:<26}{w.size:>6}{canc:>7.1f}  " +
              "".join(f"{th[m]:>8.2f}" for m in MS), flush=True)

    if a.all:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nwrote {a.out}  ({len(rows)} layers)")
    print("\nThresholds are in multiples of each layer's output scale. A shadow is")
    print("adequate when its column sits below the damage onset in fp16_tolerance.csv.")


if __name__ == "__main__":
    main()
