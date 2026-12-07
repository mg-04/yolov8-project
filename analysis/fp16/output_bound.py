#!/afs/ece.cmu.edu/usr/mgong2/.pyenv/versions/3.11.9/bin/python3
"""The cheap middle option: bound the MAC output's exponent, not its mantissa.

An interval shadow tracks precision and costs a fraction of the multiplier
array. ABFT costs cycles. Between them sits the cheapest thing that could
possibly work: one comparator per lane against a stored per-layer or
per-channel ceiling on |y| -- Ranger, moved from software onto the accumulator.

Metadata is trivial: 5 bits per layer is 40 bytes for all of yolov8n; 5 bits
per output channel is 3.6 KB. The question is whether the resulting detection
threshold beats the damage onset in results/fp16_tolerance.csv, and that turns
entirely on how peaked each layer's output distribution is. A bound set at the
observed maximum only fires on errors of roughly max/median x scale, so a
heavy-tailed layer gets a useless bound however cheap it is.

Usage:  ./output_bound.py [--images N] [--device cuda|cpu]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "fp16_output_bound.csv"))
    a = ap.parse_args()

    imgs = fi_lib.dataset_images(os.path.join(ROOT, DATA), a.images)
    core = YOLO(os.path.join(ROOT, "yolov8n.pt")).model.eval().float().to(a.device)
    detect = fi_lib.make_detector(core, device=a.device)
    convs = {n: m for n, m in core.named_modules() if isinstance(m, torch.nn.Conv2d)}

    acc = {}

    def mk(n):
        def f(mod, inp, out):
            o = out.detach().abs()[0]
            d = acc.setdefault(n, {"lmax": 0.0, "cmax": None, "med": []})
            d["lmax"] = max(d["lmax"], float(o.max()))
            cm = o.amax(dim=(1, 2)).cpu().numpy()
            d["cmax"] = cm if d["cmax"] is None else np.maximum(d["cmax"], cm)
            d["med"].append(float(o.median()))
        return f
    hs = [convs[n].register_forward_hook(mk(n)) for n in convs]
    for p in imgs:
        detect(p)
    for h in hs:
        h.remove()

    tol = {}
    tp = os.path.join(ROOT, "results", "fp16_tolerance.csv")
    if os.path.exists(tp):
        per = {}
        for r in csv.DictReader(open(tp)):
            per.setdefault(r["layer"], {})[float(r["magnitude"])] = float(r["pct_changed"])
        for lay, d in per.items():
            hit = [m for m in sorted(d) if d[m] >= 10.0]
            tol[lay] = hit[0] if hit else float("inf")

    rows = []
    print(f"thresholds in multiples of each layer's median |y|, {a.images} images\n")
    print(f"{'layer':<26}{'per-layer':>11}{'per-chan':>10}{'onset':>8}  {'L':>3} {'C':>3}")
    okL = okC = n = 0
    for lay in convs:
        d = acc.get(lay)
        if not d:
            continue
        med = float(np.median(d["med"]))
        if med <= 0:
            continue
        tL = d["lmax"] / med
        tC = float(np.median(d["cmax"])) / med
        on = tol.get(lay, float("inf"))
        pL = (on == float("inf")) or tL < on
        pC = (on == float("inf")) or tC < on
        okL += pL
        okC += pC
        n += 1
        rows.append(dict(layer=lay, median_y=round(med, 6),
                         thresh_layer=round(tL, 2), thresh_chan=round(tC, 2),
                         onset=("inf" if on == float("inf") else on)))
        print(f"{lay:<26}{tL:>10.1f}x{tC:>9.1f}x"
              f"{('none' if on == float('inf') else f'{on:g}x'):>8}"
              f"  {'+' if pL else '-':>3} {'+' if pC else '-':>3}")

    print(f"\n{'bound':>12}{'metadata':>12}{'layers adequate':>18}")
    print(f"{'per-layer':>12}{'40 B':>12}{str(okL)+'/'+str(n):>18}")
    print(f"{'per-channel':>12}{'3.6 KB':>12}{str(okC)+'/'+str(n):>18}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
