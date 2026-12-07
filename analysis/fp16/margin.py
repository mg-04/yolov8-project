#!/afs/ece.cmu.edu/usr/mgong2/.pyenv/versions/3.11.9/bin/python3
"""Join tolerance against shadow precision: is the checker tighter than the need?

A detector is adequate for a layer when the smallest error it can see is below
the smallest error that layer's output cannot absorb. Both sides are measured --
tolerance_sweep.py for the denominator, shadow_sim.py for the numerator -- and
this reports the ratio.

margin = damage onset / shadow threshold, both in multiples of the layer's own
output scale. margin > 1 means every damaging error is caught.

Usage:  ./margin.py [--onset PCT] [--tol CSV] [--shadow CSV]
"""
import argparse, csv, os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MS = [1, 2, 3, 4, 6, 8, 10]
AREA = {m: 2 * (m + 1) ** 2 / 121 for m in MS}      # 2 shadow mults vs one FP16 mult


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onset", type=float, default=10.0,
                    help="%% of trials changed that counts as the damage threshold")
    ap.add_argument("--tol", default=os.path.join(ROOT, "results", "fp16_tolerance.csv"))
    ap.add_argument("--shadow", default=os.path.join(ROOT, "results", "fp16_shadow.csv"))
    a = ap.parse_args()

    tol = defaultdict(dict)
    for r in csv.DictReader(open(a.tol)):
        tol[r["layer"]][float(r["magnitude"])] = float(r["pct_changed"])
    sh = {r["layer"]: r for r in csv.DictReader(open(a.shadow))}

    onset = {}
    for lay, d in tol.items():
        hit = [m for m in sorted(d) if d[m] >= a.onset]
        onset[lay] = hit[0] if hit else float("inf")

    rows = []
    for lay in sorted(sh, key=lambda L: int(sh[L]["fan_in"])):
        if lay not in onset:
            continue
        rows.append((lay, int(sh[lay]["fan_in"]), float(sh[lay]["cancellation"]),
                     onset[lay], {m: float(sh[lay][f"m{m}"]) for m in MS}))

    print(f"damage onset = first magnitude with >= {a.onset:g}% of trials changed\n")
    print(f"{'layer':<26}{'N':>6}{'canc':>6}{'onset':>8}   " +
          "".join(f"{'m'+str(m):>8}" for m in MS))
    nf = sum(1 for r in rows if r[3] == float("inf"))
    for lay, N, canc, on, th in rows:
        o = "none" if on == float("inf") else f"{on:g}x"
        marks = []
        for m in MS:
            ok = (on == float("inf")) or (th[m] < on)
            marks.append(("+" if ok else "-") + f"{th[m]:.2f}")
        print(f"{lay:<26}{N:>6}{canc:>6.0f}{o:>8}   " + "".join(f"{s:>8}" for s in marks))

    print(f"\n{'shadow m':>9}{'mult area':>11}{'layers adequate':>18}{'worst margin':>14}")
    for m in MS:
        ok = 0
        worst = float("inf")
        for lay, N, canc, on, th in rows:
            if on == float("inf"):
                ok += 1
                continue
            if th[m] < on:
                ok += 1
                worst = min(worst, on / th[m])
        w = "n/a" if worst == float("inf") else f"{worst:.1f}x"
        print(f"{'m='+str(m):>9}{AREA[m]:>10.2f}x{str(ok)+'/'+str(len(rows)):>18}{w:>14}")
    print(f"\n{nf}/{len(rows)} layers never reached the onset at any magnitude tested "
          f"(counted as adequate).")
    print("'+' = shadow threshold below the damage onset for that layer.")


if __name__ == "__main__":
    main()
