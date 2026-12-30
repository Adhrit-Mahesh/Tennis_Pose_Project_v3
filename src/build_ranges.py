"""
build_ranges.py
Learns what "normal" looks like from the pro swings, and how noisy each measurement is.
Run from the project folder:  python src/build_ranges.py

  low / high = the middle 80% of pros
  noise      = how much the number changes when the same player does the same shot twice (THETIS)
"""
import json
from pathlib import Path

import numpy as np

from coach import CHECKS, RANGES
from features import clean, find_contact
from measure import measure

DATA = Path(__file__).resolve().parent.parent / "data"


def load(name):
    z = np.load(DATA / f"{name}.npz")
    out, start = [], 0
    for m in z["meta"]:
        n = int(m[5])
        P = clean(z["world"][start:start + n], m[4])
        start += n
        c = int(m[6]) if name == "pro_full_pose" else find_contact(P)
        out.append(dict(id=m[0], shot=m[1], group=m[2], angle=m[3], m=measure(P, c, m[1])))
    return out


def ranges_from(pros, noise):
    R = {}
    for shot, checks in CHECKS.items():
        R[shot] = {}
        for name, _ in checks:
            v = [p["m"][name] for p in pros if p["shot"] == shot and p["m"][name] is not None]
            lo, mid, hi = np.percentile(v, [10, 50, 90])
            R[shot][name] = dict(low=round(lo, 3), mid=round(mid, 3), high=round(hi, 3), noise=round(noise[shot][name], 3), pros=len(v))
    return R


def noise_from(take1, take2):
    second = {t["id"].rsplit("_s", 1)[0]: t for t in take2}
    N = {}
    for shot, checks in CHECKS.items():
        N[shot] = {}
        for name, _ in checks:
            d = [t["m"][name] - second[k]["m"][name] for t in take1 if t["shot"] == shot
                 for k in [t["id"].rsplit("_s", 1)[0]] if k in second and None not in (t["m"][name], second[k]["m"][name])]
            N[shot][name] = float(np.sqrt(np.mean(np.square(d)) / 2))
    return N


if __name__ == "__main__":
    R = ranges_from(load("pro_full_pose"), noise_from(load("thetis_pose"), load("thetis_take2_pose")))
    RANGES.write_text(json.dumps(R, indent=2))
    print(json.dumps(R, indent=1))
