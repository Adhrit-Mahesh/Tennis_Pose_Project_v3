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
    saved = np.load(DATA / f"{name}.npz")
    out, start = [], 0
    for row in saved["meta"]:
        length = int(row[5])
        poses = clean(saved["world"][start:start + length], row[4])
        start += length
        hit = int(row[6]) if name == "pro_full_pose" else find_contact(poses)
        out.append(dict(id=row[0], shot=row[1], group=row[2], angle=row[3], m=measure(poses, hit, row[1])))
    return out


def ranges_from(pros, noise):
    ranges = {}
    for shot, checks in CHECKS.items():
        ranges[shot] = {}
        for name, _ in checks:
            values = [pro["m"][name] for pro in pros if pro["shot"] == shot and pro["m"][name] is not None]
            lo, mid, hi = np.percentile(values, [10, 50, 90])
            ranges[shot][name] = dict(low=round(lo, 3), mid=round(mid, 3), high=round(hi, 3), noise=round(noise[shot][name], 3), pros=len(values))
    return ranges


def noise_from(take1, take2):
    second = {take["id"].rsplit("_s", 1)[0]: take for take in take2}
    noise = {}
    for shot, checks in CHECKS.items():
        noise[shot] = {}
        for name, _ in checks:
            gaps = [take["m"][name] - second[player]["m"][name] for take in take1 if take["shot"] == shot
                 for player in [take["id"].rsplit("_s", 1)[0]] if player in second and None not in (take["m"][name], second[player]["m"][name])]
            noise[shot][name] = float(np.sqrt(np.mean(np.square(gaps)) / 2))
    return noise


if __name__ == "__main__":
    ranges = ranges_from(load("pro_full_pose"), noise_from(load("thetis_pose"), load("thetis_take2_pose")))
    RANGES.write_text(json.dumps(ranges, indent=2))
    print(json.dumps(ranges, indent=1))
