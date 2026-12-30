"""
train.py
Tests the model on clips/players it hasnt seen, then trains the final one on everything.
Run from the project folder:  python src/train.py
"""
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold

from features import clean, cut_swing, describe

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ["forehand", "backhand", "serve"]
COPIES = 6   # slightly changed copies of each training swing


def load():
    """
    Every swing as a dict. group = the clip or player, so tests never reuse one.
      pro_full = one whole swing per pro clip, with its contact frame
      pro      = the older cuts, many of them only part of a swing (extra practice for training)
      thetis   = one swing per clip
    """
    swings = []
    for source, name in (("pro_full", "pro_full_pose"), ("pro_pieces", "pro_pose"), ("thetis", "thetis_pose")):
        z = np.load(ROOT / "data" / f"{name}.npz")
        world, start = z["world"], 0
        for row in z["meta"]:
            sid, shot, group, angle, hand, n = row[:6]
            swings.append(dict(id=sid, shot=SHOTS.index(shot), group=group, angle=angle, hand=hand, source=source,
                               contact=int(row[6]) if source == "pro_full" else None,
                               body=clean(world[start:start + int(n)], hand)))
            start += int(n)
    return swings


def features_for(s, rng=None):
    """The real swing, or (with rng) a slightly changed copy for training."""
    if rng is None:
        return describe(cut_swing(s["body"], s["contact"]))
    pose = cut_swing(s["body"], s["contact"], shift=rng.normal(0, 0.12), stretch=rng.uniform(0.85, 1.15))
    return describe(pose, yaw_noise=rng.normal(0, 0.2))


def new_model(seed=0):
    return ExtraTreesClassifier(500, random_state=seed, class_weight="balanced", min_samples_leaf=2)


def score(y, p):
    """Average of the three shots, so the most common shot doesnt hide the others."""
    return float(np.mean([(p[y == c] == c).mean() for c in range(3) if (y == c).any()]))


if __name__ == "__main__":
    S = load()
    rng = np.random.default_rng(0)
    # row 0 of each swing is the real one, the rest are changed copies (never tested on)
    X = np.array([[features_for(s, rng if i else None) for i in range(COPIES + 1)] for s in S])
    y = np.array([s["shot"] for s in S])
    group = np.array([s["group"] for s in S])

    pred = np.zeros(len(y), int)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X[:, 0], y, group):
        m = new_model().fit(X[tr].reshape(-1, X.shape[2]), np.repeat(y[tr], COPIES + 1))
        pred[te] = m.predict(X[te, 0])

    whole = np.array([s["source"] != "pro_pieces" for s in S])   # what the app sees: whole swings
    report = {"whole_swings_average": score(y[whole], pred[whole])}
    for key in ("source", "angle", "hand"):
        v = np.array([s[key] for s in S])
        for k in np.unique(v):
            i = (v == k) & (whole if key != "source" else True)
            report[f"{key}={k}"] = {"swings": int(i.sum()), "percent_right": round(100 * float((pred == y)[i].mean()), 1),
                                    **{SHOTS[c]: f"{int((pred[i & (y == c)] == c).sum())}/{int((i & (y == c)).sum())}" for c in range(3)}}
    print(json.dumps(report, indent=2))
    (ROOT / "results" / "cross_validation.json").write_text(json.dumps(report, indent=2))

    final = new_model().fit(X.reshape(-1, X.shape[2]), np.repeat(y, COPIES + 1))
    with open(ROOT / "models" / "shot_model.pkl", "wb") as f:
        pickle.dump(final, f)
    print("Saved models/shot_model.pkl")
