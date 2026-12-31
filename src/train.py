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
        saved = np.load(ROOT / "data" / f"{name}.npz")
        world, start = saved["world"], 0
        for row in saved["meta"]:
            sid, shot, group, angle, hand, length = row[:6]
            swings.append(dict(id=sid, shot=SHOTS.index(shot), group=group, angle=angle, hand=hand, source=source,
                               contact=int(row[6]) if source == "pro_full" else None,
                               body=clean(world[start:start + int(length)], hand)))
            start += int(length)
    return swings


def features_for(swing, rng=None):
    """The real swing, or (with rng) a slightly changed copy for training."""
    if rng is None:
        return describe(cut_swing(swing["body"], swing["contact"]))
    pose = cut_swing(swing["body"], swing["contact"], shift=rng.normal(0, 0.12), stretch=rng.uniform(0.85, 1.15))
    return describe(pose, yaw_noise=rng.normal(0, 0.2))


def new_model(seed=0):
    return ExtraTreesClassifier(500, random_state=seed, class_weight="balanced", min_samples_leaf=2)


def score(truth, guesses):
    """Average of the three shots, so the most common shot doesnt hide the others."""
    return float(np.mean([(guesses[truth == shot] == shot).mean() for shot in range(3) if (truth == shot).any()]))


if __name__ == "__main__":
    swings = load()
    rng = np.random.default_rng(0)
    # row 0 of each swing is the real one, the rest are changed copies (never tested on)
    X = np.array([[features_for(swing, rng if i else None) for i in range(COPIES + 1)] for swing in swings])
    y = np.array([swing["shot"] for swing in swings])
    group = np.array([swing["group"] for swing in swings])

    pred = np.zeros(len(y), int)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X[:, 0], y, group):
        model = new_model().fit(X[tr].reshape(-1, X.shape[2]), np.repeat(y[tr], COPIES + 1))
        pred[te] = model.predict(X[te, 0])

    whole = np.array([swing["source"] != "pro_pieces" for swing in swings])   # what the app sees: whole swings
    report = {"whole_swings_average": score(y[whole], pred[whole])}
    for key in ("source", "angle", "hand"):
        values = np.array([swing[key] for swing in swings])
        for kind in np.unique(values):
            i = (values == kind) & (whole if key != "source" else True)
            report[f"{key}={kind}"] = {"swings": int(i.sum()), "percent_right": round(100 * float((pred == y)[i].mean()), 1),
                                    **{SHOTS[shot]: f"{int((pred[i & (y == shot)] == shot).sum())}/{int((i & (y == shot)).sum())}" for shot in range(3)}}
    print(json.dumps(report, indent=2))
    (ROOT / "results" / "cross_validation.json").write_text(json.dumps(report, indent=2))

    final = new_model().fit(X.reshape(-1, X.shape[2]), np.repeat(y, COPIES + 1))
    with open(ROOT / "models" / "shot_model.pkl", "wb") as file:
        pickle.dump(final, file)
    print("Saved models/shot_model.pkl")
