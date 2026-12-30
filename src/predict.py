"""
predict.py
Finds every swing in a video and says which shot it is.
Run from the project folder:  python src/predict.py path/to/video.mp4 --hand right
"""
import argparse
import pickle
from pathlib import Path

from features import clean, cut_swing, describe, find_swings
from pose import read_video, world_points

SHOTS = ["forehand", "backhand", "serve"]
MODEL = Path(__file__).resolve().parent.parent / "models" / "shot_model.pkl"


def predict_video(path, hand="right"):
    """[{frame, shot, confidence, sure}] one per swing. frame = where contact is."""
    body = clean(world_points(read_video(path)), hand)
    if body is None:
        raise ValueError("No body detected in this video. Try better lighting or framing.")
    with open(MODEL, "rb") as f:
        model = pickle.load(f)
    results = []
    for c in find_swings(body):
        p = model.predict_proba([describe(cut_swing(body, c))])[0]
        results.append(dict(frame=c, shot=SHOTS[int(p.argmax())], confidence=round(float(p.max()), 2), sure=bool(p.max() >= 0.6)))
    return results


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("--hand", choices=["right", "left"], default="right")
    args = a.parse_args()
    for r in predict_video(args.video, args.hand):
        print(f"frame {r['frame']:>5}: {r['shot']:<9} {r['confidence']:.0%}{'' if r['sure'] else '  (not sure)'}")
