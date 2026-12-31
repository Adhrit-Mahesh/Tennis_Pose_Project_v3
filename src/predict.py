"""
predict.py
Finds every swing in a video and says which shot it is.
Run from the project folder:  python src/predict.py path/to/video.mp4 --hand right
"""
import argparse
import pickle
from pathlib import Path

from features import cut_swing, describe, find_swings
from pose import read_video, world_points

SHOTS = ["forehand", "backhand", "serve"]
MODEL = Path(__file__).resolve().parent.parent / "models" / "shot_model.pkl"


def predict_video(path, hand="right"):
    """[{frame, shot, confidence, sure}] one per swing. frame = where contact is."""
    found = find_swings(world_points(read_video(path)), hand)
    if found is None:
        raise ValueError("No body detected in this video. Try better lighting or framing.")
    with open(MODEL, "rb") as file:
        model = pickle.load(file)
    results = []
    for frame, body, contact in found:
        chances = model.predict_proba([describe(cut_swing(body, contact))])[0]
        results.append(dict(frame=frame, shot=SHOTS[int(chances.argmax())], confidence=round(float(chances.max()), 2), sure=bool(chances.max() >= 0.6)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--hand", choices=["right", "left"], default="right")
    args = parser.parse_args()
    for result in predict_video(args.video, args.hand):
        print(f"frame {result['frame']:>5}: {result['shot']:<9} {result['confidence']:.0%}{'' if result['sure'] else '  (not sure)'}")
