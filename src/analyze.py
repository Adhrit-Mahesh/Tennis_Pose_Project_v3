"""
analyze.py
The whole thing: video in, coaching out.
Run from the project folder:

  python src/analyze.py path/to/video.mp4 --hand right --player mahad

--player is optional. With it, the coach remembers what you worked on last time.
"""
import argparse
import datetime
import json
import pickle
import re
from pathlib import Path

from coach import review, talk
from features import clean, cut_swing, describe, find_swings
from measure import measure
from pose import read_video, world_points

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ["forehand", "backhand", "serve"]
SURE = 0.6   # below this we dont trust the shot type, so we dont coach on it


def analyze_body(body, model, history=None):
    """body = output of features.clean(). Returns everything found, plus the coach's words."""
    swings = []
    for c in find_swings(body):
        p = model.predict_proba([describe(cut_swing(body, c))])[0]
        shot = SHOTS[int(p.argmax())]
        swings.append(dict(frame=c, shot=shot, confidence=round(float(p.max()), 2), measured=measure(body, c, shot)))
    result = {"swings": swings, "coaching": {}}
    for shot in SHOTS:
        sure = [s["measured"] for s in swings if s["shot"] == shot and s["confidence"] >= SURE]
        if sure:
            facts = review(shot, sure)
            last = next((h[shot] for h in reversed(history or []) if shot in h), None)
            words = talk(facts, last)
            result["coaching"][shot] = {"facts": facts, "words": words}
    return result


def player_file(name):
    return ROOT / "data" / "players" / (re.sub(r"[^a-z0-9_-]", "_", name.lower()) + ".json")


def analyze_video(path, hand="right", player=None):
    body = clean(world_points(read_video(path)), hand)
    if body is None:
        raise ValueError("I couldn't see a person in this video. Try better light, and keep your whole body in the frame.")
    with open(ROOT / "models" / "shot_model.pkl", "rb") as f:
        model = pickle.load(f)
    f = player_file(player) if player else None
    history = json.loads(f.read_text()) if f and f.exists() else []
    result = analyze_body(body, model, history)
    if f and result["coaching"]:
        entry = {"date": datetime.date.today().isoformat()}
        for shot, c in result["coaching"].items():
            top = c["facts"].get("focus", {})
            entry[shot] = {"focus": top.get("name"), "size": top.get("size"), "value": top.get("value"), "praised": c["facts"].get("praised")}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(history + [entry], indent=2))
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("--hand", choices=["right", "left"], default="right")
    a.add_argument("--player")
    a.add_argument("--json", action="store_true", help="print all the numbers instead of the coach's words")
    args = a.parse_args()
    r = analyze_video(args.video, args.hand, args.player)
    if args.json:
        print(json.dumps(r, indent=2))
    elif not r["swings"]:
        print("I didn't find a swing in this video.")
    else:
        unsure = sum(s["confidence"] < SURE for s in r["swings"])
        for shot, c in r["coaching"].items():
            print(f"\n=== {shot.upper()} ({c['facts']['swings']}) ===\n\n{c['words']}")
        if unsure:
            print(f"\n(I skipped {unsure} swing{'s' if unsure > 1 else ''} because I wasn't sure which shot it was.)")
