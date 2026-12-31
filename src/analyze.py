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

from coach import coach, review, talk
from features import cut_swing, describe, find_swings, from_behind
from feet import footwork, odd_feet
from measure import measure
from pose import body_points, read_video

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ["forehand", "backhand", "serve"]
SURE = 0.6   # below this we dont trust the shot type by itself
BEHIND = ("It looks like this was filmed from behind you. I can find your swings from there, but I can't see your arms and hips "
          "well enough to give you advice I'd trust. Film from the front, with the camera facing you.")


def mark_counted(swings):
    """
    Decide which swings get coached. The sure ones do. An unsure one does too if it looks like
    the shot the player was clearly hitting in this video, because sloppy swings are the
    hardest to recognize, and those are the ones a coach needs to see.
    """
    sure = [swing["shot"] for swing in swings if swing["confidence"] >= SURE]
    main = max(set(sure), key=sure.count) if sure else None
    clear = sure.count(main) >= 3 and sure.count(main) >= 0.6 * len(sure)
    for swing in swings:
        swing["counted"] = swing["confidence"] >= SURE or (clear and swing["shot"] == main)


def analyze_swings(found, model, history=None, picture=None):
    """
    found = output of features.find_swings(). Returns every swing, plus what the coach says.
    picture = (spots, height) from pose.body_points(). Without it, footwork isn't checked.
    """
    swings = []
    for frame, body, contact in found:
        chances = model.predict_proba([describe(cut_swing(body, contact))])[0]
        shot = SHOTS[int(chances.argmax())]
        swings.append(dict(frame=frame, shot=shot, confidence=round(float(chances.max()), 2), measured=measure(body, contact, shot)))
    mark_counted(swings)
    result = {"swings": swings, "coaching": {}, "problem": BEHIND if from_behind(found) else None}
    if result["problem"]:
        return result
    feet = footwork(found, [swing["shot"] for swing in swings], *picture) if picture and swings else None
    for shot in SHOTS:
        mine = [(i, swing["measured"]) for i, swing in enumerate(swings, 1) if swing["shot"] == shot and swing["counted"]]
        if mine:
            facts = review(shot, [numbers for _, numbers in mine], numbers=[i for i, _ in mine])
            if feet:
                facts["feet"] = odd_feet(shot, [feet[i - 1] for i, _ in mine], [i for i, _ in mine])
            last = next((session[shot] for session in reversed(history or []) if shot in session), None)
            parts = coach(facts, last)
            result["coaching"][shot] = {"facts": facts, "parts": parts, "words": talk(parts)}
    return result


def player_file(name):
    return ROOT / "data" / "players" / (re.sub(r"[^a-z0-9_-]", "_", name.lower()) + ".json")


def analyze_video(path, hand="right", player=None):
    world, *picture = body_points(read_video(path))
    found = find_swings(world, hand)
    if found is None:
        raise ValueError("I couldn't see a person in this video. Try better light, and keep your whole body in the frame.")
    with open(ROOT / "models" / "shot_model.pkl", "rb") as file:
        model = pickle.load(file)
    file = player_file(player) if player else None
    history = json.loads(file.read_text()) if file and file.exists() else []
    result = analyze_swings(found, model, history, picture)
    if file and result["coaching"]:
        entry = {"date": datetime.date.today().isoformat()}
        for shot, coaching in result["coaching"].items():
            top = coaching["facts"].get("focus", {})
            entry[shot] = {"focus": top.get("name"), "size": top.get("size"), "value": top.get("value"), "praised": coaching["facts"].get("praised")}
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(history + [entry], indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--hand", choices=["right", "left"], default="right")
    parser.add_argument("--player")
    parser.add_argument("--json", action="store_true", help="print all the numbers instead of the coach's words")
    args = parser.parse_args()
    result = analyze_video(args.video, args.hand, args.player)
    if args.json:
        print(json.dumps(result, indent=2))
    elif not result["swings"]:
        print("I didn't find a swing in this video.")
    else:
        unsure = sum(not swing["counted"] for swing in result["swings"])
        if result["problem"]:
            print(result["problem"])
        for shot, coaching in result["coaching"].items():
            print(f"\n=== {shot.upper()} ({coaching['facts']['swings']}) ===\n\n{coaching['words']}")
        if unsure:
            print(f"\n(I skipped {unsure} swing{'s' if unsure > 1 else ''} because I wasn't sure which shot it was.)")
