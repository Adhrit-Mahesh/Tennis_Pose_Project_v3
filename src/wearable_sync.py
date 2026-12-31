"""
wearable_sync.py
Lines up the hip sensor with a video, to see if your hips really start before your arm.
The camera can see your hand well but can't time your hips. The sensor can, so we use both.

Run from the project folder. It takes two steps the first time:

  python src/wearable_sync.py video.mp4 H001.CSV --hand right
      Makes a rough match, then saves two pictures full of numbered frames
      (video_tap_start.jpg and video_tap_end.jpg).

  python src/wearable_sync.py video.mp4 H001.CSV --hand right --taps 412 6120
      In each picture, find the frame where your hand touches the sensor on the
      MIDDLE tap of the 3, and type those two numbers. Now the match is exact.

Why the taps matter: hips and arm are only about a tenth of a second apart. The rough
match can tell which swing is which, but it isn't close enough to say what went first.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import hip
from features import find_swings
from pose import read_video, world_points

SLOWDOWNS = (1, 2, 4, 8)   # some phones save slow-mo already stretched out
MIN_HIP_SPEED = 100    # deg/s. slower than this and your hips weren't really part of the swing


# ---------------------------------------------------------------------------
# The video
# ---------------------------------------------------------------------------

def video_fps(path, max_fps=125):
    """Frames per second after read_video() has thinned it out."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps / max(1, round(fps / max_fps))


def video_points(path):
    """Body points for every frame. Slow, so they're saved next to the video for next time."""
    saved = Path(path).with_suffix(".points.npz")
    if saved.exists():
        return np.load(saved)["world"]
    world = world_points(read_video(str(path)))
    np.savez_compressed(saved, world=world)
    return world


# ---------------------------------------------------------------------------
# Rough match: line up the pattern of when the swings happen
# ---------------------------------------------------------------------------

def rough_match(contacts, fps, turn_times):
    """
    Find sensor_time = a * frame + b, so that as many swings as possible land on a hip turn.
    Nobody swings perfectly evenly, so the gaps between swings work like a fingerprint.
    Also works out whether the video was saved stretched out.
    Returns (a, b, score). score = how many swings and hip turns found a partner, from 0 to 1.
    """
    c, turns = np.asarray(contacts, float), np.asarray(turn_times, float)
    best = (1 / fps, 0.0, 0.0, 9.0)
    if len(c) < 3 or len(turns) < 3:
        return best[:3]
    for slowdown in SLOWDOWNS:
        for drift in np.arange(0.97, 1.031, 0.01):   # the two clocks don't run at exactly the same speed
            a = drift / (fps * slowdown)
            # try pairing every swing with every turn
            for b in (turns[:, None] - a * c[None]).ravel():
                gap = np.abs((a * c + b)[:, None] - turns[None])
                hits = gap.min(1) < 0.3
                score = 2 * min(hits.sum(), (gap.min(0) < 0.3).sum()) / (len(c) + len(turns))
                if hits.sum() < 3:
                    continue
                miss = gap.min(1)[hits].mean()
                if (score, -miss) > (best[2], -best[3]):
                    best = (a, b, float(score), miss)
    return float(best[0]), float(best[1]), best[2]


# ---------------------------------------------------------------------------
# Exact match: the taps
# ---------------------------------------------------------------------------

def tap_match(tap_frames, sensor_taps):
    """Two moments we know in both clocks give us the exact line between them."""
    (f1, f2), (t1, t2) = tap_frames, (sensor_taps[0], sensor_taps[-1])
    if f2 <= f1:
        raise ValueError("The first --taps number should be from the start of the video, and the second from the end.")
    a = (t2 - t1) / (f2 - f1)
    return a, t1 - a * f1


def save_tap_pictures(path, a, b, sensor_taps, total):
    """Save the frames around each set of taps, with their numbers on them."""
    names = []
    for tap, name in ((sensor_taps[0], "start"), (sensor_taps[-1], "end")):
        middle, reach = (tap - b) / a, 0.6 / a   # 0.6 seconds each way, since the match is only rough
        first, last = max(0, int(middle - reach)), min(total - 1, int(middle + reach))
        step = max(1, round((last - first) / 70))
        want = set(range(first, last + 1, step))
        tiles = []
        for i, frame in enumerate(read_video(str(path))):
            if i > last:
                break
            if i in want:
                h, w = frame.shape[:2]
                small = cv2.resize(frame, (round(300 * w / h), 300), interpolation=cv2.INTER_AREA)
                cv2.rectangle(small, (0, 0), (86, 28), (0, 0, 0), -1)
                cv2.putText(small, str(i), (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                tiles.append(small)
        if not tiles:
            continue
        across = max(3, min(10, 2400 // tiles[0].shape[1]))
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % across)
        sheet = np.vstack([np.hstack(tiles[r:r + across]) for r in range(0, len(tiles), across)])
        out = Path(path).with_name(f"{Path(path).stem}_tap_{name}.jpg")
        # imencode + write_bytes, because cv2.imwrite can fail on Windows if a folder has unusual letters
        out.write_bytes(cv2.imencode(".jpg", sheet)[1].tobytes())
        names.append(str(out))
    return names


# ---------------------------------------------------------------------------
# Hips vs arm
# ---------------------------------------------------------------------------

def match_swings(contacts, a, b, t, speed, exact):
    """
    For every swing in the video, find the hip turn that went with it.
    lead_ms = how long before your hand's top speed your hips hit theirs. Plus = hips first.
    It's only filled in when the match is exact.
    """
    v = np.abs(hip.smooth(speed, 15))
    out = []
    for i, frame in enumerate(contacts, 1):
        hand_time = a * frame + b
        near = np.where((t > hand_time - 0.6) & (t < hand_time + 0.35))[0]
        if len(near) < 0.9 * hip.RATE * 0.95:
            continue   # the sensor wasn't recording for this one
        p = near[np.argmax(v[near])]
        used = bool(v[p] >= MIN_HIP_SPEED)
        out.append(dict(swing=i, frame=int(frame), sensor_time=round(float(hand_time), 2), hip_speed=round(float(v[p])),
                        used_hips=used, lead_ms=round(float((hand_time - t[p]) * 1000)) if exact and used else None))
    return out


def sync(video, sensor, hand="right", taps=None):
    """Main function. Returns the match, and hips vs arm for every swing."""
    t, acc, gyro = hip.load(sensor)
    speed, steady = hip.turn_speed(t, acc, gyro)
    turns = hip.find_turns(t, speed)
    sensor_taps = hip.find_taps(t, acc, turns)
    world = video_points(video)
    found = find_swings(world, hand)
    if not found:
        raise ValueError("I couldn't find any swings in this video.")
    contacts = [frame for frame, _, _ in found]
    a, b, score = rough_match(contacts, video_fps(video), [s["time"] for s in turns])
    pictures = []
    if taps:
        if len(sensor_taps) < 2:
            raise ValueError(f"I need 3 taps at the start and 3 at the end, but I only found {len(sensor_taps)} set(s) in the sensor file.")
        a, b = tap_match(taps, sensor_taps)
    elif len(sensor_taps) >= 2:
        pictures = save_tap_pictures(video, a, b, sensor_taps, len(world))
    return dict(exact=bool(taps), score=round(score, 2), steady=steady, tap_sets=len(sensor_taps), pictures=pictures,
                real_fps=round(1 / a, 1),
                swings=match_swings(contacts, a, b, t, speed, bool(taps)))


def show(r):
    if not r["steady"]:
        print("Careful: you were moving during the first 3 seconds, so the hip numbers may be off.")
    if not r["exact"]:
        print(f"Rough match: {r['score']:.0%}" + ("" if r["score"] >= 0.7 else ". That's low. Check that this video goes with this sensor file."))
    print(f"\n{'#':>3} {'frame':>7} {'hip speed':>10}   who went first")
    for s in r["swings"]:
        if not s["used_hips"]:
            who = "barely used your hips"
        elif s["lead_ms"] is None:
            who = "need the taps to say"
        elif abs(s["lead_ms"]) < 25:
            who = "about the same time"   # closer than we can really measure
        else:
            who = f"{'hips' if s['lead_ms'] > 0 else 'arm'} first, by {abs(s['lead_ms'])} ms"
        print(f"{s['swing']:>3} {s['frame']:>7} {s['hip_speed']:>6} °/s   {who}")
    leads = [s["lead_ms"] for s in r["swings"] if s["lead_ms"] is not None]
    if leads:
        print(f"\nHips first on {sum(x >= 25 for x in leads)} of {len(leads)} swings. Typical gap: {np.median(leads):.0f} ms.")
    if r["pictures"]:
        print("\nNext: open these and find the frame where your hand touches the sensor on the MIDDLE tap:")
        for p in r["pictures"]:
            print("  " + p)
        print("Then run this again with --taps START END")
    elif not r["exact"]:
        print(f"\nI found {r['tap_sets']} set(s) of 3 taps in the sensor file. I need one at the start and one at the end.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("sensor")
    p.add_argument("--hand", choices=["right", "left"], default="right")
    p.add_argument("--taps", nargs=2, type=int, metavar=("START", "END"))
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    result = sync(args.video, args.sensor, args.hand, args.taps)
    print(json.dumps(result, indent=2)) if args.json else show(result)
