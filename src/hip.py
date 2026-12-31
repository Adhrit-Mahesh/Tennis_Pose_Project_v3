"""
hip.py
Reads a file from the hip sensor and finds every time you turned your hips into a shot.
Run from the project folder:

  python src/hip.py H001.CSV               see every hip turn
  python src/hip.py H001.CSV H002.CSV      compare two sessions (like hips vs just arm)

The sensor can be clipped on in any position. You stand still for the first 3 seconds,
gravity tells us which way is up, and hip turn is just the spin around that direction.
"""
import argparse
import csv

import numpy as np
from scipy.signal import find_peaks

ACCEL_PER_G = 2048.0
GYRO_PER_DPS = 16.4
RATE = 200            # readings per second
STILL_S = 3.0         # the standing still part at the start
MIN_TURN_SPEED = 120  # deg/s. slower than this is walking or shuffling, not a swing


def load(path):
    """Read the CSV. Returns time in seconds, accel in g, gyro in deg/s."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            try:
                rows.append([float(x) for x in row[:7]] if len(row) >= 7 else None)
            except ValueError:
                continue   # the title row, or a line cut off when the power went out
    a = np.array([r for r in rows if r])
    if len(a) < RATE * (STILL_S + 1):
        raise ValueError("This file is too short. Record at least a few swings after the 3 seconds of standing still.")
    # put everything on an even 200 per second, in case the card missed a moment
    t = np.arange(a[0, 0], a[-1, 0], 1000 / RATE)
    holes = [(x, y) for x, y in zip(a[:-1, 0], a[1:, 0]) if y - x > 100]
    a = np.stack([np.interp(t, a[:, 0], a[:, i]) for i in range(1, 7)], 1)
    # something came loose here. count it as no turning, so we don't make up a swing
    for x, y in holes:
        a[(t > x) & (t < y), 3:] = 0
        print(f"Careful: nothing was recorded from {x / 1000:.1f}s to {y / 1000:.1f}s. Swings in there are missing.")
    return t / 1000, a[:, :3] / ACCEL_PER_G, a[:, 3:] / GYRO_PER_DPS


def smooth(x, ms):
    k = np.exp(-0.5 * (np.arange(-60, 61) / (ms / 1000 * RATE)) ** 2)
    return np.convolve(np.pad(x, 60, mode="edge"), k / k.sum(), "valid")


def turn_speed(t, acc, gyro):
    """
    How fast the hips are turning, in deg/s. Plus = turning to your left, minus = to your right.
    Also says if you stood still enough at the start for it to be trusted.
    """
    still = (t - t[0] > 0.5) & (t - t[0] < STILL_S - 0.3)   # skip the button press itself
    up = np.median(acc[still], axis=0)
    drift = np.median(gyro[still], axis=0)
    steady = bool(gyro[still].std(axis=0).max() < 8 and abs(np.linalg.norm(up) - 1) < 0.15)
    return (gyro - drift) @ (up / np.linalg.norm(up)), steady


def find_turns(t, speed):
    """Every big hip turn: when it peaked, how fast, how far, and how long it took."""
    v = smooth(speed, 15)
    peaks, _ = find_peaks(np.abs(v), height=MIN_TURN_SPEED, distance=RATE)   # at most one a second
    turns = []
    for p in peaks:
        if t[p] - t[0] < STILL_S:
            continue
        # walk out from the peak until the hips almost stop or turn back
        way = np.sign(v[p])
        slow = np.where(v * way < 0.1 * abs(v[p]))[0]
        a = slow[slow < p][-1] if (slow < p).any() else 0
        b = slow[slow > p][0] if (slow > p).any() else len(v) - 1
        turns.append(dict(time=float(t[p]), start=float(t[a]), direction="left" if way > 0 else "right",
                          speed=float(abs(v[p])), degrees=float(abs(v[a:b + 1].sum()) / RATE), took_ms=float((t[b] - t[a]) * 1000)))
    return turns


def find_taps(t, acc, turns=()):
    """
    Times of the 3 quick taps used to line this up with the video.
    Returns the middle of each set of 3.
    """
    jolt = np.abs(np.linalg.norm(acc, axis=1) - 1)
    peaks, _ = find_peaks(jolt, height=1.5, distance=int(0.12 * RATE))
    p = [t[i] for i in peaks if not any(abs(t[i] - s["time"]) < 0.4 for s in turns)]
    sets, i = [], 0
    while i + 2 < len(p):
        a, b = p[i + 1] - p[i], p[i + 2] - p[i + 1]
        if max(a, b) < 0.9 and max(a, b) < 2 * min(a, b):
            sets.append(float(p[i + 1]))
            i += 3
        else:
            i += 1
    return sets


def analyze(path):
    t, acc, gyro = load(path)
    speed, steady = turn_speed(t, acc, gyro)
    turns = find_turns(t, speed)
    return dict(turns=turns, taps=find_taps(t, acc, turns), steady=steady, seconds=float(t[-1] - t[0]),
                maxed_out=bool(np.abs(gyro).max() > 1950))


def show(path, r):
    print(f"\n=== {path} ({r['seconds']:.0f} seconds) ===")
    if not r["steady"]:
        print("Careful: you were moving during the first 3 seconds, so these numbers may be off.")
    if r["maxed_out"]:
        print("Careful: the sensor hit its limit. It probably got bumped, or it's loose.")
    if len(r["taps"]) < 2:
        print(f"I found {len(r['taps'])} set(s) of 3 taps. You need one at the start and one at the end to match this with a video.")
    if not r["turns"]:
        print("No hip turns found.")
        return
    print(f"{'#':>3} {'time':>7} {'way':>6} {'top speed':>10} {'turn':>6}")
    for i, s in enumerate(r["turns"], 1):
        print(f"{i:>3} {s['time']:>6.1f}s {s['direction']:>6} {s['speed']:>6.0f} °/s {s['degrees']:>5.0f}°")


def compare(a, b):
    """Can the sensor tell these two sessions apart?"""
    print("\n=== COMPARE ===")
    for key, name, unit in (("speed", "Top turn speed", "°/s"), ("degrees", "How far you turned", "°")):
        x, y = (np.array([s[key] for s in r["turns"]]) for r in (a, b))
        if len(x) < 5 or len(y) < 5:
            print("Need at least 5 swings in each file to compare them.")
            return
        # pick a random swing from each. how often is the first file's bigger?
        wins = float((x[:, None] > y[None]).mean())
        clear = max(wins, 1 - wins)
        verdict = "clearly different" if clear >= 0.9 else "a bit different, but they overlap" if clear >= 0.7 else "can't tell them apart"
        print(f"{name}: {np.median(x):.0f}{unit} vs {np.median(y):.0f}{unit}  ->  {verdict}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    files = p.parse_args().files
    results = [analyze(f) for f in files]
    for f, r in zip(files, results):
        show(f, r)
    if len(results) == 2:
        compare(*results)
