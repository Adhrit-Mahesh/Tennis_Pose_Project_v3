"""
Checks that wearable_sync can line up a video and the hip sensor, using made-up data
where we already know the answer. Run it from the project folder:  python test_wearable_sync.py
"""
import sys

import numpy as np

sys.path.insert(0, "src")
from hip import find_turns  # noqa: E402
from wearable_sync import match_swings, rough_match, tap_match  # noqa: E402

rng = np.random.default_rng(0)
FPS = 120
a, b = 1.01 / FPS, 2.5              # the real answer: sensor_time = a * frame + b

frames = np.cumsum(rng.uniform(3, 4.5, 10)) * FPS + 600   # 10 swings, 3 to 4.5 seconds apart
leads = np.array([90, 110, 80, 100, 120, -60, -80, 95, 105, 0])   # ms. plus = hips first
t = np.arange(0, a * frames[-1] + b + 5, 0.005)
speed = rng.normal(0, 5, len(t))
for frame, lead in zip(frames, leads):
    speed += 400 * np.exp(-((t - (a * frame + b - lead / 1000)) / 0.09) ** 2)
speed[t > a * frames[-1] + b - 1] *= 0.15   # on the last swing the hips barely move

# 1. the rough match should pair up the right swings
ra, rb, score = rough_match(frames, FPS, [s["time"] for s in find_turns(t, speed)])
off = np.abs((ra * frames + rb) - (a * frames + b)).max()
print(f"rough match: {score:.0%}, off by {off * 1000:.0f} ms at most")
assert off < 0.3

# 2. with the taps, the timing should be nearly perfect
taps = (300, int(frames[-1]) + 300)
ea, eb = tap_match(taps, [a * f + b for f in taps])
swings = match_swings(frames, ea, eb, t, speed, exact=True)
errors = [abs(s["lead_ms"] - lead) for s, lead in zip(swings, leads) if s["lead_ms"] is not None]
print(f"with taps: {len(errors)} swings timed, off by {max(errors)} ms at most")
assert len(errors) == 9 and max(errors) < 15
assert not swings[-1]["used_hips"]          # caught the one with no hips

# 3. without the taps, it shouldn't claim to know who went first
assert all(s["lead_ms"] is None for s in match_swings(frames, ra, rb, t, speed, exact=False))
print("ok")
