"""
measure.py
Turns one swing into numbers a coach would care about (knee bend, shoulder turn, ...).

Everything uses the 3D points, lefties already flipped, and distances are in
torso lengths so tall and short players compare fairly.
Only measurements that passed a repeat test are here: the same player filmed twice
has to get about the same number. Things like "hips fire before shoulders" failed that
test from one camera (even pros came out as a coin flip), so we dont claim them.

Moments in the swing are found by how far the hand has travelled, not by time,
so slow-mo and normal video give the same answers.
"""
import numpy as np

from features import (LA, LH, LK, LS, LW, NOSE, RA, RE, RH, RK, RS, RW,
                      angle3d, hand_step, torso_length)


def refine_contact(P, c, shot):
    """
    The hand is fastest near contact, which works for groundstrokes.
    On a serve, contact is where the hand is highest, close to that moment.
    """
    if shot != "serve":
        return c
    travel = np.cumsum(hand_step(P)) / torso_length(P)
    near = np.where(np.abs(travel - travel[c]) < 2.5)[0]
    return int(near[np.argmin(P[near, RW, 1] - (P[near, LH, 1] + P[near, RH, 1]) / 2)])


def yaw(P, a, b):
    v = P[:, b] - P[:, a]
    return np.degrees(np.unwrap(np.arctan2(v[:, 2], v[:, 0])))


def measure(P, contact, shot):
    """P comes from features.clean(). Returns {name: number}."""
    c = refine_contact(P, contact, shot)
    T = torso_length(P)
    travel = np.cumsum(hand_step(P) + 1e-6) / T
    at = lambda d: int(np.clip(np.searchsorted(travel, travel[c] + d), 0, len(P) - 1))
    a, z = at(-4.5), at(3.0)
    saw_load = travel[c] > 3.0                  # did the video catch the wind-up?
    saw_finish = travel[-1] - travel[c] > 1.5   # and the follow-through?
    load = slice(a, max(c, a + 1) + 1)
    hit = slice(at(-0.35), at(0.35) + 1)
    after = slice(c, z + 1)
    med = lambda x: float(np.median(x[hit]))

    hips = (P[:, LH] + P[:, RH]) / 2
    knee = np.minimum(angle3d(P, RH, RK, RA), angle3d(P, LH, LK, LA))
    elbow = angle3d(P, RS, RE, RW)
    ys, yh = yaw(P, LS, RS), yaw(P, LH, RH)
    up = lambda j: (hips[:, 1] - P[:, j, 1]) / T          # height above the hips. y points down

    m = {
        "knee_bend": float(np.percentile(knee[load], 10)),
        "hip_turn": float(np.ptp(yh[load])),
        "shoulder_turn": float(np.ptp(ys[load])),
        "off_arm": float(np.percentile(up(LW)[load], 90)),
        "contact_height": med(up(RW)),
        "elbow_contact": med(elbow),
        "finish_height": float(np.percentile(up(RW)[after], 90)),
        "head_move": float(np.linalg.norm(np.ptp((P[:, NOSE] - hips)[at(-1.0):at(1.0) + 1], axis=0)) / T),
    }
    if not saw_load:
        for k in ("knee_bend", "hip_turn", "shoulder_turn", "off_arm"):
            m[k] = None
    if not saw_finish:
        m["finish_height"] = None
    return m
