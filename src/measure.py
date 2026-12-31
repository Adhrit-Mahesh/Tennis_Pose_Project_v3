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


def refine_contact(poses, contact, shot):
    """
    The hand is fastest near contact, which works for groundstrokes.
    On a serve, the hand is up high from the wind-up on, then comes down fast after the hit.
    So contact is the last moment it's still close to its highest point.
    """
    if shot != "serve":
        return contact
    torso = torso_length(poses)
    travel = np.cumsum(hand_step(poses)) / torso
    near = np.where(np.abs(travel - travel[contact]) < 2.5)[0]
    height = ((poses[near, LS, 1] + poses[near, RS, 1]) / 2 - poses[near, RW, 1]) / torso
    return int(near[np.where(height > height.max() - 0.1)[0][-1]])


def saw_windup(poses, travel, hit, shot):
    """
    Did the video catch the wind-up? Yes if the hand moved a long way before contact,
    or if it started out nearly still, because then there was nothing before it to miss.
    """
    # a serve's wind-up is slow and short, so the hand doesnt have to have gone as far
    if travel[hit] > (1.2 if shot == "serve" else 3.0):
        return True
    speed = np.convolve(hand_step(poses), np.ones(5) / 5, "same")
    start = speed[:max(3, len(poses) // 30)].mean()
    return bool(travel[hit] > 1.2 and start < 0.2 * speed[max(0, hit - 3):hit + 4].max())


def yaw(poses, left, right):
    across = poses[:, right] - poses[:, left]
    return np.degrees(np.unwrap(np.arctan2(across[:, 2], across[:, 0])))


ONE_HAND = 0.75   # at contact, a two-hander's hands are closer together than this (in torso lengths)


def one_handed(poses, hit):
    """Is this a one-handed backhand? Checked on THETIS, where the two kinds are labeled."""
    near = slice(max(0, hit - 3), hit + 4)
    return bool(np.median(np.linalg.norm(poses[near, LW] - poses[near, RW], axis=1)) / torso_length(poses) > ONE_HAND)


def measure(poses, contact, shot):
    """poses comes from features.clean(). Returns {name: number}. None = couldnt see it well enough."""
    hit = refine_contact(poses, contact, shot)
    torso = torso_length(poses)
    travel = np.cumsum(hand_step(poses) + 1e-6) / torso
    at = lambda distance: int(np.clip(np.searchsorted(travel, travel[hit] + distance), 0, len(poses) - 1))
    start, finish = at(-4.5), at(3.0)
    saw_load = saw_windup(poses, travel, hit, shot)
    saw_finish = travel[-1] - travel[hit] > 1.5   # and the follow-through?
    load = slice(start, max(hit, start + 1) + 1)
    around_hit = slice(at(-0.35), at(0.35) + 1)
    after = slice(hit, finish + 1)
    med = lambda values: float(np.median(values[around_hit]))

    hips = (poses[:, LH] + poses[:, RH]) / 2
    knee = np.minimum(angle3d(poses, RH, RK, RA), angle3d(poses, LH, LK, LA))
    elbow = angle3d(poses, RS, RE, RW)
    ys, yh = yaw(poses, LS, RS), yaw(poses, LH, RH)
    up = lambda part: (hips[:, 1] - poses[:, part, 1]) / torso          # height above the hips. y points down

    # which way the shot is going, flat along the ground. "behind" is the opposite way
    way = poses[at(0.4), RW] - poses[at(-0.4), RW]
    way = np.array([way[0], 0, way[2]]) / (np.hypot(way[0], way[2]) + 1e-9)
    behind = lambda part, center: -((poses[:, part] - center) @ way) / torso
    knees = (angle3d(poses, RH, RK, RA) + angle3d(poses, LH, LK, LA)) / 2
    low = start + int(np.argmin(knees[load]))

    numbers = {
        "knee_bend": float(np.percentile(knee[load], 10)),
        "hip_turn": float(np.ptp(yh[load])),
        "shoulder_turn": float(np.ptp(ys[load])),
        "off_arm": float(np.percentile(up(LW)[load], 90)),
        "contact_height": med(up(RW)),
        "elbow_contact": med(elbow),
        "finish_height": float(np.percentile(up(RW)[after], 90)),
        "racket_back": float(np.percentile(behind(RW, hips)[load], 95)),
        "off_arm_back": float(np.percentile(behind(LW, (poses[:, LS] + poses[:, RS]) / 2)[load], 95)),
        "leg_drive": float(np.percentile(knees[low:hit + 1], 90) - np.percentile(knees[load], 10)),
        "turn_through": float(np.percentile(ys[after], 95) - np.percentile(ys[after], 5)),
        "head_move": float(np.linalg.norm(np.ptp((poses[:, NOSE] - hips)[at(-1.0):at(1.0) + 1], axis=0)) / torso),
    }
    if shot == "backhand":
        numbers["one_handed"] = one_handed(poses, hit)
    if not saw_load:
        for name in ("knee_bend", "hip_turn", "shoulder_turn", "off_arm", "racket_back", "off_arm_back", "leg_drive"):
            numbers[name] = None
    if not saw_finish:
        numbers["finish_height"] = numbers["turn_through"] = None
    # nobody hits a ball folded over sideways. if it looks like that, the body tracking got lost
    spine = (poses[:, LS] + poses[:, RS]) / 2 - hips
    if np.median((-spine[:, 1] / np.linalg.norm(spine, axis=1))[around_hit]) < 0.5:
        return {name: None for name in numbers}
    return numbers
