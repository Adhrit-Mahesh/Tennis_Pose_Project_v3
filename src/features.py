"""
features.py
Turns the 3D body points of one swing into one list of numbers for the model.

  1. flip lefties so everyone swings like a righty
  2. smooth the points and fill in frames where no body was found
  3. find contact (fastest hitting hand) and cut out the swing around it
  4. AUTO-SLOW: rebuild the swing as N_STEPS evenly spaced poses, filling in
     the in-between ones. Slow-mo and normal video end up the same length.
  5. turn the player to face a standard direction so camera angle matters less
  6. measure positions, 3D joint angles and hand speed at each step
"""
import numpy as np
from scipy.signal import find_peaks

NOSE, LS, RS, LE, RE, LW, RW, LH, RH, LK, RK, LA, RA = range(13)
SWAP = [NOSE, RS, LS, RE, LE, RW, LW, RH, LH, RK, LK, RA, LA]
N_STEPS = 12   # poses kept per swing
BEFORE = 4.5   # how much swing to keep before contact, in torso lengths of hand travel
AFTER = 3.0    # and after


def flip_lefty(P):
    """Mirror left/right so a lefty swing looks like a righty one."""
    P = P[:, SWAP].copy()
    P[..., 0] *= -1
    return P


def fill_gaps(P):
    """Fill missing frames by drawing a line between the good ones. None if there are too few."""
    ok = ~np.isnan(P[:, 0, 0])
    if ok.sum() < 5:
        return None
    t = np.arange(len(P))
    flat = P.reshape(len(P), -1)
    return np.stack([np.interp(t, t[ok], flat[ok, j]) for j in range(flat.shape[1])], 1).reshape(P.shape)


def smooth(P, width):
    """Gaussian smoothing over time. width is in frames."""
    if width < 0.3:
        return P
    r = int(np.ceil(width * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / width) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(P[:1], r, 0), P, np.repeat(P[-1:], r, 0)])
    return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, pad)


def resample(P, pos):
    """Poses at any (fractional) frame positions, by blending the frames on each side."""
    pos = np.clip(pos, 0, len(P) - 1)
    a = np.floor(pos).astype(int)
    b = np.minimum(a + 1, len(P) - 1)
    w = (pos - a)[:, None, None]
    return P[a] * (1 - w) + P[b] * w


def hand_step(P):
    """How far the hitting hand moved since the last frame, measured from the shoulders."""
    hand = P[:, RW] - (P[:, LS] + P[:, RS]) / 2
    return np.r_[0, np.linalg.norm(np.diff(hand, axis=0), axis=1)]


def torso_length(P):
    return np.median(np.linalg.norm((P[:, LS] + P[:, RS]) / 2 - (P[:, LH] + P[:, RH]) / 2, axis=1))


def find_contact(P, width=1.0):
    """Contact is about where the hitting hand moves fastest."""
    return int(np.argmax(smooth(hand_step(P)[:, None], width)[:, 0]))


def cut_swing(P, contact=None, shift=0.0, stretch=1.0):
    """
    N_STEPS poses covering the swing around contact.
    The swing is measured in distance the hand travels, not in time,
    so it comes out the same at any video speed.
    """
    c = find_contact(P) if contact is None else contact
    travel = np.cumsum(hand_step(P) + 1e-6)
    want = travel[c] + torso_length(P) * (np.linspace(-BEFORE, AFTER, N_STEPS) * stretch + shift)
    return resample(P, np.interp(want, travel, np.arange(len(P))))


def auto_smooth(P):
    """
    Pick the smoothing from how many frames the swing takes up.
    Slow-mo has lots of frames per swing (smooth more), normal video has few (barely smooth).
    Works from the motion itself, so it doesnt matter what fps the file says.
    """
    width = 8.0   # start very smooth and work down, so jittery points cant fool it
    for _ in range(3):
        Q = smooth(P, width)
        c = find_contact(Q, max(1.0, width))
        travel = np.cumsum(hand_step(Q) + 1e-6)
        size = torso_length(Q)
        a, b = np.interp([travel[c] - BEFORE * size, travel[c] + AFTER * size], travel, np.arange(len(P)))
        width = float(np.clip((b - a) * 0.025, 0.4, 8))
    return width


def turn(P, a):
    c, s = np.cos(a), np.sin(a)
    Q = P.copy()
    Q[..., 0] = c * P[..., 0] + s * P[..., 2]
    Q[..., 2] = -s * P[..., 0] + c * P[..., 2]
    return Q


def facing(P):
    """Which way the body points (one number for the whole swing, so body turn is kept)."""
    v = (P[:, RH] - P[:, LH]) + (P[:, RS] - P[:, LS])
    v = v / (np.linalg.norm(v[:, [0, 2]], axis=1, keepdims=True) + 1e-6)
    m = v.mean(0)
    return np.arctan2(m[2], m[0])


def angle3d(P, a, b, c):
    u, v = P[:, a] - P[:, b], P[:, c] - P[:, b]
    cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def describe(P, yaw_noise=0.0):
    """N_STEPS poses in, one flat list of numbers out."""
    hips = (P[:, LH] + P[:, RH]) / 2
    P = P - hips[:, None]
    P = P / (np.median(np.linalg.norm((P[:, LS] + P[:, RS]) / 2, axis=1)) + 1e-6)
    P = turn(P, facing(P) + yaw_noise)
    out = [P[:, [NOSE, LS, RS, LE, RE, LW, RW]].reshape(len(P), -1)]
    ang = [(RS, RE, RW), (LS, LE, LW), (RE, RS, RH), (LE, LS, LH), (RH, RK, RA), (LH, LK, LA), (RS, RH, RK)]
    out.append(np.stack([angle3d(P, *q) for q in ang], 1) / 90)
    out.append(np.linalg.norm(P[:, RW] - P[:, LW], axis=1)[:, None])           # hands together?
    out.append((P[:, [RW, LW, RE], 1] - P[:, [NOSE], 1]))                       # hand height vs head
    # body turn compared to the middle of the swing. angles wrap, so use sin and cos
    for a, b in ((LS, RS), (LH, RH)):
        v = P[:, b] - P[:, a]
        th = np.arctan2(v[:, 2], v[:, 0])
        out.append(np.stack([np.sin(th), np.cos(th)], 1))
    return np.concatenate(out, 1).ravel().astype(np.float32)


def clean(world, hand):
    """Raw 3D points -> flipped, filled and smoothed. None if the body was barely visible."""
    P = fill_gaps(world[..., :3].astype(float))
    if P is None:
        return None
    if hand == "left":
        P = flip_lefty(P)
    return smooth(P, auto_smooth(P))


def swing_features(world, hand="right", rng=None):
    """(frames, 13, 3+) 3D points of one swing -> feature list, or None if no body."""
    P = clean(world, hand)
    if P is None:
        return None
    if rng is None:
        return describe(cut_swing(P))
    # training only: small random changes so the model cant rely on perfect timing or angle
    Q = cut_swing(P, shift=rng.normal(0, 0.12), stretch=rng.uniform(0.85, 1.15))
    return describe(Q, yaw_noise=rng.normal(0, 0.2))


def find_swings(P):
    """
    Contact points of every swing in a longer video (P comes from clean()).
    A swing is a burst of hand speed with a real slow-down on both sides,
    so shaky points during one serve dont get counted as several swings.
    """
    travel = np.cumsum(hand_step(P) + 1e-6)
    size = torso_length(P)
    c = find_contact(P, max(1.0, auto_smooth(P)))
    a, b = np.interp([travel[c] - BEFORE * size, travel[c] + AFTER * size], travel, np.arange(len(P)))
    frames = b - a   # about how many frames one swing takes in this video
    speed = smooth(hand_step(P)[:, None], max(1.0, 0.08 * frames))[:, 0]
    speed = np.r_[0, speed / speed.max(), 0]
    peaks, _ = find_peaks(speed, height=0.35, prominence=0.4, distance=max(1, 0.5 * frames))
    return [int(p) - 1 for p in peaks]
