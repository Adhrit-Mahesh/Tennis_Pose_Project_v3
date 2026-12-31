"""
feet.py
Checks the 3D points can't do: did your feet move, did you jump, did you lose your balance.

The 3D points are centered on the hips, so a jump looks the same as standing still.
These use where the body is in the picture instead.

There are no pro numbers for these, because the camera moves in the pro videos.
So each swing is only compared to the player's own other swings, and it has to be
very different before we say anything. The camera has to be sitting still.
"""
import numpy as np

from features import LA, LH, LS, RA, RH, RS, fill_gaps, hand_step, smooth, torso_length
from measure import refine_contact

LHEEL, RHEEL = 13, 14   # added after the 13 points everything else uses
NEED = 5                # swings needed to know what's normal for someone
MISSING = 0.25          # how much of a swing the body can be missing for

# what each shot gets checked for
FEET = {"forehand": ["feet_moved"], "backhand": ["feet_moved"], "serve": ["jump", "leg_lift"]}


def drop_jumps(spots, size, width):
    """Blank out frames where the tracking leaps onto something else for a moment, like a light."""
    spots = spots.copy()
    body = spots[:, [LS, RS, LH, RH]].reshape(len(spots), -1)
    for i in range(len(spots)):
        usual = np.nanmedian(body[max(0, i - width):i + width + 1], axis=0) if not np.isnan(body[i, 0]) else body[i]
        if np.abs(body[i] - usual).max() > 0.4 * size:
            spots[i] = np.nan
    return spots


def footwork(found, shots, spots, height):
    """
    found = output of features.find_swings(), shots = which shot each one is.
    spots = pose.py's picture points for the whole video, height = how tall the picture is.
    Returns one {name: number} per swing, in torso lengths. None = couldn't see it.
    """
    # one timing for the whole video, so every swing is looked at for the same amount of time
    contacts, spans = [], []
    for (frame, poses, contact), shot in zip(found, shots):
        hit = refine_contact(poses, contact, shot)
        travel = np.cumsum(hand_step(poses) + 1e-6) / torso_length(poses)
        start, end = np.searchsorted(travel, [travel[hit] - 1.5, travel[hit] + 1.5])
        contacts.append((frame, frame - contact + hit))   # fastest moment, and best guess at the hit
        spans.append(end - start)
    span = max(3.0, float(np.median(spans))) if spans else 0   # frames the fast part of a swing takes

    out = []
    for (fastest, hit), shot in zip(contacts, shots):
        out.append({name: None for name in FEET[shot]})
        if shot == "serve":
            first, last = min(fastest, hit) - 1.5 * span, max(fastest, hit) + span
        else:
            first, last = fastest - 1.2 * span, fastest + 0.4 * span
        first = max(0, int(first))
        raw = spots[first:int(last) + 1].astype(float)
        if np.isnan(raw[:, 0, 0]).mean() > MISSING:
            continue
        torso_size = lambda points: np.nanmedian(np.linalg.norm((points[:, LS] + points[:, RS]) / 2 - (points[:, LH] + points[:, RH]) / 2, axis=1))
        raw = drop_jumps(raw, torso_size(raw), max(2, int(0.3 * span)))
        if np.isnan(raw[:, 0, 0]).mean() > MISSING or np.nanmedian(raw[:, [LHEEL, RHEEL], 1].max(1)) > height:
            continue   # lost the body, or the feet are cut off at the bottom
        body = fill_gaps(raw)
        if body is None:
            continue
        body, torso = smooth(body, 0.05 * span), torso_size(body)
        part = lambda lo, hi, at=fastest: body[max(0, int(at - first + lo * span)):max(1, int(at - first + hi * span) + 1)]
        hips = lambda points: (points[:, LH, 1] + points[:, RH, 1]) / 2   # y points down, so up is smaller
        if shot == "serve":
            after = part(0, 0.9)
            # one of the two moments can be off on a serve, so it's only "no jump" if both say so
            rise = [np.median(hips(part(-1.2, -0.6, at))) - hips(part(-0.6, 0.2, at)).min() for at in (fastest, hit)]
            out[-1]["jump"] = float(max(rise) / torso)
            out[-1]["leg_lift"] = float(np.percentile(np.abs(after[:, LA, 1] - after[:, RA, 1]), 95) / torso)
        else:
            out[-1]["feet_moved"] = float(np.ptp(part(-1.2, 0.2)[:, [LHEEL, RHEEL], 0], axis=0).max() / torso)
    return out


def odd_feet(shot, swings, numbers):
    """
    Swings where the feet did something very different from this player's usual.
    Returns [{"name": what, "swings": [numbers]}]
    """
    out = []
    for name in FEET[shot]:
        vals = [(number, swing[name]) for number, swing in zip(numbers, swings) if swing.get(name) is not None]
        if len(vals) < NEED:
            continue
        usual = float(np.median([value for _, value in vals]))
        if name == "leg_lift":
            bad = [number for number, value in vals if value > 0.8 and value > 2.5 * usual]
        else:
            enough = 0.5 if name == "feet_moved" else 0.25   # it has to be something they normally do
            bad = [number for number, value in vals if usual > enough and value < usual / 3]
        if bad:
            out.append({"name": name, "swings": bad})
    return out
