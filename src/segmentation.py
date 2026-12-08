"""
segmentation.py
Splits one swing into parts (phases) so we can check each part separately.

The phases we actually label right now:
  backswing      = racket going back
  loading        = the part right before contact (knees bent, body coiled)
  contact        = when the racket hits the ball
  follow_through = everything after contact

("ready" and the serve "trophy" position are not detected yet.)
"""
import numpy as np


# ---------------------------------------------------------------------------
# Simple rules for finding the phases (no machine learning here)
# ---------------------------------------------------------------------------

def detect_contact_frame(feature_sequence: list[dict], hand: str = "right") -> int:
    """
    Estimate the contact frame using wrist speed.
    Contact is approximated as the frame where the dominant wrist is
    moving fastest, since racket speed peaks right around contact.
    Falls back to the highest wrist point if there is no speed data.

    NOTE: returns a position in the list (0, 1, 2...), not the original
    video frame_idx. The old version returned frame_idx, which broke
    segment_swing() whenever the list was a clip from a longer video.

    Args:
        feature_sequence: Output of feature_engineering.extract_feature_sequence()
        hand: "right" or "left"

    Returns:
        List position of estimated contact.
    """
    if not feature_sequence:
        return 0

    speeds = np.array([rec["features"].get(f"{hand}_wrist_speed", 0.0) for rec in feature_sequence])
    if speeds.max() > 0:
        # light smoothing so one noisy frame doesnt win
        smooth = np.convolve(speeds, np.ones(3) / 3, mode="same")
        return int(np.argmax(smooth))

    # Lowest y = highest on screen
    heights = [rec["features"].get(f"wrist_height_{hand}", 1.0) for rec in feature_sequence]
    return int(np.argmin(heights))


def segment_swing(feature_sequence: list[dict], hand: str = "right") -> dict:
    """
    Find where each phase starts and ends.

    Finds contact first, then calls the 25% of frames before it "loading",
    everything before that "backswing", and everything after "follow_through".
    Rough, but good enough for now.

    Returns:
        {phase_name: (start_position, end_position)}
    """
    n = len(feature_sequence)
    if n == 0:
        return {}

    contact = detect_contact_frame(feature_sequence, hand)

    # rough split based on where contact is
    backswing_start  = 0
    loading_start    = max(0, contact - int(n * 0.25))
    contact_end      = min(n - 1, contact + 2)
    follow_start     = contact_end
    follow_end       = n - 1

    return {
        "backswing":      (backswing_start, loading_start),
        "loading":        (loading_start,   contact),
        "contact":        (contact,         contact_end),
        "follow_through": (follow_start,    follow_end),
    }


def label_frames(feature_sequence: list[dict], hand: str = "right") -> list[dict]:
    """
    Add a "phase" name to every frame.
    Frames that dont land in any phase get "unknown".
    """
    phases = segment_swing(feature_sequence, hand)
    labeled = [dict(rec) for rec in feature_sequence]  # copy so we dont change the original list

    for phase, (start, end) in phases.items():
        for rec in labeled[start:end + 1]:
            rec["phase"] = phase

    # anything left over gets "unknown"
    for rec in labeled:
        rec.setdefault("phase", "unknown")

    return labeled
