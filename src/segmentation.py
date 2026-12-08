"""
segmentation.py
Detects and labels swing phases within a sequence of frames.

Phases for groundstrokes (forehand / backhand):
  1. ready       — neutral ready position
  2. backswing   — racket taken back
  3. loading     — weight transfer, coil
  4. contact     — approximate ball-strike frame
  5. follow_through — arm continues past contact

For serve:
  1. ready
  2. trophy      — arm up, ball toss
  3. loading     — knee bend, shoulder drop
  4. contact     — highest wrist point
  5. follow_through
"""
import numpy as np


# ---------------------------------------------------------------------------
# Heuristic phase detector (rule-based, no model required)
# Used before the shot classifier is trained.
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
    Divide a feature sequence into swing phases.

    Returns a dict of phase_name -> (start_frame, end_frame).
    This is a simple heuristic split; replace with a trained classifier later.
    """
    n = len(feature_sequence)
    if n == 0:
        return {}

    contact = detect_contact_frame(feature_sequence, hand)

    # Rough proportional split when we don't yet have a trained segmenter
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
    Attach a phase label to every frame record.

    Returns:
        feature_sequence with an added "phase" key per record.
    """
    phases = segment_swing(feature_sequence, hand)
    labeled = [dict(rec) for rec in feature_sequence]  # shallow copy

    for phase, (start, end) in phases.items():
        for rec in labeled[start:end + 1]:
            rec["phase"] = phase

    # Fill any unlabeled frames
    for rec in labeled:
        rec.setdefault("phase", "unknown")

    return labeled
