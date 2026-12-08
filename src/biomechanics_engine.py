"""
biomechanics_engine.py
Checks your form against a list of rules.

Each rule says "during this phase, this measurement should be between X and Y".
Anything outside the range gets reported as an error with a tip on how to fix it.
"""
import numpy as np

# ---------------------------------------------------------------------------
# The rules: shot -> phase -> measurement: (lowest ok, highest ok, tip)
# Angles are in degrees. Heights go 0 (top of video) to 1 (bottom).
# These are starting guesses from coaching material, adjust them once
# there's real footage to compare against.
# ---------------------------------------------------------------------------

FORM_RULES = {
    "forehand_groundstroke": {
        "loading": {
            "knee_angle_right": (110, 160, "Bend your knees more on the loading phase for better power transfer."),
            "knee_angle_left":  (110, 160, "Keep both knees bent when loading."),
            "shoulder_rotation": (0.05, 1.0, "Rotate your shoulders fully on the backswing."),
        },
        "contact": {
            "elbow_angle_right": (140, 175, "Arm should be nearly extended at contact. Avoid a bent elbow."),
            "wrist_height_right": (0.1, 0.6, "Contact point looks too low or too high. Aim for waist-to-chest height."),
            "shoulder_rotation":  (-0.5, 0.5, "Shoulders should be square to the net at contact."),
        },
        "follow_through": {
            "elbow_height_right": (0.0, 0.5, "Follow through should carry the arm up and over the opposite shoulder."),
        },
    },
    "backhand_groundstroke": {
        "loading": {
            "knee_angle_right": (110, 160, "Bend your knees more to load power."),
            "shoulder_rotation": (-1.0, -0.05, "Rotate shoulders away from the net on backhand backswing."),
        },
        "contact": {
            "elbow_angle_left":  (140, 175, "Extend the lead arm at contact on the backhand."),
            "wrist_height_left":  (0.2, 0.65, "Contact point is outside ideal range."),
        },
    },
    "serve": {
        "loading": {
            "knee_angle_right": (90, 140, "Deep knee bend is needed for a powerful serve."),
            "elbow_angle_right": (70, 110, "Keep the elbow at roughly 90° during the trophy position."),
        },
        "contact": {
            "wrist_height_right": (0.0, 0.2, "Extend fully upward. Contact should be at maximum reach."),
            "elbow_angle_right":  (155, 180, "Arm should be fully extended at serve contact."),
        },
    },
}


def check_form(shot_type: str, labeled_frames: list[dict]) -> list[dict]:
    """
    Check one swing against the rules for its shot type.

    Args:
        shot_type: the shot name, like "forehand_groundstroke"
        labeled_frames: frames with a phase name on each (from segmentation.label_frames)

    Returns:
        a list of problems found, each one has:
        phase, feature, value, expected_range, message, severity (low/medium/high)
    """
    errors = []
    rules = FORM_RULES.get(shot_type, {})

    for phase, phase_rules in rules.items():
        phase_frames = [f for f in labeled_frames if f.get("phase") == phase]
        if not phase_frames:
            continue

        # average each measurement over the whole phase so one shaky frame doesnt matter
        avg_features: dict = {}
        for rec in phase_frames:
            for k, v in rec["features"].items():
                avg_features[k] = avg_features.get(k, [])
                avg_features[k].append(v)
        avg_features = {k: float(np.mean(v)) for k, v in avg_features.items()}

        for feature, (lo, hi, message) in phase_rules.items():
            value = avg_features.get(feature)
            if value is None:
                continue
            if not (lo <= value <= hi):
                # how far outside the range, compared to how wide the range is.
                # the old fixed 10/20 cutoffs only made sense for angles, so
                # heights and rotation (0-1 numbers) were always "low"
                deviation = max(lo - value, value - hi)
                ratio = deviation / (hi - lo)
                severity = "high" if ratio > 0.5 else "medium" if ratio > 0.25 else "low"
                errors.append({
                    "phase":          phase,
                    "feature":        feature,
                    "value":          round(value, 2),
                    "expected_range": (lo, hi),
                    "message":        message,
                    "severity":       severity,
                })

    return errors
