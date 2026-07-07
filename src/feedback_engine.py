"""
feedback_engine.py
Translates biomechanics errors into:
  1. Form adjustment cues  (what to fix and how)
  2. Practice drills       (targeted exercises)
  3. Shot placement tips   (tactical suggestions)
"""

# ---------------------------------------------------------------------------
# Drill library keyed by the feature/error pattern
# ---------------------------------------------------------------------------

DRILL_MAP = {
    "knee_angle_right": {
        "drill": "Wall sit + swing shadow",
        "description": (
            "Do a wall sit at 120° knee bend. While holding the position, "
            "shadow swing your racket arm 20 times. Builds muscle memory for "
            "staying low throughout the stroke."
        ),
        "duration": "3 sets × 20 reps",
    },
    "knee_angle_left": {
        "drill": "Split-step and load",
        "description": (
            "From the ready position, do a split step, then immediately coil "
            "into your backswing while keeping both knees bent. "
            "Repeat 30 times focusing on knee depth."
        ),
        "duration": "3 sets × 30 reps",
    },
    "elbow_angle_right": {
        "drill": "Fence drill",
        "description": (
            "Stand 6 inches from a fence and practice your swing. "
            "A bent elbow will hit the fence — this enforces full arm extension at contact."
        ),
        "duration": "3 sets × 20 shadow swings",
    },
    "elbow_angle_left": {
        "drill": "Two-hand backhand extension drill",
        "description": (
            "Shadow swing focusing on pushing the lead arm through contact. "
            "Hold the follow-through for 2 seconds each rep."
        ),
        "duration": "3 sets × 20 reps",
    },
    "shoulder_rotation": {
        "drill": "Unit turn drill",
        "description": (
            "Place a racket across your shoulders. Practice turning your upper "
            "body so the racket points toward the back fence on backswing. "
            "Develops proper shoulder coil."
        ),
        "duration": "50 slow unit turns",
    },
    "wrist_height_right": {
        "drill": "Tee-ball contact drill",
        "description": (
            "Place a ball on a cone at your ideal contact height (waist level). "
            "Hit the stationary ball focusing on making contact at that height "
            "with a full swing."
        ),
        "duration": "3 sets × 15 balls",
    },
    "default": {
        "drill": "Slow-motion shadow swings",
        "description": (
            "Record yourself doing 10 slow-motion shadow swings. "
            "Watch the footage and compare to the target position flagged."
        ),
        "duration": "10 reps, filmed",
    },
}

# ---------------------------------------------------------------------------
# Shot placement tips keyed by shot type
# ---------------------------------------------------------------------------

PLACEMENT_TIPS = {
    "forehand_groundstroke": [
        "Aim crosscourt to the opponent's backhand — it's the highest percentage shot and gives you the most net clearance.",
        "When inside the baseline, go for a down-the-line winner to the open court.",
        "Use heavy topspin when pulled wide to land the ball safely deep and buy recovery time.",
    ],
    "backhand_groundstroke": [
        "Drive crosscourt to the opponent's forehand to open the court for your forehand.",
        "A flat, down-the-line backhand winner is most effective when the opponent is pulled wide.",
        "Slice to change pace and keep the ball low when under pressure.",
    ],
    "serve": [
        "On the deuce side, a wide serve to the T opens the court; on the ad side, go out wide to pull them off the court.",
        "Vary pace and spin: a kick serve to the backhand in the ad court is statistically the highest-percentage second serve.",
        "Following a wide serve, move to cover the down-the-line return.",
    ],
    "forehand_volley": [
        "Angle the volley sharply crosscourt into the open court.",
        "When the opponent is at the baseline, deep volleys down the center reduce their angles.",
    ],
    "backhand_volley": [
        "Punch deep down the line to keep the opponent pinned.",
        "On a high ball, angle it sharply crosscourt.",
    ],
    "overhead": [
        "Hit behind the opponent if they are retreating — they can't change direction quickly.",
        "When the lob is short, smash down the middle for the highest margin.",
    ],
    "unknown": [
        "Work on consistency first — place the ball deep and crosscourt until shot type is confirmed.",
    ],
}



# ---------------------------------------------------------------------------
# PLAYER RESOURCES (YouTube videos, articles, etc.) keyed by shot type
# ---------------------------------------------------------------------------

# Error count thresholds for skill level
# 0-1 errors = advanced, 2-3 = intermediate, 4+ = beginner
RESOURCES = {
    "forehand_groundstroke": [
        {
            "level": "beginner",
            "title": "Perfect Forehand in 3 Easy Steps — Top Tennis Training",
            "url": "https://www.youtube.com/watch?v=5arVdubK9Pg",
            "description": "Fundamentals of grip, swing path, and follow-through for new players.",
            "channel": "Top Tennis Training",
        },
        {
            "level": "intermediate",
            "title": "Forehand Transformation — Power and Control — Top Tennis Training",
            "url": "https://www.youtube.com/watch?v=-sZ3madzfoA",
            "description": "Refining technique for more power and consistency.",
            "channel": "Top Tennis Training",
        },
        {
            "level": "advanced",
            "title": "Modern Forehand Technique — 8 Steps — Feel Tennis",
            "url": "https://www.feeltennis.net/modern-forehand-technique/",
            "description": "Advanced mechanics used by recreational and competitive players.",
            "channel": "Feel Tennis",
        },
    ],
    "backhand_groundstroke": [
        {
            "level": "beginner",
            "title": "Two-Handed Backhand for Beginners — Top Tennis Training",
            "url": "https://www.youtube.com/watch?v=YqgcykDGB2A",
            "description": "Step by step two-handed backhand foundations.",
            "channel": "Top Tennis Training",
        },
        {
            "level": "intermediate",
            "title": "3 Steps to a Perfect Two-Handed Backhand — Top Tennis Training",
            "url": "https://www.youtube.com/watch?v=dJ5bFtDVDPE",
            "description": "Refining the double-hander with power and topspin.",
            "channel": "Top Tennis Training",
        },
        {
            "level": "advanced",
            "title": "Djokovic vs Agassi Backhand Analysis — Top Tennis Training",
            "url": "https://www.youtube.com/watch?v=8V_KWh1Uoeo",
            "description": "Pro-level backhand mechanics broken down in slow motion.",
            "channel": "Top Tennis Training",
        },
    ],
    "serve": [
        {
            "level": "beginner",
            "title": "Tennis Serve for Beginners — Feel Tennis",
            "url": "https://www.youtube.com/watch?v=Q7Rejj-VXWA",
            "description": "Simple serve technique covering toss, trophy position, and contact.",
            "channel": "Feel Tennis",
        },
        {
            "level": "intermediate",
            "title": "5 Steps to a Powerful Serve — Top Tennis Training",
            "url": "https://www.youtube.com/watch?v=9nMkzFbMKKI",
            "description": "Adding power and consistency to your serve mechanics.",
            "channel": "Top Tennis Training",
        },
        {
            "level": "advanced",
            "title": "Advanced Serve Technique — Pronation and Spin — Top Tennis Training",
            "url": "https://www.youtube.com/watch?v=-sZ3madzfoA",
            "description": "Pronation, kick serve, and slice serve for competitive players.",
            "channel": "Top Tennis Training",
        },
    ],
    "unknown": [
        {
            "level": "beginner",
            "title": "Tennis Fundamentals — Forehand, Backhand and Serve",
            "url": "https://www.youtube.com/watch?v=YqgcykDGB2A",
            "description": "All-in-one beginner lesson covering every shot.",
            "channel": "Top Tennis Training",
        },
    ],
}


def get_resource_for_level(shot_type: str, error_count: int) -> dict:
    """
    Pick the right resource based on how many errors were detected.
    0-1 errors = advanced, 2-3 = intermediate, 4+ = beginner
    """
    resources = RESOURCES.get(shot_type, RESOURCES["unknown"])
    if error_count <= 1:
        level = "advanced"
    elif error_count <= 3:
        level = "intermediate"
    else:
        level = "beginner"

    for r in resources:
        if r["level"] == level:
            return r
    return resources[0]


# ---------------------------------------------------------------------------
# Main feedback generator
# ---------------------------------------------------------------------------

def generate_feedback(shot_type: str, errors: list[dict]) -> dict:
    """
    Produce actionable feedback from detected biomechanics errors.

    Args:
        shot_type: Classified shot string.
        errors:    Output of biomechanics_engine.check_form()

    Returns:
        {
            "shot_type": str,
            "form_cues": [str],          # prioritized, plain-language cues
            "drills":    [drill_dict],   # targeted practice drills
            "placement_tips": [str],     # shot placement guidance
            "error_count": int,
        }
    """
    # Sort errors: high severity first
    severity_order = {"high": 0, "medium": 1, "low": 2}
    sorted_errors = sorted(errors, key=lambda e: severity_order.get(e["severity"], 3))

    form_cues = [e["message"] for e in sorted_errors]

    # Pick drills for the top 3 errors (avoid overwhelming the user)
    drills = []
    seen_drills = set()
    for err in sorted_errors[:3]:
        drill = DRILL_MAP.get(err["feature"], DRILL_MAP["default"])
        if drill["drill"] not in seen_drills:
            drills.append(drill)
            seen_drills.add(drill["drill"])

    placement_tips = PLACEMENT_TIPS.get(shot_type, PLACEMENT_TIPS["unknown"])
    resource = get_resource_for_level(shot_type, len(errors))

    return {
        "shot_type":      shot_type,
        "form_cues":      form_cues,
        "drills":         drills,
        "placement_tips": placement_tips,
        "resource":       resource,
        "error_count":    len(errors),
    }