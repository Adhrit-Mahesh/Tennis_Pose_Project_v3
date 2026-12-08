"""
feature_engineering.py
Turns body points into useful measurements: joint angles, distances,
heights and speeds. The model and the form checker both use these numbers.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Small math helpers
# ---------------------------------------------------------------------------

def _vec(a: dict, b: dict) -> np.ndarray:
    """Arrow from point a to point b (only x and y, ignores depth)."""
    return np.array([b["x"] - a["x"], b["y"] - a["y"]])


def joint_angle(a: dict, vertex: dict, c: dict) -> float:
    """
    Angle in degrees at the middle point.
    Example: shoulder, elbow, wrist gives the elbow bend (180 = straight arm).
    The tiny 1e-8 stops a divide by zero if two points land on top of each other.
    """
    v1 = _vec(vertex, a)
    v2 = _vec(vertex, c)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8
    cos_a = np.dot(v1, v2) / denom
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def mirror_keypoints(keypoints: dict | None) -> dict | None:
    """
    Flip a frame left-to-right and swap left/right joint names.
    Lets a lefty's swing look like a righty's, so the model (trained on
    righties) and all the "_right" form rules work for left handed players too.
    """
    if keypoints is None:
        return None
    mirrored = {}
    for name, p in keypoints.items():
        if name.startswith("left_"):
            new_name = "right_" + name[len("left_"):]
        elif name.startswith("right_"):
            new_name = "left_" + name[len("right_"):]
        else:
            new_name = name
        mirrored[new_name] = {**p, "x": 1.0 - p["x"]}
    return mirrored


# ---------------------------------------------------------------------------
# Per-frame features
# ---------------------------------------------------------------------------

def compute_frame_features(keypoints: dict) -> dict:
    """
    Get all the measurements for one frame.

    Args:
        keypoints: body points from pose_extraction, {joint_name: {x, y, z, visibility}}

    Returns:
        {measurement_name: number}. Empty if no body was found in the frame.
    """
    if keypoints is None:
        return {}

    kp = keypoints
    features = {}

    # --- Joint angles ---
    try:
        features["elbow_angle_right"] = joint_angle(
            kp["right_shoulder"], kp["right_elbow"], kp["right_wrist"]
        )
        features["elbow_angle_left"] = joint_angle(
            kp["left_shoulder"], kp["left_elbow"], kp["left_wrist"]
        )
        features["knee_angle_right"] = joint_angle(
            kp["right_hip"], kp["right_knee"], kp["right_ankle"]
        )
        features["knee_angle_left"] = joint_angle(
            kp["left_hip"], kp["left_knee"], kp["left_ankle"]
        )
        features["shoulder_angle_right"] = joint_angle(
            kp["right_elbow"], kp["right_shoulder"], kp["right_hip"]
        )
        features["shoulder_angle_left"] = joint_angle(
            kp["left_elbow"], kp["left_shoulder"], kp["left_hip"]
        )
        features["hip_angle_right"] = joint_angle(
            kp["right_shoulder"], kp["right_hip"], kp["right_knee"]
        )
    except KeyError:
        pass

    # --- Distances ---
    # divided by torso length so it doesnt matter how close you are to the camera
    try:
        torso_len = np.linalg.norm(_vec(kp["left_shoulder"], kp["left_hip"])) + 1e-8
        features["wrist_to_hip_right"] = (
            np.linalg.norm(_vec(kp["right_wrist"], kp["right_hip"])) / torso_len
        )
        features["wrist_to_hip_left"] = (
            np.linalg.norm(_vec(kp["left_wrist"], kp["left_hip"])) / torso_len
        )
        features["wrist_to_shoulder_right"] = (
            np.linalg.norm(_vec(kp["right_wrist"], kp["right_shoulder"])) / torso_len
        )
    except KeyError:
        pass

    # --- Heights ---
    try:
        # y=0 is top of frame, y=1 is bottom; lower y = higher position
        features["wrist_height_right"] = kp["right_wrist"]["y"]
        features["wrist_height_left"]  = kp["left_wrist"]["y"]
        features["elbow_height_right"] = kp["right_elbow"]["y"]
    except KeyError:
        pass

    # --- Body turn ---
    # rough guess at how turned you are: how far apart the shoulders (and hips)
    # look left to right. positive vs negative tells which way you're turned
    try:
        features["shoulder_rotation"] = kp["right_shoulder"]["x"] - kp["left_shoulder"]["x"]
        features["hip_rotation"]      = kp["right_hip"]["x"]      - kp["left_hip"]["x"]
    except KeyError:
        pass

    return features


# ---------------------------------------------------------------------------
# Speeds (needs two frames in a row)
# ---------------------------------------------------------------------------

def compute_velocity(kp_prev: dict, kp_curr: dict, dt: float = 1 / 30) -> dict:
    """
    How fast some joints moved between the last frame and this one.
    Units are "screen widths per second", not real meters.

    Args:
        kp_prev: body points from the frame before
        kp_curr: body points from this frame
        dt: seconds between the two frames

    Returns:
        speed plus left/right (vx) and up/down (vy) speed for each joint
    """
    velocities = {}
    joints = ["right_wrist", "left_wrist", "right_elbow", "right_shoulder"]

    for joint in joints:
        if kp_prev and kp_curr and joint in kp_prev and joint in kp_curr:
            dx = (kp_curr[joint]["x"] - kp_prev[joint]["x"]) / dt
            dy = (kp_curr[joint]["y"] - kp_prev[joint]["y"]) / dt
            velocities[f"{joint}_speed"] = float(np.sqrt(dx**2 + dy**2))
            velocities[f"{joint}_vx"]    = float(dx)
            velocities[f"{joint}_vy"]    = float(dy)

    return velocities


# ---------------------------------------------------------------------------
# Do it for a whole video
# ---------------------------------------------------------------------------

def extract_feature_sequence(keypoint_records: list[dict]) -> list[dict]:
    """
    Get measurements + speeds for every frame.

    Args:
        keypoint_records: the list from pose_extraction.process_frame_directory()

    Returns:
        [{frame_idx, features}, ...] one per frame
    """
    feature_sequence = []

    for i, record in enumerate(keypoint_records):
        kp_curr = record.get("keypoints")
        kp_prev = keypoint_records[i - 1].get("keypoints") if i > 0 else None

        frame_feats = compute_frame_features(kp_curr)
        vel_feats   = compute_velocity(kp_prev, kp_curr) if kp_prev else {}

        feature_sequence.append({
            "frame_idx": record["frame_idx"],
            "features": {**frame_feats, **vel_feats},
        })

    return feature_sequence
