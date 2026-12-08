"""
feature_engineering.py
Computes joint angles, velocities, and distances from raw keypoints.
These are the numerical features fed into the classifier and biomechanics engine.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _vec(a: dict, b: dict) -> np.ndarray:
    """2D vector from point a to point b (using x, y only)."""
    return np.array([b["x"] - a["x"], b["y"] - a["y"]])


def joint_angle(a: dict, vertex: dict, c: dict) -> float:
    """
    Angle in degrees at `vertex` in the triangle a-vertex-c.
    Uses the dot-product formula; safe against zero-length vectors.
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
    Compute biomechanically relevant features from a single frame's keypoints.

    Args:
        keypoints: Output of pose_extraction — {landmark_name: {x,y,z,visibility}}

    Returns:
        Flat dict of float feature values. Empty dict if keypoints is None.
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

    # --- Distances (normalized to torso length for scale-invariance) ---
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

    # --- Absolute positions (useful for contact-point detection) ---
    try:
        # y=0 is top of frame, y=1 is bottom; lower y = higher position
        features["wrist_height_right"] = kp["right_wrist"]["y"]
        features["wrist_height_left"]  = kp["left_wrist"]["y"]
        features["elbow_height_right"] = kp["right_elbow"]["y"]
    except KeyError:
        pass

    # --- Shoulder rotation proxy (horizontal diff between shoulders) ---
    try:
        features["shoulder_rotation"] = kp["right_shoulder"]["x"] - kp["left_shoulder"]["x"]
        features["hip_rotation"]      = kp["right_hip"]["x"]      - kp["left_hip"]["x"]
    except KeyError:
        pass

    return features


# ---------------------------------------------------------------------------
# Velocity features (requires two consecutive frames)
# ---------------------------------------------------------------------------

def compute_velocity(kp_prev: dict, kp_curr: dict, dt: float = 1 / 30) -> dict:
    """
    Estimate joint velocities (normalized units/sec) between two frames.

    Args:
        kp_prev: Keypoints from frame t-1.
        kp_curr: Keypoints from frame t.
        dt: Time between frames in seconds.

    Returns:
        Dict of {joint_velocity: float} for key joints.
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
# Sequence-level feature extraction
# ---------------------------------------------------------------------------

def extract_feature_sequence(keypoint_records: list[dict]) -> list[dict]:
    """
    Build a feature vector for each frame in a session.

    Args:
        keypoint_records: Output of pose_extraction.process_frame_directory()

    Returns:
        List of dicts: {frame_idx, frame_features} including velocity features.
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
