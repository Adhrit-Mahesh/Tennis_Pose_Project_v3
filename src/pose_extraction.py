"""
pose_extraction.py
Extracts 33-point body keypoints from frames using MediaPipe Pose.
"""
import json
import os
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path


mp_pose = mp.solutions.pose

# Key joints relevant to tennis biomechanics (subset of MediaPipe's 33)
LANDMARK_NAMES = {
    0:  "nose",
    11: "left_shoulder",  12: "right_shoulder",
    13: "left_elbow",     14: "right_elbow",
    15: "left_wrist",     16: "right_wrist",
    23: "left_hip",       24: "right_hip",
    25: "left_knee",      26: "right_knee",
    27: "left_ankle",     28: "right_ankle",
}


def extract_keypoints_from_frame(frame: np.ndarray, pose) -> dict | None:
    """
    Run MediaPipe Pose on a single BGR frame.

    Returns:
        Dict of landmark_name -> {x, y, z, visibility}, or None if no pose detected.
        Coordinates are normalized 0-1 relative to frame dimensions.
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if not result.pose_landmarks:
        return None

    keypoints = {}
    for idx, name in LANDMARK_NAMES.items():
        lm = result.pose_landmarks.landmark[idx]
        keypoints[name] = {
            "x": lm.x,
            "y": lm.y,
            "z": lm.z,
            "visibility": lm.visibility,
        }
    return keypoints


def process_frame_directory(frames_dir: str, output_dir: str) -> list[dict]:
    """
    Extract keypoints for all frames in a directory.

    Saves results to output_dir/keypoints.json and returns the list.
    Frames with no detectable pose will have keypoints=None in the output.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    frame_files = sorted(Path(frames_dir).glob("*.jpg"))
    all_keypoints = []

    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        for i, fpath in enumerate(frame_files):
            frame = cv2.imread(str(fpath))
            kp = extract_keypoints_from_frame(frame, pose)
            record = {
                "frame_idx": i,
                "frame_file": str(fpath),
                "keypoints": kp,
            }
            all_keypoints.append(record)

    out_path = os.path.join(output_dir, "keypoints.json")
    with open(out_path, "w") as f:
        json.dump(all_keypoints, f, indent=2)

    print(f"Saved keypoints for {len(all_keypoints)} frames -> {out_path}")
    return all_keypoints
