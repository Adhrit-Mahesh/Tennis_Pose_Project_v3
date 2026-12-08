"""
pose_extraction.py
Finds the body in each picture using MediaPipe.
MediaPipe finds 33 points, we only keep the 13 that matter for tennis.
"""
import json
import os
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path


mp_pose = mp.solutions.pose

# MediaPipe point number -> name. These are the ones we keep.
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
    Find the body points in one picture.

    Returns:
        {joint_name: {x, y, z, visibility}} or None if no person was found.
        x and y go from 0 to 1 across the picture (0,0 is the top left corner).
        visibility is how sure MediaPipe is that it can see that joint.
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV loads colors as BGR, MediaPipe wants RGB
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
    Find the body points in every picture in a folder.

    Saves everything to output_dir/keypoints.json and also returns it.
    If no person was found in a picture, its keypoints are None.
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
