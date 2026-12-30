"""
pose.py
Finds the body in each frame with MediaPipe and keeps the 3D "world" points:
x, y, z in meters, centered on the hips. (The old version only kept screen x, y.)
"""
import cv2
import mediapipe as mp
import numpy as np

# the 13 MediaPipe points we use, in the order features.py expects:
# nose, then left/right shoulder, elbow, wrist, hip, knee, ankle
IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def world_points(frames):
    """List of frames in, (n_frames, 13, 4) array out. Frames with no body are NaN."""
    out = []
    with mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        for frame in frames:
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                lm = res.pose_world_landmarks.landmark
                out.append([[lm[i].x, lm[i].y, lm[i].z, lm[i].visibility] for i in IDX])
            else:
                out.append(np.full((13, 4), np.nan))
    return np.array(out, np.float32)


def read_video(path, max_fps=125):
    """
    Yield the frames of a video. Slow-mo frames are kept (the old version threw most away).
    Only very high speed video (240 fps) is thinned out, to save time.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    every = max(1, round(cap.get(cv2.CAP_PROP_FPS) / max_fps))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield frame
        i += 1
    cap.release()
