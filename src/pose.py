"""
pose.py
Finds the body in each frame with MediaPipe and keeps two things:
  the 3D "world" points: x, y, z in meters, centered on the hips. Almost everything uses these.
  the picture points: where the body is in the picture, in pixels. Only feet.py uses these.
"""
import cv2
import mediapipe as mp
import numpy as np

# the 13 MediaPipe points we use, in the order features.py expects:
# nose, then left/right shoulder, elbow, wrist, hip, knee, ankle
IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


# the same 13 plus both heels, for the picture points
SPOT_IDX = IDX + [29, 30]


def body_points(frames):
    """
    Frames in, (world, spots, height) out. Frames with no body are NaN.
    world = (n_frames, 13, 4), spots = (n_frames, 15, 2) in pixels, height = of the picture.
    """
    out, spots, height = [], [], 0
    with mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        for frame in frames:
            height, width = frame.shape[:2]
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                lm = res.pose_world_landmarks.landmark
                out.append([[lm[i].x, lm[i].y, lm[i].z, lm[i].visibility] for i in IDX])
                lm = res.pose_landmarks.landmark
                spots.append([[lm[i].x * width, lm[i].y * height] for i in SPOT_IDX])
            else:
                out.append(np.full((13, 4), np.nan))
                spots.append(np.full((15, 2), np.nan))
    return np.array(out, np.float32), np.array(spots, np.float32), height


def world_points(frames):
    """Just the 3D points."""
    return body_points(frames)[0]


# Phones save upright video sideways, plus a note saying how far to turn it
TURN = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def read_video(path, max_fps=125):
    """
    Yield the frames of a video. Slow-mo frames are kept (the old version threw most away).
    Only very high speed video (240 fps) is thinned out, to save time.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("I couldn't open that video. Try saving it as an .mp4 and picking it again.")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)   # some computers turn it for us and some don't, so always do it here
    turn = TURN.get(round(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360)
    every = max(1, round(cap.get(cv2.CAP_PROP_FPS) / max_fps))
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % every == 0:
                yield frame if turn is None else cv2.rotate(frame, turn)
            i += 1
    finally:
        cap.release()   # always close it, or Windows won't let the video be deleted
