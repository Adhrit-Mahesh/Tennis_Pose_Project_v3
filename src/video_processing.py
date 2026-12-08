"""
video_processing.py
Loads videos and cuts them into still pictures (frames).
"""
import cv2
import os
from pathlib import Path
import ffmpeg


def slow_down_video(
    video_path: str,
    output_path: str,
    slowdown_factor: float = 4.0,
) -> str:
    """
    Make a slowed down copy of a video with ffmpeg.

    Heads up: this just stretches the video. It doesnt create new in-between
    frames, so it is NOT the same as filming in real slow mo.

    Args:
        video_path:      the video to slow down
        output_path:     where to save the slow copy
        slowdown_factor: 2.0 = half speed, 4.0 = quarter speed

    Returns:
        path to the slow copy
    """

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    (
        ffmpeg
        .input(video_path)
        .filter('setpts', f'{slowdown_factor}*PTS')
        .output(output_path, vcodec='libx264')
        .overwrite_output()
        .run(quiet=True)
    )

    print(f"Slowed video ({slowdown_factor}x) saved to {output_path}")
    return output_path

def extract_frames(video_path: str, output_dir: str, fps: int = 30) -> list[str]:
    """
    Save pictures from a video as .jpg files.

    Args:
        video_path: the video
        output_dir: folder to put the pictures in
        fps: how many pictures to keep per second of video

    Returns:
        list of the saved picture file paths
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    interval = max(1, int(video_fps / fps))
    frame_paths = []
    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            fname = os.path.join(output_dir, f"frame_{saved_idx:05d}.jpg")
            cv2.imwrite(fname, frame)
            frame_paths.append(fname)
            saved_idx += 1
        frame_idx += 1

    cap.release()
    return frame_paths


def get_video_metadata(video_path: str) -> dict:
    """Get the basic info about a video: fps, number of frames, size, length in seconds."""
    cap = cv2.VideoCapture(video_path)
    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "duration_sec": cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1, cap.get(cv2.CAP_PROP_FPS)),
    }
    cap.release()
    return meta
