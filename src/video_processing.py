"""
video_processing.py
Handles video ingestion and frame extraction.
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
    Slow down a video by the given factor using ffmpeg.
    A factor of 4.0 turns a 30fps video into the equivalent
    of 120fps slow motion.

    Args:
        video_path:      Path to input video
        output_path:     Where to save the slowed video
        slowdown_factor: How much to slow it down (2.0 = half speed, 4.0 = quarter speed)

    Returns:
        Path to the slowed video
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
    Extract frames from a video at a given FPS.

    Args:
        video_path: Path to input video file.
        output_dir: Directory to save extracted frames.
        fps: Frames per second to sample.

    Returns:
        List of saved frame file paths.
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
    """Return basic metadata about a video file."""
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
