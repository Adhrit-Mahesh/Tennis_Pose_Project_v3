"""
data_generation.py
Makes training data for the model out of long slow mo videos
(like a 14 min video of only forehands).

Steps:
  1. find the body and get measurements for every frame of the video
  2. use wrist speed to find where each swing starts and ends
  3. cut out each swing
  4. squash each swing into one list of numbers
  5. save each one as a .json in data/features/ (train_model.py reads these)

Usage:
  from src.data_generation import build_dataset

  build_dataset(
      video_path="data/raw_videos/forehand.mp4",
      shot_label="forehand_groundstroke",
      output_dir="data/features",
  )
"""

import json
import os
import numpy as np
from pathlib import Path

from src.video_processing import extract_frames, get_video_metadata
from src.pose_extraction import process_frame_directory
from src.feature_engineering import extract_feature_sequence
from src.segmentation import label_frames
from src.shot_classification import aggregate_sequence_features, SHOT_LABELS


# shot name -> number, same order as SHOT_LABELS

LABEL_MAP = {label: idx for idx, label in enumerate(SHOT_LABELS)}


# ---------------------------------------------------------------------------
# Finding swings using wrist speed
# ---------------------------------------------------------------------------

def _smooth(signal: list[float], window: int = 5) -> list[float]:
    """Average each value with its neighbors to smooth out jumpy numbers."""
    out = []
    for i in range(len(signal)):
        start = max(0, i - window // 2)
        end = min(len(signal), i + window // 2 + 1)
        out.append(float(np.mean(signal[start:end])))
    return out


def detect_swing_boundaries(
    feature_sequence: list[dict],
    speed_key: str = "right_wrist_speed",
    threshold_percentile: float = 60.0,
    min_swing_frames: int = 15,
    min_gap_frames: int = 10,
) -> list[tuple[int, int]]:
    """
    Find where each swing starts and ends in a long video.

    A swing = a stretch where the wrist is moving faster than usual for this video.
    "Faster than usual" means faster than threshold_percentile % of all frames.

    Args:
        feature_sequence:     the list from extract_feature_sequence()
        speed_key:            which speed to watch
        threshold_percentile: 60 means "faster than 60% of frames counts as swinging"
        min_swing_frames:     shorter than this = just a twitch, ignore it
        min_gap_frames:       need this many slow frames in a row to end a swing

    Returns:
        [(start, end), ...] list positions for each swing
    """
    # Extract speed signal
    speeds = [
        rec["features"].get(speed_key, 0.0)
        for rec in feature_sequence
    ]
    speeds = _smooth(speeds, window=7)

    if not speeds or max(speeds) == 0:
        print("  WARNING: No wrist speed signal found. Check pose detection quality.")
        return []

    # the cutoff is based on this video's own speeds, so it works for fast and slow videos
    threshold = float(np.percentile(speeds, threshold_percentile))

    # walk through frame by frame and track when we go in and out of a swing
    active = [s > threshold for s in speeds]
    boundaries = []
    in_swing = False
    start = 0
    quiet_count = 0

    for i, is_active in enumerate(active):
        if is_active and not in_swing:
            in_swing = True
            start = i
            quiet_count = 0
        elif not is_active and in_swing:
            quiet_count += 1
            # a few slow frames are ok (arm slows down in the follow through)
            if quiet_count >= min_gap_frames:
                end = i - quiet_count
                if (end - start) >= min_swing_frames:
                    boundaries.append((start, end))
                in_swing = False
                quiet_count = 0
        elif is_active and in_swing:
            quiet_count = 0

    # video ended in the middle of a swing
    if in_swing:
        end = len(speeds) - 1
        if (end - start) >= min_swing_frames:
            boundaries.append((start, end))

    return boundaries


# ---------------------------------------------------------------------------
# Turn one swing into one training example
# ---------------------------------------------------------------------------

def extract_sample(
    feature_sequence: list[dict],
    start: int,
    end: int,
    shot_label: str,
    hand: str = "right",
) -> dict | None:
    """
    Turn one swing into one training example.

    Returns:
        {"feature_vector": [...], "label": number, "label_name": name,
         "frame_range": [start, end], "n_frames": count}
        or None if the swing is too short or no body was found in it
    """
    segment = feature_sequence[start:end + 1]

    # skip frames where no body was found
    valid = [f for f in segment if f["features"]]
    if len(valid) < 5:
        return None

    labeled = label_frames(valid, hand=hand)
    feature_vector = aggregate_sequence_features(labeled)

    # all zeros means nothing useful was measured, skip it
    if np.all(feature_vector == 0):
        return None

    label_int = LABEL_MAP.get(shot_label, -1)
    if label_int == -1:
        raise ValueError(f"Unknown shot label: '{shot_label}'. Valid: {list(LABEL_MAP.keys())}")

    return {
        "feature_vector": feature_vector.tolist(),
        "label":          label_int,
        "label_name":     shot_label,
        "frame_range":    [start, end],
        "n_frames":       len(segment),
    }


# ---------------------------------------------------------------------------
# Main function: video in, training examples out
# ---------------------------------------------------------------------------

def build_dataset(
    video_path: str,
    shot_label: str,
    output_dir: str = "data/features",
    sample_fps: int = 30,
    hand: str = "right",
    threshold_percentile: float = 60.0,
    min_swing_frames: int = 15,
    min_gap_frames: int = 10,
    session_id: str | None = None,
) -> list[dict]:
    """
    Turn one long video of a single shot type into training examples.

    Args:
        video_path:   the video (ex. a long clip of only forehands)
        shot_label:   what shot is in the video, ex. "forehand_groundstroke"
        output_dir:   where to save the .json files
        sample_fps:   pictures per second to grab (match the video's fps)
        hand:         "right" or "left"
        threshold_percentile: lower = finds more swings (but more false ones)
        min_swing_frames: see detect_swing_boundaries
        min_gap_frames:   see detect_swing_boundaries
        session_id:   folder name for the frames/keypoints. defaults to the video name

    Returns:
        list of the examples that got saved
    """
    if shot_label not in LABEL_MAP:
        raise ValueError(f"Unknown shot_label: '{shot_label}'. Valid: {list(LABEL_MAP.keys())}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # no name given, use the video's file name
    if session_id is None:
        session_id = Path(video_path).stem

    base_dir     = Path("data/user_sessions") / f"datagen_{session_id}"
    frames_dir   = str(base_dir / "frames")
    keypoints_dir = str(base_dir / "keypoints")

    # --- Stage 1: Video metadata ---
    meta = get_video_metadata(video_path)
    print(f"\n{'='*60}")
    print(f"Video:    {video_path}")
    print(f"Duration: {meta['duration_sec']:.1f}s  |  FPS: {meta['fps']}  |  {meta['frame_count']} frames")
    print(f"Shot:     {shot_label}")
    print(f"{'='*60}")

    # --- Stage 2: Frame extraction ---
    print(f"\n[1/4] Extracting frames at {sample_fps} fps...")
    frame_paths = extract_frames(video_path, frames_dir, fps=sample_fps)
    print(f"      {len(frame_paths)} frames extracted.")

    # --- Stage 3: Pose estimation ---
    print(f"[2/4] Running pose estimation (this may take a while for long videos)...")
    keypoint_records = process_frame_directory(frames_dir, keypoints_dir)
    detected = sum(1 for r in keypoint_records if r["keypoints"] is not None)
    print(f"      Pose detected in {detected}/{len(keypoint_records)} frames ({100*detected//len(keypoint_records)}%)")

    if detected / len(keypoint_records) < 0.5:
        print("  WARNING: Pose detected in fewer than 50% of frames.")
        print("  Consider better lighting, clearer background, or closer framing.")

    # --- Stage 4: Feature engineering ---
    print(f"[3/4] Computing features...")
    feature_sequence = extract_feature_sequence(keypoint_records)

    # --- Stage 5: Swing detection ---
    print(f"[4/4] Detecting individual swings...")
    boundaries = detect_swing_boundaries(
        feature_sequence,
        threshold_percentile=threshold_percentile,
        min_swing_frames=min_swing_frames,
        min_gap_frames=min_gap_frames,
    )
    print(f"      Found {len(boundaries)} swings.")

    if not boundaries:
        print("\n  No swings detected. Try lowering threshold_percentile (e.g. 50.0)")
        return []

    # --- Stage 6: Extract + save samples ---
    samples = []
    skipped = 0

    for i, (start, end) in enumerate(boundaries):
        sample = extract_sample(feature_sequence, start, end, shot_label, hand)
        if sample is None:
            skipped += 1
            continue

        # Save individual sample
        fname = f"{shot_label}_{session_id}_{i:04d}.json"
        fpath = os.path.join(output_dir, fname)
        with open(fpath, "w") as f:
            json.dump(sample, f)

        samples.append(sample)

    print(f"\n{'='*60}")
    print(f"Done.")
    print(f"  Swings detected:  {len(boundaries)}")
    print(f"  Samples saved:    {len(samples)}")
    print(f"  Skipped (bad):    {skipped}")
    print(f"  Output dir:       {output_dir}")
    print(f"{'='*60}\n")

    return samples


# ---------------------------------------------------------------------------
# Do a bunch of videos at once
# ---------------------------------------------------------------------------

def batch_build_dataset(
    video_label_pairs: list[tuple[str, str]],
    output_dir: str = "data/features",
    **kwargs,
) -> dict:
    """
    Run build_dataset on several videos.

    Args:
        video_label_pairs: [(video_path, shot_label), ...]
        output_dir:        where to save everything
        **kwargs:          any extra settings get passed to build_dataset()

    Returns:
        {shot_label: how many examples were saved}

    Example:
        batch_build_dataset([
            ("data/raw_videos/forehand.mp4",  "forehand_groundstroke"),
            ("data/raw_videos/backhand.mp4",  "backhand_groundstroke"),
            ("data/raw_videos/serve.mp4",     "serve"),
        ])
    """
    summary = {}
    for video_path, shot_label in video_label_pairs:
        print(f"\nProcessing {shot_label}...")
        samples = build_dataset(video_path, shot_label, output_dir, **kwargs)
        summary[shot_label] = len(samples)

    print("\n" + "="*60)
    print("BATCH COMPLETE")
    for label, count in summary.items():
        print(f"  {label:<30} {count} samples")
    total = sum(summary.values())
    print(f"  {'TOTAL':<30} {total} samples")
    print("="*60)

    return summary