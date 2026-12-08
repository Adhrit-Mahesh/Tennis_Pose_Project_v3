"""
pipeline.py
Runs every step in order, start to finish:
  video -> pictures -> body points -> measurements -> swing phases
        -> which shot -> form check -> feedback
"""
import json
import os
from pathlib import Path

from src.video_processing     import extract_frames, get_video_metadata
from src.pose_extraction      import process_frame_directory
from src.feature_engineering  import extract_feature_sequence, mirror_keypoints
from src.segmentation         import label_frames
from src.shot_classification  import classify_shot_heuristic, ShotClassifier
from src.biomechanics_engine  import check_form
from src.feedback_engine      import generate_feedback


def analyze_video(
    video_path: str,
    session_id: str,
    model_path: str | None = None,
    hand: str = "right",
    sample_fps: int = 30,
) -> dict:
    """
    Take one video and return coaching feedback.

    Args:
        video_path:  the video to look at
        session_id:  name for this run, results go in data/user_sessions/<session_id>
        model_path:  path to model.pkl. leave empty to use models/shot_classifier
                     (if no model is found it uses the simple rules instead)
        hand:        "right" or "left" handed player
        sample_fps:  how many pictures to grab per second of video

    Returns:
        dict with the video info, shot type, form errors and feedback.
        also saved as analysis.json in the session folder
    """
    base_dir = Path("data/user_sessions") / session_id
    frames_dir   = str(base_dir / "frames")
    keypoints_dir = str(base_dir / "keypoints")

    # --- Stage 1: Video metadata ---
    print(f"[1/6] Reading video metadata...")
    metadata = get_video_metadata(video_path)

    # --- Stage 1.5: Slow down normal speed phone videos ---
    # TODO: this repeats frames, it doesnt add new ones. see notes about using real slow mo instead
    if metadata["fps"] >= 50:
        print(f"[~] Video is already {metadata['fps']:.0f}fps, skipping slowdown.")
    else:
        print(f"[~] Normal speed video detected — slowing down 4x...")
        from src.video_processing import slow_down_video
        slowed_path = str(base_dir / "slowed.mp4")
        video_path = slow_down_video(video_path, slowed_path, slowdown_factor=4.0)

    # --- Stage 2: Frame extraction ---
    print(f"[2/6] Extracting frames at {sample_fps} fps...")
    frame_paths = extract_frames(video_path, frames_dir, fps=sample_fps)
    print(f"      {len(frame_paths)} frames extracted.")

    # --- Stage 3: Pose estimation ---
    print(f"[3/6] Running pose estimation...")
    keypoint_records = process_frame_directory(frames_dir, keypoints_dir)

    # --- Stage 4: Feature engineering ---
    print(f"[4/6] Computing biomechanical features...")
    if hand == "left":
        # mirror lefties so everything after this can treat them as righties
        keypoint_records = [
            {**r, "keypoints": mirror_keypoints(r["keypoints"])} for r in keypoint_records
        ]
    feature_sequence = extract_feature_sequence(keypoint_records)
    # drop frames where no body was found, same as data_generation does for training
    feature_sequence = [f for f in feature_sequence if f["features"]]
    if not feature_sequence:
        raise ValueError("No body detected in this video. Try better lighting or framing.")

    # --- Stage 5: Segmentation ---
    print(f"[5/6] Segmenting swing phases...")
    labeled_frames = label_frames(feature_sequence, hand="right")  # lefties were mirrored above

    # --- Stage 6: Shot classification ---
    print(f"[6/6] Classifying shot type...")
    model_dir  = Path(model_path).parent if model_path else Path("models/shot_classifier")
    model_pkl  = str(model_dir / "model.pkl")
    scaler_pkl = str(model_dir / "scaler.pkl")

    if os.path.exists(model_pkl) and os.path.exists(scaler_pkl):
        from src.shot_classification import aggregate_sequence_features
        classifier = ShotClassifier(model_pkl, scaler_pkl)
        feature_vec = aggregate_sequence_features(labeled_frames)
        classification = classifier.predict(feature_vec)
        shot_type = classification["shot"]
        # if the model isnt sure, say so instead of acting confident
        classification["low_confidence"] = classification["confidence"] < 0.6
    else:
        shot_type = classify_shot_heuristic(labeled_frames)
        classification = {"shot": shot_type, "confidence": None, "method": "heuristic"}

    # --- Form check against the rules in biomechanics_engine ---
    errors = check_form(shot_type, labeled_frames)

    # --- Feedback generation ---
    feedback = generate_feedback(shot_type, errors)
    pose_found = len(feature_sequence)
    if classification.get("low_confidence"):
        feedback["warning"] = (
            "Not sure what shot this is. Try filming from the side with your whole body in frame."
        )
    elif pose_found < 0.5 * len(frame_paths):
        feedback["warning"] = (
            "Your body was only found in some frames, so feedback may be off. "
            "Try better lighting or stand further from the camera."
        )

    # --- Assemble output ---
    result = {
        "session_id":    session_id,
        "video_path":    video_path,
        "metadata":      metadata,
        "classification": classification,
        "errors":        errors,
        "feedback":      feedback,
        "frame_count":   len(frame_paths),
        "pose_detected": sum(1 for r in keypoint_records if r["keypoints"] is not None),
    }

    # Save result to session directory
    out_path = str(base_dir / "analysis.json")
    base_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nAnalysis saved to {out_path}")

    return result
