"""
shot_classification.py
Loads a trained TensorFlow model and classifies shot type from feature vectors.

Shot classes:
  0 — forehand_groundstroke
  1 — backhand_groundstroke
  2 — serve
  3 — forehand_volley
  4 — backhand_volley
  5 — overhead

Training happens in notebooks/model_training.ipynb.
This module handles inference only.
"""
import numpy as np

# Feature order must match the training pipeline exactly.
# Update this list as feature_engineering.py evolves.
FEATURE_ORDER = [
    "elbow_angle_right",
    "elbow_angle_left",
    "knee_angle_right",
    "knee_angle_left",
    "shoulder_angle_right",
    "shoulder_angle_left",
    "hip_angle_right",
    "wrist_to_hip_right",
    "wrist_to_hip_left",
    "wrist_to_shoulder_right",
    "wrist_height_right",
    "wrist_height_left",
    "elbow_height_right",
    "shoulder_rotation",
    "hip_rotation",
    "right_wrist_speed",
    "right_elbow_speed",
]

SHOT_LABELS = [
    "forehand_groundstroke",
    "backhand_groundstroke",
    "serve",
    "forehand_volley",
    "backhand_volley",
    "overhead",
]


def features_to_vector(feature_dict: dict) -> np.ndarray:
    """Convert a feature dict to a fixed-length numpy vector."""
    return np.array(
        [feature_dict.get(k, 0.0) for k in FEATURE_ORDER],
        dtype=np.float32,
    )


def aggregate_sequence_features(labeled_frames: list[dict]) -> np.ndarray:
    """
    Reduce a full swing's frame-level features to a single vector
    by averaging features within each phase and concatenating.

    This gives the model both temporal structure and a fixed input size.
    """
    phases = ["backswing", "loading", "contact", "follow_through"]
    phase_vecs = []

    for phase in phases:
        phase_frames = [f for f in labeled_frames if f.get("phase") == phase]
        if phase_frames:
            vecs = np.array([features_to_vector(f["features"]) for f in phase_frames])
            phase_vecs.append(vecs.mean(axis=0))
        else:
            phase_vecs.append(np.zeros(len(FEATURE_ORDER), dtype=np.float32))

    return np.concatenate(phase_vecs)  # shape: (4 * len(FEATURE_ORDER),)


class ShotClassifier:
    """Wraps the trained RandomForest model for inference."""

    def __init__(self, model_path: str, scaler_path: str):
        import pickle
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

    def predict(self, feature_vector: np.ndarray) -> dict:
        """
        Args:
            feature_vector: 1D numpy array from aggregate_sequence_features()

        Returns:
            {"shot": str, "confidence": float, "probabilities": dict}
        """
        x = self.scaler.transform(feature_vector[np.newaxis, :])
        probs = self.model.predict_proba(x)[0]
        idx = int(np.argmax(probs))
        # model.classes_ holds the real label number for each column.
        # only 3 of the 6 shots are trained right now so column 2 isnt always label 2
        labels = [SHOT_LABELS[int(c)] for c in self.model.classes_]

        return {
            "shot": labels[idx],
            "confidence": float(probs[idx]),
            "probabilities": {labels[i]: float(p) for i, p in enumerate(probs)},
        }

# ---------------------------------------------------------------------------
# Convenience: classify without loading a model (rule-based fallback)
# Useful during development before the model is trained.
# ---------------------------------------------------------------------------

def classify_shot_heuristic(labeled_frames: list[dict]) -> str:
    """
    Rule-based shot classification from swing features.
    Returns one of the SHOT_LABELS strings.
    """
    contact_frames = [f for f in labeled_frames if f.get("phase") == "contact"]
    if not contact_frames:
        return "unknown"

    cf = contact_frames[0]["features"]
    wrist_height = cf.get("wrist_height_right", 0.5)
    shoulder_rot = cf.get("shoulder_rotation", 0.0)
    wrist_speed  = cf.get("right_wrist_speed", 0.0)

    # Serve: wrist very high at contact
    if wrist_height < 0.25:
        return "serve"

    # Overhead: wrist high, fast
    if wrist_height < 0.35 and wrist_speed > 1.5:
        return "overhead"

    # Forehand vs backhand: shoulder rotation direction
    if shoulder_rot > 0:
        return "forehand_groundstroke"
    else:
        return "backhand_groundstroke"
