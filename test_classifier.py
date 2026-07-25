import json
import numpy as np
from src.feature_engineering import extract_feature_sequence
from src.segmentation import label_frames
from src.shot_classification import ShotClassifier, aggregate_sequence_features

# Load already-saved keypoints — no video processing needed
with open("data/user_sessions/test002/keypoints/keypoints.json") as f:
    keypoint_records = json.load(f)

# Run the downstream pipeline
feature_sequence = extract_feature_sequence(keypoint_records)
labeled_frames = label_frames(feature_sequence, hand="right")
feature_vec = aggregate_sequence_features(labeled_frames)

# Classify
classifier = ShotClassifier(
    model_path="models/shot_classifier/model.pkl",
    scaler_path="models/shot_classifier/scaler.pkl",
)
result = classifier.predict(feature_vec)

print("Shot type:  ", result["shot"])
print("Confidence: ", round(result["confidence"] * 100, 1), "%")
print("\nAll probabilities:")
for shot, prob in result["probabilities"].items():
    print(f"  {shot:<30} {round(prob * 100, 1)}%")