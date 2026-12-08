import json
import os
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from src.shot_classification import SHOT_LABELS

# --- Load dataset ---
features_dir = "data/features"
X, y = [], []

for fname in os.listdir(features_dir):
    if fname.endswith(".json"):
        with open(os.path.join(features_dir, fname)) as f:
            sample = json.load(f)
        X.append(sample["feature_vector"])
        y.append(sample["label"])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(set(y))} classes")

# --- 5-fold cross validation (a more honest number than one split) ---
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(
    make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200, random_state=42)),
    X, y, cv=cv,
)
print(f"5-fold CV accuracy: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

# --- Train/val split ---
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- Scale features ---
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# --- Train ---
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# --- Evaluate ---
y_pred = model.predict(X_val)
present = sorted(set(y_train) | set(y_val))
labels = [SHOT_LABELS[i] for i in present]
print("\nClassification Report:")
print(classification_report(y_val, y_pred, labels=present, target_names=labels))
print("Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# --- Save ---
os.makedirs("models/shot_classifier", exist_ok=True)
with open("models/shot_classifier/model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("models/shot_classifier/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\nModel saved to models/shot_classifier/")