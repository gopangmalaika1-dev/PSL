
import json
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

project_folder = Path(__file__).parent

dataset_folder = (
    project_folder
    / "sign-language-database"
    / "PSL_dataset"
    / "datasets"
    / "words_dataset"
)

json_files = list(dataset_folder.rglob("*_keypoints.json"))

X = []
y = []

print("Processing PSL dataset...")

def extract_hand(points):
    if len(points) != 63:
        return [0.0] * 42

    points = np.array(points, dtype=float).reshape(21, 3)

    xy = points[:, :2]
    confidence = points[:, 2]

    if np.max(confidence) < 0.15:
        return [0.0] * 42

    xy = xy - xy[0].copy()

    scale = np.max(np.abs(xy))

    if scale > 0:
        xy = xy / scale

    return xy.flatten().tolist()


for file in json_files:
    try:
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        people = data.get("people", [])

        if not people:
            continue

        person = people[0]

        left_hand = extract_hand(
            person.get("hand_left_keypoints_2d", [])
        )

        right_hand = extract_hand(
            person.get("hand_right_keypoints_2d", [])
        )

        features = left_hand + right_hand

        X.append(features)

        y.append(file.parent.parent.name)

    except Exception as e:
        print("Skipped:", file.name, e)


print("Total files processed:", len(X))

if not X:
    print("No valid dataset files found!")
    raise SystemExit

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

counts = np.bincount(y_encoded)
valid = counts[y_encoded] >= 2

X = np.array(X)[valid]
y_encoded = y_encoded[valid]

print("Total classes:", len(np.unique(y_encoded)))
print("Feature count:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# SVM model with feature scaling
model = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        class_weight="balanced"
    )
)

print("Training SVM model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nSVM MODEL EVALUATION")
print("--------------------")

print("Accuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=np.unique(y_test),
        target_names=encoder.inverse_transform(np.unique(y_test)),
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

joblib.dump(model, project_folder / "psl_model.pkl")
joblib.dump(encoder, project_folder / "labels.pkl")

print("\nNEW SVM MODEL SAVED SUCCESSFULLY!")
