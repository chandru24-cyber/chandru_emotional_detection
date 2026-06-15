"""
train_model.py
---------------
End-to-end training script:
  1. Loads & preprocesses the dataset (dataset/<emotion>/*.png)
  2. Extracts HOG feature vectors
  3. Splits into train/test sets
  4. Scales features (StandardScaler)
  5. Trains an SVM classifier (scikit-learn)
  6. Evaluates accuracy, prints a classification report & confusion matrix
  7. Saves the trained model, scaler and label encoder to models/

Usage:
    python train_model.py
    python train_model.py --use-face-detection
    python train_model.py --kernel linear --C 1.0
"""

import os
import argparse

import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")  # safe for headless environments
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from preprocess import load_dataset
from feature_extraction import build_feature_matrix
from utils import EMOTIONS


MODELS_DIR = "models"


def main():
    parser = argparse.ArgumentParser(description="Train the emotion detection model")
    parser.add_argument("--dataset-dir", type=str, default="dataset")
    parser.add_argument("--use-face-detection", action="store_true",
                         help="Run Haar-cascade face detection/cropping during preprocessing")
    parser.add_argument("--kernel", type=str, default="rbf", choices=["linear", "rbf", "poly"])
    parser.add_argument("--C", type=float, default=5.0, help="SVM regularisation parameter")
    parser.add_argument("--gamma", type=str, default="scale", help="SVM kernel coefficient")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load & preprocess data
    # ------------------------------------------------------------------
    print("=" * 60)
    print("STEP 1/5: Loading and preprocessing dataset")
    print("=" * 60)
    images, labels = load_dataset(args.dataset_dir, use_face_detection=args.use_face_detection)

    if len(images) == 0:
        print("\n[ERROR] No images found. Did you run generate_dataset.py first?")
        print("        python generate_dataset.py")
        return

    print(f"\nTotal samples loaded: {len(images)}")

    # ------------------------------------------------------------------
    # 2. Feature extraction (HOG)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2/5: Extracting HOG features")
    print("=" * 60)
    X = build_feature_matrix(images)
    print(f"Feature matrix shape: {X.shape}")

    # Encode string labels -> integers
    encoder = LabelEncoder()
    encoder.fit(EMOTIONS)  # ensure consistent ordering across runs
    y = encoder.transform(labels)

    # ------------------------------------------------------------------
    # 3. Train / test split + scaling
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3/5: Splitting data and scaling features")
    print("=" * 60)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ------------------------------------------------------------------
    # 4. Train classifier
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4/5: Training SVM classifier")
    print("=" * 60)
    clf = SVC(kernel=args.kernel, C=10, gamma='scale', probability=True, class_weight='balanced')
    clf.fit(X_train_scaled, y_train)
    print(f"Model trained: SVC(kernel={args.kernel!r}, C={args.C}, gamma={args.gamma!r})")

    # ------------------------------------------------------------------
    # 5. Evaluate
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 5/5: Evaluating model")
    print("=" * 60)

    y_pred = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc * 100:.2f}%\n")

    print("Classification Report:")
    print(classification_report(
        y_test, y_pred, target_names=encoder.classes_, zero_division=0
    ))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=encoder.classes_)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix - Emotion Detection")
    plt.tight_layout()
    cm_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"Confusion matrix saved to: {cm_path}")

    # ------------------------------------------------------------------
    # Save model artifacts
    # ------------------------------------------------------------------
    joblib.dump(clf, os.path.join(MODELS_DIR, "emotion_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(encoder, os.path.join(MODELS_DIR, "label_encoder.pkl"))

    print("\nSaved model artifacts to 'models/':")
    print("  - emotion_model.pkl   (trained SVM classifier)")
    print("  - scaler.pkl          (StandardScaler)")
    print("  - label_encoder.pkl   (LabelEncoder for emotion classes)")
    print("\nDone! Run predict.py or webcam_demo.py to test the model.")


if __name__ == "__main__":
    main()
