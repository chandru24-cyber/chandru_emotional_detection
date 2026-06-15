"""
predict.py
----------
Loads the trained model and predicts the emotion for a single image.

Usage:
    python predict.py --image test_images/sample.png
    python predict.py --image test_images/sample.png --use-face-detection
"""

import os
import argparse

import cv2
import joblib
import numpy as np

from preprocess import load_image_grayscale, preprocess_image
from feature_extraction import build_feature_matrix
from utils import get_face_detector, IMG_SIZE

MODELS_DIR = "models"


def load_artifacts():
    model_path = os.path.join(MODELS_DIR, "emotion_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    encoder_path = os.path.join(MODELS_DIR, "label_encoder.pkl")

    for p in (model_path, scaler_path, encoder_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing '{p}'. Did you run train_model.py first?"
            )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)
    return model, scaler, encoder


def predict_emotion(image_gray, model, scaler, encoder, use_face_detection=False, detector=None):
    """
    Predicts the emotion label (and probabilities) for a single
    grayscale image.

    Returns
    -------
    label : str
        Predicted emotion name.
    probabilities : dict
        Mapping from emotion name -> predicted probability.
    """
    processed = preprocess_image(image_gray, use_face_detection, detector)
    features = build_feature_matrix([processed])
    features_scaled = scaler.transform(features)

    pred_idx = model.predict(features_scaled)[0]
    label = encoder.inverse_transform([pred_idx])[0]

    probs = model.predict_proba(features_scaled)[0]
    probabilities = {
        cls: float(p) for cls, p in zip(encoder.classes_, probs)
    }

    return label, probabilities


def main():
    parser = argparse.ArgumentParser(description="Predict emotion from a single image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--use-face-detection", action="store_true",
                         help="Detect & crop the face before prediction")
    parser.add_argument("--output", type=str, default=None,
                         help="Path to save the annotated output image")
    args = parser.parse_args()

    model, scaler, encoder = load_artifacts()
    detector = get_face_detector() if args.use_face_detection else None

    img_gray = load_image_grayscale(args.image)
    label, probs = predict_emotion(img_gray, model, scaler, encoder, args.use_face_detection, detector)

    print(f"\nImage: {args.image}")
    print(f"Predicted emotion: {label.upper()}\n")
    print("Class probabilities:")
    for cls, p in sorted(probs.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {cls:10s}: {p * 100:5.2f}%")

    # Build an annotated output image
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    text = f"{label} ({probs[label] * 100:.1f}%)"
    cv2.putText(img_color, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2, cv2.LINE_AA)

    if args.use_face_detection:
        faces = detector.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        for (x, y, w, h) in faces:
            cv2.rectangle(img_color, (x, y), (x + w, y + h), (0, 255, 0), 2)

    output_path = args.output or "output/prediction_result.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, img_color)
    print(f"\nAnnotated image saved to: {output_path}")


if __name__ == "__main__":
    main()
