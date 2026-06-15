"""
webcam_demo.py
---------------
Real-time emotion detection demo using your computer's webcam.

For each frame:
  1. Detect faces using a Haar Cascade
  2. Crop & preprocess each detected face
  3. Extract HOG features
  4. Predict the emotion using the trained SVM model
  5. Draw a bounding box and label on the video feed

Press 'q' to quit.

Usage:
    python webcam_demo.py
    python webcam_demo.py --camera 0
"""

import argparse

import cv2

from predict import load_artifacts, predict_emotion
from utils import get_face_detector


def main():
    parser = argparse.ArgumentParser(description="Real-time webcam emotion detection")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    args = parser.parse_args()

    print("Loading model...")
    model, scaler, encoder = load_artifacts()
    detector = get_face_detector()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera index {args.camera}")
        return

    print("Starting webcam feed. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        for (x, y, w, h) in faces:
            face_gray = gray[y:y + h, x:x + w]

            try:
                label, probs = predict_emotion(face_gray, model, scaler, encoder, use_face_detection=False)
            except Exception:
                continue

            confidence = probs[label] * 100
            text = f"{label} ({confidence:.0f}%)"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("Emotion Detection - press 'q' to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
