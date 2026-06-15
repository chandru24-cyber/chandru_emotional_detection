"""
generate_dataset.py
--------------------
Generates a small SYNTHETIC dataset of cartoon-style faces, one folder
per emotion, so that the rest of the pipeline (training, prediction,
webcam demo) can be run immediately without downloading an external
dataset.

Each image is a 64x64 grayscale "face" with eyes, eyebrows and a mouth
drawn differently for each emotion class, plus randomised jitter
(position, size, rotation, noise) so the classifier has to learn the
underlying shape patterns rather than memorising exact pixels.

NOTE:
For a real-world project, replace this synthetic dataset with a real
one such as FER-2013 (Kaggle) or CK+. Simply place grayscale face
images into dataset/<emotion_name>/*.png using the same folder
structure created by this script, then re-run train_model.py.

Usage:
    python generate_dataset.py --samples-per-class 150
"""

import os
import argparse
import random

import cv2
import numpy as np

from utils import EMOTIONS, IMG_SIZE


def _jitter(value, amount):
    """Add random integer jitter to a coordinate value."""
    return value + random.randint(-amount, amount)


def draw_base_face(canvas, cx, cy, r):
    """Draws the face outline and ears."""
    cv2.circle(canvas, (cx, cy), r, 0, 2)


def draw_eyes(canvas, cx, cy, r, emotion):
    """Draws a pair of eyes, varying shape slightly by emotion."""
    eye_y = cy - r // 3
    eye_dx = r // 2
    eye_r = max(2, r // 8)

    for sign in (-1, 1):
        ex = cx + sign * eye_dx
        ey = eye_y

        if emotion == "surprise":
            cv2.circle(canvas, (ex, ey), eye_r + 2, 0, 2)
        elif emotion == "angry":
            cv2.circle(canvas, (ex, ey), eye_r, 0, -1)
        else:
            cv2.circle(canvas, (ex, ey), eye_r, 0, 2)


def draw_eyebrows(canvas, cx, cy, r, emotion):
    """Draws eyebrows whose angle changes with emotion."""
    eye_y = cy - r // 3
    eye_dx = r // 2
    brow_len = r // 3
    brow_y = eye_y - r // 4

    for sign in (-1, 1):
        ex = cx + sign * eye_dx

        if emotion == "angry":
            # Inner ends slanted DOWN towards the nose -> frowning brows
            p1 = (ex - sign * brow_len // 2, brow_y - 4)
            p2 = (ex + sign * brow_len // 2, brow_y + 6)
        elif emotion == "sad":
            # Outer ends slanted DOWN -> sad/worried brows
            p1 = (ex - sign * brow_len // 2, brow_y + 6)
            p2 = (ex + sign * brow_len // 2, brow_y - 4)
        elif emotion == "surprise":
            # Raised arched brows
            p1 = (ex - brow_len // 2, brow_y - 8)
            p2 = (ex + brow_len // 2, brow_y - 8)
        else:  # happy / neutral -> roughly horizontal
            p1 = (ex - brow_len // 2, brow_y)
            p2 = (ex + brow_len // 2, brow_y)

        cv2.line(canvas, p1, p2, 0, 2)


def draw_mouth(canvas, cx, cy, r, emotion):
    """Draws a mouth shape that differs strongly per emotion."""
    mouth_y = cy + r // 3
    mouth_w = r // 2

    if emotion == "happy":
        # Upward curving smile (arc)
        cv2.ellipse(
            canvas, (cx, mouth_y - 5), (mouth_w, mouth_w // 2),
            0, 0, 180, 0, 2
        )
    elif emotion == "sad":
        # Downward curving frown (arc, flipped)
        cv2.ellipse(
            canvas, (cx, mouth_y + 10), (mouth_w, mouth_w // 2),
            0, 180, 360, 0, 2
        )
    elif emotion == "angry":
        # Straight, slightly tilted line (gritted teeth)
        cv2.line(canvas, (cx - mouth_w, mouth_y), (cx + mouth_w, mouth_y - 4), 0, 2)
    elif emotion == "surprise":
        # Open, round "O" mouth
        cv2.circle(canvas, (cx, mouth_y), mouth_w // 2, 0, 2)
    else:  # neutral
        cv2.line(canvas, (cx - mouth_w, mouth_y), (cx + mouth_w, mouth_y), 0, 2)


def generate_face(emotion, size=IMG_SIZE):
    """Generates one synthetic face image for the given emotion."""
    canvas = np.full((size, size), 255, dtype=np.uint8)

    cx = _jitter(size // 2, 3)
    cy = _jitter(size // 2, 3)
    r = _jitter(size // 2 - 6, 2)

    draw_base_face(canvas, cx, cy, r)
    draw_eyes(canvas, cx, cy, r, emotion)
    draw_eyebrows(canvas, cx, cy, r, emotion)
    draw_mouth(canvas, cx, cy, r, emotion)

    # Random rotation for additional variation
    angle = random.uniform(-8, 8)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
    canvas = cv2.warpAffine(canvas, M, (size, size), borderValue=255)

    # Add slight Gaussian noise
    noise = np.random.normal(0, 6, canvas.shape).astype(np.int16)
    noisy = canvas.astype(np.int16) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)

    return noisy


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic emotion dataset")
    parser.add_argument(
        "--samples-per-class", type=int, default=150,
        help="Number of images to generate per emotion class (default: 150)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="dataset",
        help="Output directory (default: dataset)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    for emotion in EMOTIONS:
        out_dir = os.path.join(args.output_dir, emotion)
        os.makedirs(out_dir, exist_ok=True)

        for i in range(args.samples_per_class):
            img = generate_face(emotion)
            filename = os.path.join(out_dir, f"{emotion}_{i:04d}.png")
            cv2.imwrite(filename, img)

        print(f"[OK] Generated {args.samples_per_class} images for '{emotion}' -> {out_dir}")

    print("\nDataset generation complete.")
    print(f"Total images: {args.samples_per_class * len(EMOTIONS)}")
    print("You can now run: python train_model.py")


if __name__ == "__main__":
    main()
