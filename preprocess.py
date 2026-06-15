"""
preprocess.py
-------------
Data preprocessing utilities:
- Loading images from the dataset folder structure (dataset/<emotion>/*.png)
- Converting to grayscale
- Resizing to a fixed size
- Optional face detection / cropping
- Basic normalisation

This module is used by train_model.py to build the training dataset,
and can also be imported by predict.py / webcam_demo.py.
"""

import os
import glob

import cv2
import numpy as np

from utils import EMOTIONS, IMG_SIZE, get_face_detector, detect_and_crop_face


def load_image_grayscale(path):
    """Loads an image from disk as grayscale, raising if it fails."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def preprocess_image(img_gray, use_face_detection=False, detector=None):
    """
    Applies the standard preprocessing pipeline to a grayscale image:
      1. (optional) detect & crop the face region
      2. resize to IMG_SIZE x IMG_SIZE
      3. histogram equalisation (improves contrast, reduces lighting effects)

    Returns a uint8 grayscale image of shape (IMG_SIZE, IMG_SIZE).
    """
    if use_face_detection:
        face, _ = detect_and_crop_face(img_gray, detector)
        img_gray = face
    else:
        img_gray = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))

    img_gray = cv2.equalizeHist(img_gray)
    return img_gray


def load_dataset(dataset_dir="dataset", use_face_detection=False, verbose=True):
    """
    Loads every image under dataset/<emotion>/*.png (or .jpg) and
    preprocesses it.

    Returns
    -------
    images : list[np.ndarray]
        Preprocessed grayscale images (IMG_SIZE x IMG_SIZE).
    labels : list[str]
        Emotion label for each image.
    """
    images = []
    labels = []

    detector = get_face_detector() if use_face_detection else None

    for emotion in EMOTIONS:
        folder = os.path.join(dataset_dir, emotion)
        if not os.path.isdir(folder):
            if verbose:
                print(f"[WARN] Folder not found, skipping: {folder}")
            continue

        paths = sorted(
            glob.glob(os.path.join(folder, "*.png"))
            + glob.glob(os.path.join(folder, "*.jpg"))
            + glob.glob(os.path.join(folder, "*.jpeg"))
        )

        if verbose:
            print(f"[INFO] {emotion}: {len(paths)} images")

        for path in paths:
            try:
                img = load_image_grayscale(path)
                img = preprocess_image(img, use_face_detection, detector)
                images.append(img)
                labels.append(emotion)
            except Exception as exc:
                if verbose:
                    print(f"[WARN] Skipping {path}: {exc}")

    return images, labels


if __name__ == "__main__":
    imgs, lbls = load_dataset()
    print(f"\nLoaded {len(imgs)} images total across {len(set(lbls))} classes.")
