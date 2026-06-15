"""
utils.py
--------
Shared constants and helper functions used across the project:
- Emotion class labels
- Image size used for preprocessing
- HOG (Histogram of Oriented Gradients) descriptor configuration
- Face detector loader (Haar Cascade)
"""

import cv2
import numpy as np

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

# Emotion classes used by this project.
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
# All images are resized to this size (square) before feature extraction.
IMG_SIZE = 64


def get_hog_descriptor():
    """
    Returns a configured cv2.HOGDescriptor used for feature extraction.

    HOG (Histogram of Oriented Gradients) captures the distribution of
    edge directions in an image - useful for describing facial features
    such as the shape of eyes, eyebrows and mouth which differ across
    emotions.
    """
    win_size = (IMG_SIZE, IMG_SIZE)
    block_size = (16, 16)
    block_stride = (8, 8)
    cell_size = (8, 8)
    nbins = 9

    hog = cv2.HOGDescriptor(
        win_size, block_size, block_stride, cell_size, nbins
    )
    return hog


def extract_hog_features(gray_image, hog=None):
    """
    Extracts a HOG feature vector from a grayscale image.

    Parameters
    ----------
    gray_image : np.ndarray
        A single-channel (grayscale) image. Will be resized to IMG_SIZE.
    hog : cv2.HOGDescriptor, optional
        A pre-built HOG descriptor. If None, a new one is created.

    Returns
    -------
    np.ndarray
        1D feature vector.
    """
    if hog is None:
        hog = get_hog_descriptor()

    if gray_image.shape[:2] != (IMG_SIZE, IMG_SIZE):
        gray_image = cv2.resize(gray_image, (IMG_SIZE, IMG_SIZE))

    features = hog.compute(gray_image)
    return features.flatten()


def get_face_detector():
    """
    Loads OpenCV's built-in Haar Cascade face detector.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise IOError(f"Could not load Haar Cascade from: {cascade_path}")
    return detector


def detect_and_crop_face(gray_image, detector=None):
    """
    Detects the largest face in a grayscale image and returns the
    cropped (and resized) face region. If no face is found, the whole
    image is resized and returned instead.

    Returns
    -------
    face_img : np.ndarray
        Grayscale face image resized to (IMG_SIZE, IMG_SIZE)
    bbox : tuple or None
        (x, y, w, h) of the detected face, or None if not found.
    """
    if detector is None:
        detector = get_face_detector()

    faces = detector.detectMultiScale(
        gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    if len(faces) == 0:
        face_img = cv2.resize(gray_image, (IMG_SIZE, IMG_SIZE))
        return face_img, None

    # Pick the largest detected face (by area)
    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    face_crop = gray_image[y:y + h, x:x + w]
    face_img = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))
    return face_img, (x, y, w, h)
