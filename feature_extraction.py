"""
feature_extraction.py
----------------------
Converts preprocessed grayscale face images into numeric feature
vectors suitable for a scikit-learn classifier.

We use HOG (Histogram of Oriented Gradients) descriptors, which encode
the distribution of edge orientations across the image. This works
well for facial-expression recognition because expressions change the
shape/orientation of edges around the eyes, eyebrows and mouth.
"""

import numpy as np

from utils import get_hog_descriptor, extract_hog_features, IMG_SIZE


def build_feature_matrix(images):
    """
    Extracts HOG features for a list of preprocessed grayscale images.

    Parameters
    ----------
    images : list[np.ndarray]
        List of (IMG_SIZE x IMG_SIZE) grayscale images.

    Returns
    -------
    np.ndarray
        2D array of shape (n_samples, n_features).
    """
    hog = get_hog_descriptor()
    features = [extract_hog_features(img, hog) for img in images]
    return np.array(features, dtype=np.float32)


if __name__ == "__main__":
    # Quick sanity check using a blank image
    dummy = np.full((IMG_SIZE, IMG_SIZE), 255, dtype=np.uint8)
    feats = build_feature_matrix([dummy])
    print(f"Feature vector shape: {feats.shape}")
