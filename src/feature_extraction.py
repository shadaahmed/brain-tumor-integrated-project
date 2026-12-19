"""Handcrafted features used in the four Assignment 1 notebooks."""

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


def ayah_lbp(image):
    lbp = local_binary_pattern(image, 8, 1, method="uniform")
    histogram, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
    histogram = histogram.astype(np.float32)
    return histogram / (histogram.sum() + 1e-7)


def ayah_orb(image):
    orb = cv2.ORB_create()
    _, descriptors = orb.detectAndCompute(image, None)

    if descriptors is None or len(descriptors) == 0:
        return np.zeros(32, dtype=np.float32)

    return descriptors.mean(axis=0).astype(np.float32)


def layan_hog(image):
    # Training used uint8 pixels directly, not image / 255.
    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return features.astype(np.float32)


def layan_sift(image, kmeans):
    # Use the ORIGINAL fitted vocabulary, not a newly fitted KMeans.
    if kmeans.n_clusters != 100:
        raise ValueError("Layan's SIFT vocabulary must have 100 clusters.")

    sift = cv2.SIFT_create()
    _, descriptors = sift.detectAndCompute(image, None)

    if descriptors is None or len(descriptors) == 0:
        return np.zeros(100, dtype=np.float64)

    labels = kmeans.predict(descriptors)
    return np.bincount(labels, minlength=100).astype(np.float64)


def retaj_lbp(image):
    lbp = local_binary_pattern(image, 8, 1, method="uniform")
    return lbp.flatten().astype(np.float32)


def retaj_orb(image):
    # Same mean-descriptor method as Ayah, but on 128 x 128 images.
    return ayah_orb(image)


def shada_hog(image):
    image = image.astype(np.float32) / 255.0

    return hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def shada_gabor(image):
    image = image.astype(np.float32) / 255.0
    features = []

    for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
        for wavelength in [8, 16]:
            kernel = cv2.getGaborKernel(
                ksize=(21, 21),
                sigma=4.0,
                theta=theta,
                lambd=wavelength,
                gamma=0.5,
                psi=0,
            )

            filtered = np.abs(cv2.filter2D(image, cv2.CV_32F, kernel))

            for row in np.array_split(filtered, 4, axis=0):
                for region in np.array_split(row, 4, axis=1):
                    features.extend([region.mean(), region.std()])

    return np.array(features, dtype=np.float32)


FEATURE_FUNCTIONS = {
    ("ayah", "lbp"): ayah_lbp,
    ("ayah", "orb"): ayah_orb,
    ("layan", "hog"): layan_hog,
    ("layan", "sift"): layan_sift,
    ("retaj", "lbp"): retaj_lbp,
    ("retaj", "orb"): retaj_orb,
    ("shada", "hog"): shada_hog,
    ("shada", "gabor"): shada_gabor,
}

FEATURE_LENGTHS = {
    ("ayah", "lbp"): 10,
    ("ayah", "orb"): 32,
    ("layan", "hog"): 8100,
    ("layan", "sift"): 100,
    ("retaj", "lbp"): 16384,
    ("retaj", "orb"): 32,
    ("shada", "hog"): 26244,
    ("shada", "gabor"): 256,
}


def extract_features(image, member, feature, kmeans=None):
    """Return a single feature vector (without scaler or batch dimension)."""
    key = (member, feature)
    function = FEATURE_FUNCTIONS[key]

    if key == ("layan", "sift"):
        if kmeans is None:
            raise ValueError("The fitted SIFT KMeans object is required.")
        vector = function(image, kmeans)
    else:
        vector = function(image)

    if vector.shape != (FEATURE_LENGTHS[key],):
        raise ValueError(f"Unexpected {member} {feature} shape: {vector.shape}")

    if not np.isfinite(vector).all():
        raise ValueError(f"Non-finite {member} {feature} features.")

    return vector