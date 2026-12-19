"""Reproduce each member's image preprocessing for classification."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf


def read_rgb(image):
    """Accept an image path, PIL image, or RGB uint8 NumPy array."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            return np.array(source.convert("RGB"))

    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))

    array = np.asarray(image)

    if array.dtype != np.uint8:
        raise ValueError("NumPy images must be uint8 (pixel values 0 to 255).")

    if array.ndim == 2:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)

    if array.ndim == 3 and array.shape[2] == 3:
        return array.copy()

    if array.ndim == 3 and array.shape[2] == 4:
        return array[:, :, :3].copy()

    raise ValueError("Expected grayscale, RGB or RGBA image.")


def read_cv(image, grayscale=False):
    """Match the original OpenCV decoding when a file path is available."""
    if isinstance(image, (str, Path)):
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        # imdecode also supports Windows paths containing non-ASCII characters.
        result = cv2.imdecode(np.fromfile(image, dtype=np.uint8), flag)

        if result is None:
            raise ValueError(f"Could not read image: {image}")

        return result

    rgb = read_rgb(image)
    conversion = cv2.COLOR_RGB2GRAY if grayscale else cv2.COLOR_RGB2BGR
    return cv2.cvtColor(rgb, conversion)


def preprocess_assignment_1(image, member):
    """Return the member's original grayscale uint8 image."""

    if member == "ayah":
        gray = read_cv(image, grayscale=True)
        return cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)

    if member == "layan":
        bgr = read_cv(image)
        resized = cv2.resize(bgr, (128, 128))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        return cv2.equalizeHist(gray)

    if member == "retaj":
        gray = read_cv(image, grayscale=True)
        return cv2.resize(gray, (128, 128))

    if member == "shada":
        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                gray = source.convert("L")
        else:
            gray = Image.fromarray(read_rgb(image)).convert("L")

        # Keep aspect ratio and add black padding.
        gray = ImageOps.contain(gray, (224, 224))
        padded = Image.new("L", (224, 224), color=0)
        x = (224 - gray.width) // 2
        y = (224 - gray.height) // 2
        padded.paste(gray, (x, y))
        return np.array(padded, dtype=np.uint8)

    raise ValueError(f"Unknown member: {member}")


def prepare_cnn(gray):
    """A1 CNN input: (1, height, width, 1), normalized to [0, 1]."""
    return (gray.astype(np.float32) / 255.0)[None, :, :, None]


def preprocess_assignment_2(image, member):
    """Return a batch of one RGB image with architecture-specific scaling."""

    if member == "layan":
        # ResNet50 notebook used OpenCV resize and then RGB conversion.
        bgr = read_cv(image)
        bgr = cv2.resize(bgr, (224, 224))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        processed = tf.keras.applications.resnet50.preprocess_input(rgb)

    elif member in ("ayah", "retaj", "shada"):
        # These notebooks used TensorFlow's decoder and bilinear resize.
        if isinstance(image, (str, Path)) and Path(image).suffix.lower() in (
            ".jpg", ".jpeg", ".png", ".bmp", ".gif"
        ):
            rgb = tf.io.decode_image(
                tf.io.read_file(str(image)),
                channels=3,
                expand_animations=False,
            )
        else:
            # Also accept TIFF and already-decoded RGB inputs.
            rgb = read_rgb(image)

        resized = tf.image.resize(rgb, (224, 224)).numpy().astype(np.float32)

        if member == "ayah":
            processed = tf.keras.applications.densenet.preprocess_input(resized)
        elif member == "retaj":
            processed = tf.keras.applications.mobilenet_v2.preprocess_input(resized)
        else:
            # EfficientNetB0 contains its own rescaling layer.
            processed = resized

    else:
        raise ValueError(f"Unknown member: {member}")

    return np.asarray(processed, dtype=np.float32)[None, ...]