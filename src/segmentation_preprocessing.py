import cv2
import numpy as np
import torch
from PIL import Image


def prepare_segmentation_image(image):
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert('RGB'))
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('Expected an RGB uint8 image (H, W, 3).')
    return np.array(image, copy=True, order='C')


def prepare_tensor(image):
    image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) / 255.0
    image = (image - np.array([.485,.456,.406], dtype=np.float32)) / np.array([.229,.224,.225], dtype=np.float32)
    return torch.from_numpy(image.transpose(2,0,1).copy()).unsqueeze(0)


def restore_mask(mask, image):
    h,w = image.shape[:2]
    return cv2.resize(mask.astype(np.uint8), (w,h), interpolation=cv2.INTER_NEAREST)