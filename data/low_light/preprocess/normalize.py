import cv2
import numpy as np


def normalize_image(img: np.ndarray) -> np.ndarray:
    """
    Normalize image intensity to [0,1] and standardize illumination.
    """
    img = img.astype(np.float32) / 255.0
    mean = np.mean(img, axis=(0, 1), keepdims=True)
    std = np.std(img, axis=(0, 1), keepdims=True) + 1e-6
    img = (img - mean) / std
    img = np.clip(img, -2.5, 2.5)
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    return img
