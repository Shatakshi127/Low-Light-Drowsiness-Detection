import cv2
import numpy as np


def resize_image(
    img: np.ndarray,
    size: tuple = (256, 256),
    interpolation=cv2.INTER_LINEAR,
) -> np.ndarray:
    return cv2.resize(img, size, interpolation=interpolation)
