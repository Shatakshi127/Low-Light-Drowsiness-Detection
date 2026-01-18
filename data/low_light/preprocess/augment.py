import cv2
import numpy as np
import random


def random_flip(img: np.ndarray):
    if random.random() > 0.5:
        img = cv2.flip(img, 1)
    return img


def random_rotation(img: np.ndarray, max_angle: int = 5):
    angle = random.uniform(-max_angle, max_angle)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def augment_image(img: np.ndarray):
    img = random_flip(img)
    img = random_rotation(img)
    return img
