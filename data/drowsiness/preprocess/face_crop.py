import cv2
import numpy as np


def crop_face(
    image: np.ndarray,
    bbox: tuple,
    margin: float = 0.2,
):
    """
    bbox: (x, y, w, h)
    """
    h_img, w_img = image.shape[:2]
    x, y, w, h = bbox

    mx = int(w * margin)
    my = int(h * margin)

    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(w_img, x + w + mx)
    y2 = min(h_img, y + h + my)

    face = image[y1:y2, x1:x2]
    face = cv2.resize(face, (224, 224))
    return face
