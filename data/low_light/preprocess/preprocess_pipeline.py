import cv2
from .normalize import normalize_image
from .denoise import denoise_image
from .resize import resize_image
from .augment import augment_image


def preprocess_low_light_image(
    img_path: str,
    size=(256, 256),
    augment: bool = False,
):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = resize_image(img, size=size)
    img = normalize_image(img)
    img = denoise_image(img)

    if augment:
        img = augment_image(img)

    return img
