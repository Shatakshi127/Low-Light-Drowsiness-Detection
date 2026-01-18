import cv2
import numpy as np


def denoise_image(img: np.ndarray, method: str = "nlm") -> np.ndarray:
    """
    Noise suppression without edge destruction.
    """
    img_uint8 = (img * 255).astype(np.uint8)

    if method == "nlm":
        denoised = cv2.fastNlMeansDenoisingColored(
            img_uint8, None, 10, 10, 7, 21
        )
    elif method == "bilateral":
        denoised = cv2.bilateralFilter(img_uint8, 9, 75, 75)
    else:
        raise ValueError(f"Unknown denoising method: {method}")

    return denoised.astype(np.float32) / 255.0
