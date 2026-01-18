import cv2
import numpy as np
from pathlib import Path


class CLAHEEnhancer:
    def __init__(self, clip_limit=2.0, grid_size=(8, 8)):
        self.clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=grid_size
        )

    def enhance(self, img: np.ndarray) -> np.ndarray:
        """
        img: RGB image [H,W,3]
        """
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        lab = cv2.merge((l, a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def run_folder(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    enhancer = CLAHEEnhancer()

    for img_path in input_dir.glob("*.jpg"):
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        enhanced = enhancer.enhance(img)
        cv2.imwrite(
            str(output_dir / img_path.name),
            cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)
        )
