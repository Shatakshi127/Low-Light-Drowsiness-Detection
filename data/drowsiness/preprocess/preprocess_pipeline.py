import cv2
from .face_crop import crop_face
from .frame_sampler import uniform_sample
from .label_harmonizer import harmonize_label


def preprocess_drowsiness_sample(
    image_path: str,
    bbox: tuple,
    raw_label: str,
):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    face = crop_face(image, bbox)
    label = harmonize_label(raw_label)

    return face, label
