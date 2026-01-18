import os
import cv2
import torch
import random
from torch.utils.data import Dataset
from torchvision import transforms


CLASS_MAP = {
    "alert": 0,
    "drowsy": 1,
    "very_drowsy": 2
}


class DrowsinessDataset(Dataset):
    def __init__(
        self,
        root_dir,
        sequence_length=16,
        image_size=224,
        use_sequence=False
    ):
        self.root_dir = root_dir
        self.sequence_length = sequence_length
        self.use_sequence = use_sequence

        self.samples = self._load_samples()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def _load_samples(self):
        samples = []
        for cls in os.listdir(self.root_dir):
            cls_path = os.path.join(self.root_dir, cls)
            if not os.path.isdir(cls_path):
                continue

            for vid in os.listdir(cls_path):
                vid_path = os.path.join(cls_path, vid)
                frames = sorted(os.listdir(vid_path))
                samples.append((vid_path, frames, CLASS_MAP[cls]))

        return samples

    def __len__(self):
        return len(self.samples)

    def _load_frame(self, path):
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(img)

    def __getitem__(self, idx):
        vid_path, frames, label = self.samples[idx]

        if self.use_sequence:
            if len(frames) >= self.sequence_length:
                start = random.randint(0, len(frames) - self.sequence_length)
                frames = frames[start:start + self.sequence_length]
            else:
                frames = frames + [frames[-1]] * (self.sequence_length - len(frames))

            seq = [
                self._load_frame(os.path.join(vid_path, f))
                for f in frames
            ]
            seq = torch.stack(seq)  # (T, C, H, W)
            return seq, label

        else:
            frame = random.choice(frames)
            img = self._load_frame(os.path.join(vid_path, frame))
            return img, label
