import torch
import numpy as np


class OcclusionSensitivity:
    def __init__(self, model, patch_size=16):
        self.model = model.eval()
        self.patch_size = patch_size

    def generate(self, image, class_idx=None):
        _, _, H, W = image.shape
        heatmap = torch.zeros((H, W))

        baseline_output = self.model(image)
        if class_idx is None:
            class_idx = baseline_output.argmax(dim=1)

        baseline_score = baseline_output[:, class_idx].item()

        for y in range(0, H, self.patch_size):
            for x in range(0, W, self.patch_size):
                occluded = image.clone()
                occluded[:, :, y:y+self.patch_size, x:x+self.patch_size] = 0

                score = self.model(occluded)[:, class_idx].item()
                heatmap[y:y+self.patch_size, x:x+self.patch_size] = baseline_score - score

        heatmap = heatmap.clamp(min=0)
        heatmap /= heatmap.max() + 1e-8
        return heatmap
