import torch
import numpy as np
from lime import lime_image
from skimage.segmentation import slic


class LimeImageExplainer:
    def __init__(self, model):
        self.model = model.eval()
        self.explainer = lime_image.LimeImageExplainer()

    def generate(self, image, class_idx=None):
        def batch_predict(images):
            images = torch.tensor(images).permute(0, 3, 1, 2).float()
            outputs = self.model(images)
            return outputs.detach().cpu().numpy()

        explanation = self.explainer.explain_instance(
            image.squeeze().permute(1, 2, 0).cpu().numpy(),
            batch_predict,
            segmentation_fn=lambda x: slic(x, n_segments=100),
            top_labels=3
        )

        if class_idx is None:
            class_idx = explanation.top_labels[0]

        mask = explanation.get_image_and_mask(
            class_idx,
            positive_only=True,
            hide_rest=False
        )[1]

        return torch.tensor(mask).float()
