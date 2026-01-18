import torch
import torch.nn as nn


class FeatureExtractionPipeline:
    """
    Unified feature extraction for CNN, Transformer, and LSTM baselines.
    """

    def __init__(self, backbone, requires_sequence=False):
        """
        backbone: CNN / Transformer / CNN-LSTM feature extractor
        requires_sequence: True for LSTM-based models
        """
        self.backbone = backbone
        self.requires_sequence = requires_sequence
        self.backbone.eval()

    def extract(self, frames):
        """
        frames:
          - CNN / Transformer: [B, 3, H, W]
          - LSTM: [B, T, 3, H, W]
        """

        with torch.no_grad():
            if self.requires_sequence:
                b, t, c, h, w = frames.shape
                frames = frames.view(b * t, c, h, w)
                features = self.backbone(frames)
                return features.view(b, t, -1)

            return self.backbone(frames)
