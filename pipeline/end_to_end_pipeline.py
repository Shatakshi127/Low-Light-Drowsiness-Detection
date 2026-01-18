import torch
from pipeline.low_light_pipeline import LowLightPipeline
from pipeline.feature_extraction_pipeline import FeatureExtractionPipeline
from pipeline.drowsiness_pipeline import DrowsinessPipeline


class EndToEndDrowsinessSystem:
    """
    Full system:
    Input → Low-light → Feature Extraction → Model → Temporal Decision
    """

    def __init__(
        self,
        model,
        backbone=None,
        enhancer=None,
        requires_sequence=False,
        device="cuda"
    ):
        self.low_light = LowLightPipeline(enhancer, device)

        self.feature_extractor = (
            FeatureExtractionPipeline(backbone, requires_sequence)
            if backbone is not None else None
        )

        self.drowsiness = DrowsinessPipeline(
            model=model,
            device=device
        )

    def process(self, frames):
        """
        frames:
          - CNN: [B, 3, H, W]
          - LSTM: [B, T, 3, H, W]
        """

        frames = self.low_light.enhance(frames)

        if self.feature_extractor is not None:
            features = self.feature_extractor.extract(frames)
        else:
            features = frames

        pred, probs = self.drowsiness.predict_frame(features)
        temporal_state = self.drowsiness.update_temporal_state(pred)

        return {
            "prediction": pred,
            "probabilities": probs,
            "temporal_state": temporal_state
        }
