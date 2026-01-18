import torch
import torch.nn.functional as F
from collections import deque


class DrowsinessPipeline:
    """
    Converts frame-level predictions into stable drowsiness decisions.
    """

    def __init__(
        self,
        model,
        num_classes=3,
        temporal_window=15,
        drowsy_class_id=1,
        device="cuda"
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device

        self.temporal_window = temporal_window
        self.drowsy_class_id = drowsy_class_id
        self.buffer = deque(maxlen=temporal_window)

    def predict_frame(self, features):
        """
        features: output of feature extraction or raw image tensor
        """
        with torch.no_grad():
            logits = self.model(features.to(self.device))
            probs = F.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1)
            return pred.item(), probs.squeeze().cpu()

    def update_temporal_state(self, pred_class):
        self.buffer.append(pred_class)

        drowsy_ratio = self.buffer.count(self.drowsy_class_id) / len(self.buffer)

        return {
            "drowsy_ratio": drowsy_ratio,
            "is_drowsy": drowsy_ratio >= 0.6,
            "buffer_length": len(self.buffer)
        }
