import torch


class LowLightPipeline:
    """
    Handles low-light enhancement.
    Can plug LLFormer or bypass if not required.
    """

    def __init__(self, enhancer=None, device="cuda"):
        """
        enhancer: pretrained LLFormer model or None
        """
        self.enhancer = enhancer
        self.device = device

        if self.enhancer is not None:
            self.enhancer.to(device)
            self.enhancer.eval()

    def enhance(self, frames):
        """
        frames: Tensor [B, 3, H, W]
        """
        if self.enhancer is None:
            return frames  # daylight / already enhanced

        with torch.no_grad():
            return self.enhancer(frames.to(self.device))
