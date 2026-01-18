import timm
import torch.nn as nn


class GhostNetBaseline(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.model = timm.create_model(
            "ghostnet_100",
            pretrained=True,
            num_classes=num_classes
        )

    def forward(self, x):
        return self.model(x)
