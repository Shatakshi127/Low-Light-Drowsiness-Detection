from torchvision.models import shufflenet_v2_x1_0
import torch.nn as nn


class ShuffleNetV2Baseline(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        model = shufflenet_v2_x1_0(weights="IMAGENET1K_V1")
        model.fc = nn.Linear(1024, num_classes)
        self.model = model

    def forward(self, x):
        return self.model(x)
