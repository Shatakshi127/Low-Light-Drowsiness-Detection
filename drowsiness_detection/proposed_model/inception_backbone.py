import torch
import torch.nn as nn
from torchvision.models import inception_v3


class InceptionV3Backbone(nn.Module):
    def __init__(self, freeze_until="Mixed_6e"):
        super().__init__()

        model = inception_v3(
            weights="IMAGENET1K_V1",
            aux_logits=False
        )

        self.features = nn.Sequential(*list(model.children())[:-1])

        freeze = True
        for name, param in model.named_parameters():
            if freeze_until in name:
                freeze = False
            param.requires_grad = not freeze

    def forward(self, x):
        return self.features(x)  # (B, 2048, 5, 5)
