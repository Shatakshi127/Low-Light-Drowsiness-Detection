import torch
import torch.nn as nn
from .inception_backbone import InceptionV3Backbone
from .spp import SpatialPyramidPooling
from .attention.scam import SCAM


class ProposedDrowsinessModel(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.backbone = InceptionV3Backbone()
        self.attention = SCAM(2048)
        self.spp = SpatialPyramidPooling()

        spp_dim = 2048 * (1 + 4 + 16)

        self.classifier = nn.Sequential(
            nn.Linear(spp_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.attention(x)
        x = self.spp(x)
        return self.classifier(x)
