import torch.nn as nn
from torchvision.models import vgg19
from .common import ClassifierHead


class VGG19Baseline(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        model = vgg19(weights="IMAGENET1K_V1")
        self.features = model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = ClassifierHead(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)
