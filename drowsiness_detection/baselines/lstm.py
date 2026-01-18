import torch
import torch.nn as nn
from torchvision.models import resnet18


class LSTMBaseline(nn.Module):
    def __init__(self, hidden_dim=256, num_classes=3):
        super().__init__()

        backbone = resnet18(weights="IMAGENET1K_V1")
        self.cnn = nn.Sequential(*list(backbone.children())[:-1])
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.cnn(x).flatten(1)
        feats = feats.view(B, T, -1)

        _, (h, _) = self.lstm(feats)
        return self.fc(h[-1])
