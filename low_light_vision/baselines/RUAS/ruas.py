import torch
import torch.nn as nn
import torch.nn.functional as F


class RUASNet(nn.Module):
    def __init__(self, channels=32):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.encoder(x)
        return self.decoder(feat)


@torch.no_grad()
def enhance(model, img):
    model.eval()
    return model(img)
