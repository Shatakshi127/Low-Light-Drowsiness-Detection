import torch.nn as nn


class RefinementDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 3, 3, padding=1),
            nn.Sigmoid(),  # pixel intensity scaling
        )

    def forward(self, x):
        return self.refine(x)
