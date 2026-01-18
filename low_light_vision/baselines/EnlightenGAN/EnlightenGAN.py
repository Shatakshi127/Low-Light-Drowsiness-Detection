import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, nf=64):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(3, nf, 7, padding=3),
            nn.ReLU(),
            nn.Conv2d(nf, nf * 2, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(nf * 2, nf * 4, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(nf * 4, nf * 2, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(nf * 2, nf, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(nf, 3, 7, padding=3),
            nn.Tanh()
        )

    def forward(self, x):
        return (self.model(x) + 1) / 2
