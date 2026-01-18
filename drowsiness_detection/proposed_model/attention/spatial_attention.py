import torch
import torch.nn as nn


class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels, channels // 2,
            kernel_size=3, dilation=2, padding=2
        )
        self.conv2 = nn.Conv2d(
            channels // 2, channels // 4,
            kernel_size=3, dilation=3, padding=3
        )
        self.conv3 = nn.Conv2d(
            channels // 4, 1,
            kernel_size=1
        )

    def forward(self, x):
        attn = torch.relu(self.conv1(x))
        attn = torch.relu(self.conv2(attn))
        attn = torch.sigmoid(self.conv3(attn))
        return x * attn
