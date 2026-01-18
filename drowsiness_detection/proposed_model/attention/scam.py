import torch.nn as nn
from .spatial_attention import SpatialAttention
from .channel_attention import ChannelAttention


class SCAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.sam = SpatialAttention(channels)
        self.cam = ChannelAttention(channels)

    def forward(self, x):
        x = self.sam(x)
        x = self.cam(x)
        return x
