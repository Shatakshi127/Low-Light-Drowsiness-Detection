import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialPyramidPooling(nn.Module):
    def __init__(self, levels=(1, 2, 4)):
        super().__init__()
        self.levels = levels

    def forward(self, x):
        b, c, _, _ = x.size()
        pyramids = []

        for level in self.levels:
            pooled = F.adaptive_avg_pool2d(x, (level, level))
            pyramids.append(pooled.view(b, -1))

        return torch.cat(pyramids, dim=1)
