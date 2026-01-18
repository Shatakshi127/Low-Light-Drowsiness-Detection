import torch
import torch.nn as nn


class DynamicCAFB(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.ones(1))

    def forward(self, x1, x2):
        w1 = torch.sigmoid(self.alpha)
        w2 = torch.sigmoid(self.beta)
        return w1 * x1 + w2 * x2
