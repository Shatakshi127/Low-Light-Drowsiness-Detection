import torch.nn as nn
from .ssim_loss import ssim
from .edge_loss import edge_loss


class CombinedLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=0.5, gamma=0.3):
        super().__init__()
        self.mse = nn.MSELoss()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, pred, target):
        mse = self.mse(pred, target)
        ssim_loss = 1 - ssim(pred, target)
        edge = edge_loss(pred, target)
        return self.alpha * mse + self.beta * ssim_loss + self.gamma * edge
