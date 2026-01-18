import torch.nn as nn


class ClassifierHead(nn.Module):
    def __init__(self, in_features, num_classes=3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.fc(x)
