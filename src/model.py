"""CNN AutoScan AI : petit réseau convolutif conçu pour rester frugal (CPU)."""
import torch
import torch.nn as nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class AutoScanCNN(nn.Module):
    """Entrée 3x128x128 -> 4 blocs conv (32-64-128-256) -> pooling global -> 4 classes."""

    def __init__(self, num_classes=4, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),     # 64x64
            conv_block(32, 64),    # 32x32
            conv_block(64, 128),   # 16x16
            conv_block(128, 256),  # 8x8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
