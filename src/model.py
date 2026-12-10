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


def build_model(arch, num_classes, dropout=0.4, pretrained=True):
    """arch = "cnn" (notre petit réseau, entraîné de zéro) ou "mobilenet_v3_small"
    (réseau pré-entraîné sur ImageNet : on gèle ses couches et on ne réentraîne que la fin)."""
    if arch == "cnn":
        return AutoScanCNN(num_classes, dropout)
    if arch == "mobilenet_v3_small":
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        # On gèle les premiers blocs (filtres bas niveau) et on affinera les 4 derniers blocs + le classifieur
        for p in m.features[:-4].parameters():
            p.requires_grad = False
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        return m
    raise ValueError(f"Architecture inconnue : {arch}")


def count_parameters(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
