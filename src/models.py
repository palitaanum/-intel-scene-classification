"""Model zoo: a small CNN baseline and pretrained torchvision backbones."""
import torch.nn as nn
from torchvision import models

from .config import NUM_CLASSES


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True), nn.MaxPool2d(2))


class SimpleCNN(nn.Module):
    """Baseline: 4 x (Conv-BN-ReLU-MaxPool) -> global average pooling -> linear."""

    def __init__(self, num_classes: int = NUM_CLASSES, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            _block(3, width), _block(width, width * 2),
            _block(width * 2, width * 4), _block(width * 4, width * 8))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(width * 8, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def _pretrained(name: str, num_classes: int, freeze_backbone: bool) -> nn.Module:
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        head_attr = "fc"
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        head_attr = "fc"
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        head_attr = "classifier"
    else:
        raise ValueError(f"unknown model: {name}")
    if freeze_backbone:
        for p in m.parameters():
            p.requires_grad = False
    if head_attr == "fc":
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def build_model(name: str, num_classes: int = NUM_CLASSES, freeze_backbone: bool = False) -> nn.Module:
    if name == "simple_cnn":
        return SimpleCNN(num_classes)
    return _pretrained(name, num_classes, freeze_backbone)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
