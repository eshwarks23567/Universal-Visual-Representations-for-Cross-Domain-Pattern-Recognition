from __future__ import annotations

import timm
import torch
import torch.nn as nn
from torchvision.models import resnet50


class ResNet50Encoder(nn.Module):
    def __init__(self, pretrained: bool = False):
        super().__init__()
        base = resnet50(weights=None if not pretrained else "DEFAULT")
        self.feature_dim = base.fc.in_features
        base.fc = nn.Identity()
        self.model = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ViTEncoder(nn.Module):
    def __init__(self, model_name: str = "vit_small_patch16_224", pretrained: bool = False):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.feature_dim = self.model.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def build_encoder(name: str, pretrained: bool = False):
    name = name.lower()
    if name == "resnet50":
        return ResNet50Encoder(pretrained=pretrained)
    if name in {"vit-s", "vit_small", "vit_small_patch16_224", "vit-b", "vit_base_patch16_224"}:
        model_name = "vit_small_patch16_224" if "small" in name or name == "vit-s" else "vit_base_patch16_224"
        return ViTEncoder(model_name=model_name, pretrained=pretrained)
    raise ValueError(f"Unsupported encoder: {name}")
