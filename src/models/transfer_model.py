from __future__ import annotations

import warnings
from collections import OrderedDict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torchvision import models

from src.models.baseline_cnn import BaselineAlzheimerCNN


def _disable_inplace_activations(module: nn.Module) -> None:
    """Disable inplace flags on ReLU/SiLU activations so Grad-CAM backward hooks never fail."""
    for child in module.modules():
        if hasattr(child, "inplace"):
            child.inplace = False


class TransferAlzheimerModel(nn.Module):
    """Transfer-learning backbone wrapper (`resnet18` or `efficientnet_b0`) with stage hooks."""

    def __init__(
        self,
        backbone: str = "resnet18",
        in_channels: int = 3,
        num_classes: int = 4,
        pretrained: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower().strip()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)

        if self.backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            try:
                net = models.resnet18(weights=weights)
            except Exception as exc:
                warnings.warn(
                    f"Could not load pretrained ResNet18 weights ({exc}); falling back to weights=None.",
                    RuntimeWarning,
                )
                net = models.resnet18(weights=None)
            _disable_inplace_activations(net)

            if self.in_channels != 3:
                old_conv = net.conv1
                new_conv = nn.Conv2d(
                    self.in_channels,
                    old_conv.out_channels,
                    kernel_size=old_conv.kernel_size,
                    stride=old_conv.stride,
                    padding=old_conv.padding,
                    bias=False,
                )
                if pretrained:
                    with torch.no_grad():
                        new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
                net.conv1 = new_conv

            self.stage1_stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
            self.stage2_early = net.layer1
            self.stage3_mid = nn.Sequential(net.layer2, net.layer3)
            self.stage4_deep = net.layer4
            self.pool = net.avgpool
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=float(dropout)),
                nn.Linear(net.fc.in_features, self.num_classes),
            )

        elif self.backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            try:
                net = models.efficientnet_b0(weights=weights)
            except Exception as exc:
                warnings.warn(
                    f"Could not load pretrained EfficientNet-B0 weights ({exc}); falling back to weights=None.",
                    RuntimeWarning,
                )
                net = models.efficientnet_b0(weights=None)
            _disable_inplace_activations(net)

            features = list(net.features.children())
            if self.in_channels != 3:
                first_conv = features[0][0]
                new_conv = nn.Conv2d(
                    self.in_channels,
                    first_conv.out_channels,
                    kernel_size=first_conv.kernel_size,
                    stride=first_conv.stride,
                    padding=first_conv.padding,
                    bias=False,
                )
                if pretrained:
                    with torch.no_grad():
                        new_conv.weight.copy_(first_conv.weight.mean(dim=1, keepdim=True))
                features[0][0] = new_conv

            self.stage1_stem = nn.Sequential(*features[:2])
            self.stage2_early = nn.Sequential(*features[2:4])
            self.stage3_mid = nn.Sequential(*features[4:6])
            self.stage4_deep = nn.Sequential(*features[6:])
            self.pool = net.avgpool
            in_feat = net.classifier[1].in_features
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=float(dropout)),
                nn.Linear(in_feat, self.num_classes),
            )
        else:
            raise ValueError(
                f"Unsupported transfer backbone '{backbone}'. Choose 'resnet18' or 'efficientnet_b0'."
            )

    def get_stage_specs(self) -> List[Tuple[str, nn.Module, str]]:
        """Return ordered `(stage_key, module, explanation)` tuples for TensorInspector."""
        return [
            ("stage1_stem", self.stage1_stem, f"{self.backbone_name} stem conv + normalization + downsampling"),
            ("stage2_early", self.stage2_early, f"{self.backbone_name} early residual/MBConv blocks"),
            ("stage3_mid", self.stage3_mid, f"{self.backbone_name} mid-level structural feature blocks"),
            ("stage4_deep", self.stage4_deep, f"{self.backbone_name} deep semantic block (Grad-CAM target)"),
            ("pool", self.pool, "Global average pooling to channel descriptor vector"),
            ("classifier", self.classifier, "Dropout + Linear head producing 4 dementia severity logits"),
        ]

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the deep convolutional block used for Grad-CAM."""
        return self.stage4_deep

    def forward_with_stages(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        stages: Dict[str, torch.Tensor] = OrderedDict()
        h = self.stage1_stem(x)
        stages["stage1_stem"] = h
        h = self.stage2_early(h)
        stages["stage2_early"] = h
        h = self.stage3_mid(h)
        stages["stage3_mid"] = h
        h = self.stage4_deep(h)
        stages["stage4_deep"] = h
        h = self.pool(h)
        stages["pool"] = h
        logits = self.classifier(h)
        stages["classifier"] = logits
        return logits, stages

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stage1_stem(x)
        h = self.stage2_early(h)
        h = self.stage3_mid(h)
        h = self.stage4_deep(h)
        h = self.pool(h)
        return self.classifier(h)


def build_model(
    arch: str = "baseline_cnn",
    in_channels: int = 3,
    num_classes: int = 4,
    dropout: float = 0.3,
    pretrained: bool = False,
) -> nn.Module:
    """Factory returning a baseline or transfer-learning 4-class MRI model."""
    name = arch.lower().strip()
    if name == "baseline_cnn":
        return BaselineAlzheimerCNN(
            in_channels=in_channels,
            num_classes=num_classes,
            dropout=dropout,
        )
    if name in ("resnet18", "efficientnet_b0"):
        return TransferAlzheimerModel(
            backbone=name,
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
        )
    raise ValueError(f"Unknown model architecture: {arch}")
