from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


class BaselineAlzheimerCNN(nn.Module):
    """Lightweight 4-stage CNN with named blocks for step-through tensor inspection & Grad-CAM."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)

        self.stage1_stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage2_early = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage3_mid = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # Keep spatial resolution (H/8 x W/8) in stage4_deep for sharper Grad-CAM heatmaps
        self.stage4_deep = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(256, self.num_classes),
        )

    def get_stage_specs(self) -> List[Tuple[str, nn.Module, str]]:
        """Return ordered `(stage_key, module, explanation)` tuples for TensorInspector."""
        return [
            ("stage1_stem", self.stage1_stem, "Low-level edges, skull-stripped boundary, and contrast (H/2 x W/2)"),
            ("stage2_early", self.stage2_early, "Local cortical folds and ventricular boundary textures (H/4 x W/4)"),
            ("stage3_mid", self.stage3_mid, "Mid-level structural motifs across hemispheres (H/8 x W/8)"),
            ("stage4_deep", self.stage4_deep, "Deep semantic maps used for Grad-CAM spatial attribution (H/8 x W/8)"),
            ("pool", self.pool, "Global average pooling collapsing each channel to a 1x1 descriptor"),
            ("classifier", self.classifier, "Dropout + Linear head projecting 256 descriptors to 4 stage logits"),
        ]

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the convolutional block used for Grad-CAM attribution."""
        return self.stage4_deep

    def forward_with_stages(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run forward pass and explicitly return intermediate stage tensors."""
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
