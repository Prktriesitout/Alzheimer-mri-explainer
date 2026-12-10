from __future__ import annotations

from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM spatial attribution generator for 2D CNN and transfer backbones."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        if target_layer is not None:
            self.target_layer = target_layer
        elif hasattr(model, "get_gradcam_target_layer"):
            self.target_layer = model.get_gradcam_target_layer()
        else:
            raise ValueError("target_layer must be provided if model lacks get_gradcam_target_layer().")

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles = []

    def _register_hooks(self) -> None:
        self._clear_hooks()

        def _fwd_hook(module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            self._activations = output.detach().clone()

        def _bwd_hook(
            module: nn.Module,
            grad_input: Tuple[Optional[torch.Tensor], ...],
            grad_output: Tuple[Optional[torch.Tensor], ...],
        ) -> None:
            if grad_output and grad_output[0] is not None:
                self._gradients = grad_output[0].detach().clone()

        self._handles.append(self.target_layer.register_forward_hook(_fwd_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(_bwd_hook))

    def _clear_hooks(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, torch.Tensor]:
        """Compute a normalized `[0, 1]` `(H, W)` Grad-CAM heatmap for a single image tensor.

        Returns:
            heatmap: `(H, W)` float32 numpy array normalized to `[0, 1]`.
            used_class: integer class index whose score was backpropagated.
            logits: `(1, num_classes)` detached logit tensor.
        """
        if input_tensor.ndim == 3:
            x = input_tensor.unsqueeze(0)
        else:
            x = input_tensor[:1]

        x = x.clone().detach().requires_grad_(True)
        was_training = self.model.training
        self.model.eval()
        self._activations = None
        self._gradients = None
        self._register_hooks()

        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            pred_idx = int(torch.argmax(logits[0]).item())
            used_class = pred_idx if target_class is None else int(target_class)

            score = logits[0, used_class]
            score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")

            # Global average pooling over spatial gradients -> channel importance weights
            weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            weighted_sum = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
            cam = F.relu(weighted_sum)
            cam = F.interpolate(
                cam,
                size=(x.shape[2], x.shape[3]),
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam[0, 0].cpu().numpy().astype(np.float32)
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)

            return cam_np, used_class, logits.detach().cpu()
        finally:
            self._clear_hooks()
            if was_training:
                self.model.train()


def heatmap_to_rgb(heatmap: np.ndarray, cmap_name: str = "inferno") -> np.ndarray:
    """Convert a `[0, 1]` `(H, W)` heatmap into an `(H, W, 3)` uint8 RGB image."""
    hm = np.clip(heatmap.astype(np.float32), 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(hm)
    rgb = (rgba[:, :, :3] * 255.0).astype(np.uint8)
    return rgb


def overlay_gradcam(
    image_rgb_uint8: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    cmap_name: str = "inferno",
) -> np.ndarray:
    """Blend a `[0, 1]` Grad-CAM heatmap over an `(H, W, 3)` uint8 MRI image."""
    base = image_rgb_uint8.astype(np.float32)
    if base.ndim == 2:
        base = np.stack([base, base, base], axis=-1)
    heat_rgb = heatmap_to_rgb(heatmap, cmap_name=cmap_name).astype(np.float32)
    a = float(np.clip(alpha, 0.0, 1.0))
    blended = (1.0 - a) * base + a * heat_rgb
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)
