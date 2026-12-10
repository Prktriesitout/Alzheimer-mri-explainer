from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from explainer_app.components.stage_explorer import pil_to_base64_png
from src.data.dataset import CLASS_NAMES, describe_tensor
from src.eval.gradcam import GradCAM, heatmap_to_rgb, overlay_gradcam


def build_gradcam_payload(
    model: torch.nn.Module,
    tensor_chw: torch.Tensor,
    raw_rgb: Image.Image,
    target_class: Optional[int] = None,
    alpha: float = 0.45,
    cmap_name: str = "inferno",
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Any]:
    """Generate raw, heatmap, and blended Grad-CAM images encoded as base64 PNGs."""
    gradcam = GradCAM(model)
    heatmap, used_class, _ = gradcam.generate(tensor_chw, target_class=target_class)

    raw_np = np.asarray(raw_rgb, dtype=np.uint8)
    heat_rgb = heatmap_to_rgb(heatmap, cmap_name=cmap_name)
    overlay_rgb = overlay_gradcam(raw_np, heatmap, alpha=alpha, cmap_name=cmap_name)

    contract = describe_tensor(
        heatmap,
        name="Grad-CAM Spatial Heatmap",
        note=f"Normalized [0, 1] attribution map targeting {class_names[used_class]}",
    )

    return {
        "target_class_index": int(used_class),
        "target_class_name": list(class_names)[used_class],
        "alpha": float(alpha),
        "raw_b64": pil_to_base64_png(raw_rgb),
        "heatmap_b64": pil_to_base64_png(Image.fromarray(heat_rgb, mode="RGB")),
        "overlay_b64": pil_to_base64_png(Image.fromarray(overlay_rgb, mode="RGB")),
        "heatmap_stats": contract,
    }
