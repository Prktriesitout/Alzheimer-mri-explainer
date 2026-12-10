from __future__ import annotations

import base64
import io
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.data.dataset import CLASS_NAMES, describe_tensor, preprocess_pil_image
from src.models.tensor_inspector import inspect_image_tensor


def pil_to_base64_png(img: Image.Image) -> str:
    """Encode a PIL image to a base64 data URI PNG string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _array_to_colormap_png(arr_2d: np.ndarray, cmap_name: str = "viridis", scale_to: int = 96) -> str:
    """Render a normalized 2D array to a crisp base64 PNG tile."""
    arr = np.clip(arr_2d.astype(np.float32), 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(arr)
    rgb = (rgba[:, :, :3] * 255.0).astype(np.uint8)
    pil_tile = Image.fromarray(rgb, mode="RGB").resize(
        (scale_to, scale_to),
        Image.Resampling.NEAREST,
    )
    return pil_to_base64_png(pil_tile)


def build_stage_stepper_payload(
    model: torch.nn.Module,
    pil_image: Image.Image,
    image_size: int = 128,
    channels: int = 3,
    normalization: str = "zscore",
    rotation_deg: float = 0.0,
    brightness: float = 1.0,
    class_names: Sequence[str] = CLASS_NAMES,
    top_k_maps: int = 8,
) -> Dict[str, Any]:
    """Run preprocessing + stage-wise forward inspection and serialize visuals for UI stepper."""
    raw_rgb = pil_image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    raw_arr = np.asarray(raw_rgb, dtype=np.uint8)
    raw_contract = describe_tensor(
        raw_arr,
        name="Raw Input Slice (H, W, 3)",
        note=f"Resized RGB preview of MRI slice ({image_size}x{image_size}) prior to normalization",
    )

    tensor_chw, norm_contract = preprocess_pil_image(
        pil_image,
        image_size=image_size,
        channels=channels,
        normalization=normalization,
        rotation_deg=rotation_deg,
        brightness=brightness,
    )

    # Visual preview of normalized channel 0 mapped to [0, 1]
    ch0 = tensor_chw[0].numpy()
    cmin, cmax = float(ch0.min()), float(ch0.max())
    ch0_norm = (ch0 - cmin) / (cmax - cmin) if cmax - cmin > 1e-8 else np.zeros_like(ch0)
    norm_preview_b64 = _array_to_colormap_png(ch0_norm, cmap_name="gray", scale_to=128)

    inspection = inspect_image_tensor(
        model=model,
        x=tensor_chw,
        class_names=class_names,
        top_k_maps=top_k_maps,
    )

    stepper_stages: List[Dict[str, Any]] = [
        {
            "id": "raw_input",
            "title": "0. Input MRI",
            "subtitle": "Disk RGB/Grayscale Slice",
            "explanation": raw_contract["note"],
            "input_shape": list(pil_image.size[::-1]),
            "output_shape": raw_contract["shape"],
            "dtype": raw_contract["dtype"],
            "min": raw_contract["min"],
            "max": raw_contract["max"],
            "mean": raw_contract["mean"],
            "std": raw_contract["std"],
            "sparsity_fraction": 0.0,
            "preview_b64": pil_to_base64_png(raw_rgb),
            "feature_maps": [],
        },
        {
            "id": "normalized_tensor",
            "title": "1. Normalized Tensor",
            "subtitle": f"Normalization: {normalization}",
            "explanation": norm_contract["note"],
            "input_shape": raw_contract["shape"],
            "output_shape": [1] + norm_contract["shape"],
            "dtype": norm_contract["dtype"],
            "min": norm_contract["min"],
            "max": norm_contract["max"],
            "mean": norm_contract["mean"],
            "std": norm_contract["std"],
            "sparsity_fraction": float(np.mean(tensor_chw.numpy() <= 0.0)),
            "preview_b64": norm_preview_b64,
            "feature_maps": [],
        },
    ]

    stage_label_map = {
        "stage1_stem": "2. Stage 1 (Stem)",
        "stage2_early": "3. Stage 2 (Early)",
        "stage3_mid": "4. Stage 3 (Mid)",
        "stage4_deep": "5. Stage 4 (Deep)",
        "pool": "6. Global Pool",
        "classifier": "7. Logits / Softmax",
    }

    for st in inspection["stages"]:
        tiles = [
            {
                "channel_index": fmap["channel_index"],
                "energy": fmap["energy"],
                "image_b64": _array_to_colormap_png(fmap["map"], cmap_name="viridis", scale_to=96),
            }
            for fmap in st["top_feature_maps"]
        ]
        stepper_stages.append(
            {
                "id": st["stage"],
                "title": stage_label_map.get(st["stage"], st["stage"]),
                "subtitle": st["stage"],
                "explanation": st["explanation"],
                "input_shape": st["input_shape"],
                "output_shape": st["output_shape"],
                "dtype": st["dtype"],
                "min": st["min"],
                "max": st["max"],
                "mean": st["mean"],
                "std": st["std"],
                "sparsity_fraction": st["sparsity_fraction"],
                "preview_b64": tiles[0]["image_b64"] if tiles else None,
                "feature_maps": tiles,
            }
        )

    return {
        "tensor_chw": tensor_chw,
        "raw_rgb": raw_rgb,
        "stepper_stages": stepper_stages,
        "inspection": inspection,
    }
