from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.data.dataset import CLASS_NAMES, describe_tensor


class TensorInspector:
    """Attaches forward hooks to named model stages to record tensor contracts and feature maps."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._handles: List[Any] = []
        self._captured: Dict[str, Dict[str, Any]] = OrderedDict()

    def register_hooks(self) -> None:
        self.remove_hooks()
        self._captured.clear()
        if hasattr(self.model, "get_stage_specs"):
            specs = self.model.get_stage_specs()
        else:
            specs = [(name, mod, "") for name, mod in self.model.named_children()]

        for stage_key, module, explanation in specs:
            def _make_hook(key: str, note: str):
                def _hook(mod: nn.Module, inputs: Any, output: torch.Tensor) -> None:
                    inp_tensor = inputs[0] if isinstance(inputs, (tuple, list)) and inputs else None
                    out_det = output.detach().cpu()
                    self._captured[key] = {
                        "stage": key,
                        "explanation": note,
                        "input_shape": list(inp_tensor.shape) if isinstance(inp_tensor, torch.Tensor) else None,
                        "output": out_det,
                    }

                return _hook

            handle = module.register_forward_hook(_make_hook(stage_key, explanation))
            self._handles.append(handle)

    def remove_hooks(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def __enter__(self) -> "TensorInspector":
        self.register_hooks()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove_hooks()

    def summarize(self, top_k_maps: int = 8) -> List[Dict[str, Any]]:
        """Summarize captured tensors and extract top-K spatial activation maps per 4D stage."""
        summaries: List[Dict[str, Any]] = []
        for key, entry in self._captured.items():
            out = entry["output"]
            contract = describe_tensor(out, name=key, note=entry["explanation"])
            arr = out.float().numpy()
            sparsity = float(np.mean(arr <= 0.0))

            maps: List[Dict[str, Any]] = []
            if out.ndim == 4 and out.shape[0] >= 1 and out.shape[2] > 1 and out.shape[3] > 1:
                # Select top-K channels by mean activation energy on sample 0
                sample_act = arr[0]  # (C, H, W)
                energies = np.mean(np.abs(sample_act), axis=(1, 2))
                top_indices = np.argsort(-energies)[: min(top_k_maps, sample_act.shape[0])]
                for ch_idx in top_indices:
                    fmap = sample_act[int(ch_idx)]
                    fmin, fmax = float(fmap.min()), float(fmap.max())
                    if fmax - fmin > 1e-8:
                        norm_map = (fmap - fmin) / (fmax - fmin)
                    else:
                        norm_map = np.zeros_like(fmap, dtype=np.float32)
                    maps.append(
                        {
                            "channel_index": int(ch_idx),
                            "energy": float(energies[int(ch_idx)]),
                            "map": norm_map.astype(np.float32),
                        }
                    )

            summaries.append(
                {
                    "stage": key,
                    "explanation": entry["explanation"],
                    "input_shape": entry["input_shape"],
                    "output_shape": contract["shape"],
                    "dtype": contract["dtype"],
                    "min": contract["min"],
                    "max": contract["max"],
                    "mean": contract["mean"],
                    "std": contract["std"],
                    "sparsity_fraction": sparsity,
                    "top_feature_maps": maps,
                }
            )
        return summaries


def inspect_image_tensor(
    model: nn.Module,
    x: torch.Tensor,
    class_names: Optional[Sequence[str]] = None,
    top_k_maps: int = 8,
) -> Dict[str, Any]:
    """Run a single forward pass with hooks and return stage contracts + class probabilities."""
    names = list(class_names) if class_names is not None else list(CLASS_NAMES)
    if x.ndim == 3:
        x_batch = x.unsqueeze(0)
    else:
        x_batch = x

    was_training = model.training
    model.eval()
    try:
        with TensorInspector(model) as inspector:
            with torch.no_grad():
                logits = model(x_batch)
            stages = inspector.summarize(top_k_maps=top_k_maps)
    finally:
        if was_training:
            model.train()

    probs = torch.softmax(logits[0].detach().cpu(), dim=0).numpy()
    pred_idx = int(np.argmax(probs))

    return {
        "input_contract": describe_tensor(
            x_batch.detach().cpu(),
            name="Input Batch Tensor",
            note="Normalized input slice fed to stage1_stem",
        ),
        "stages": stages,
        "logits": [float(v) for v in logits[0].detach().cpu().tolist()],
        "probabilities": {names[i]: float(probs[i]) for i in range(len(names))},
        "predicted_index": pred_idx,
        "predicted_class": names[pred_idx],
        "confidence": float(probs[pred_idx]),
    }
