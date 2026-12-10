from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import yaml


def get_project_root() -> Path:
    """Return the root directory of alzheimer-mri-explainer."""
    return Path(__file__).resolve().parents[2]


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create directory (and parents) if it does not exist and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_path(path: Union[str, Path], base_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve a path relative to project root (or base_dir) unless already absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    root = Path(base_dir) if base_dir is not None else get_project_root()
    return (root / p).resolve()


def load_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load YAML configuration, defaulting to configs/config.yaml."""
    cfg_path = (
        resolve_path(path)
        if path is not None
        else get_project_root() / "configs" / "config.yaml"
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def save_json(data: Any, path: Union[str, Path]) -> Path:
    """Serialize data to JSON with readable indentation."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return out_path


def load_json(path: Union[str, Path]) -> Any:
    """Load JSON file from disk."""
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(
    model: torch.nn.Module,
    metadata: Dict[str, Any],
    path: Union[str, Path],
) -> Path:
    """Save model state_dict alongside metadata dictionary."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    payload = {
        "model_state_dict": model.state_dict(),
        "metadata": metadata,
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    model: torch.nn.Module,
    path: Union[str, Path],
    map_location: str = "cpu",
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load checkpoint weights into model and return (model, metadata)."""
    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        model.load_state_dict(payload["model_state_dict"])
        metadata = payload.get("metadata", {})
    else:
        model.load_state_dict(payload)
        metadata = {}
    return model, metadata
