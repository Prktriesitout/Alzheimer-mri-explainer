from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

from src.data.synthetic_demo import generate_demo_dataset
from src.utils.io import resolve_path

CLASS_NAMES: List[str] = [
    "NonDemented",
    "VeryMildDemented",
    "MildDemented",
    "ModerateDemented",
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def resolve_dataset_dir(config: Dict[str, Any]) -> Tuple[Path, bool]:
    """Resolve the active dataset directory, generating the demo dataset if raw data is absent."""
    data_cfg = config.get("data", {})
    raw_dir = resolve_path(data_cfg.get("dataset_dir", "data/raw"))
    classes = config.get("classes", CLASS_NAMES)

    has_raw = raw_dir.exists() and any(
        (raw_dir / cls).exists() and any((raw_dir / cls).iterdir()) for cls in classes
    )
    if has_raw:
        return raw_dir, False

    if not data_cfg.get("use_demo_if_missing", True):
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_dir} and use_demo_if_missing is false."
        )

    demo_dir = resolve_path(data_cfg.get("demo_dataset_dir", "outputs/demo_dataset"))
    generate_demo_dataset(
        root_dir=demo_dir,
        samples_per_class=int(data_cfg.get("demo_samples_per_class", 20)),
        image_size=int(data_cfg.get("image_size", 128)),
        seed=int(config.get("training", {}).get("seed", 42)),
    )
    return demo_dir, True


def describe_tensor(
    tensor: Union[torch.Tensor, np.ndarray],
    name: str,
    note: str = "",
) -> Dict[str, Any]:
    """Compute a structured Tensor Contract summary for notebooks and UI."""
    if isinstance(tensor, np.ndarray):
        arr = tensor.astype(np.float32)
        shape = list(tensor.shape)
        dtype_str = str(tensor.dtype)
    else:
        t_det = tensor.detach().cpu()
        arr = t_det.float().numpy()
        shape = list(t_det.shape)
        dtype_str = str(t_det.dtype)

    return {
        "name": name,
        "shape": shape,
        "dtype": dtype_str,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "note": note,
    }


def format_tensor_contract(
    tensor: Union[torch.Tensor, np.ndarray],
    name: str,
    note: str = "",
) -> str:
    """Format a human-readable Tensor Contract string for notebook cells."""
    stats = describe_tensor(tensor, name=name, note=note)
    line = (
        f"[Tensor Contract] {stats['name']}\n"
        f"  shape : {tuple(stats['shape'])} | dtype: {stats['dtype']}\n"
        f"  range : min={stats['min']:.4f}, max={stats['max']:.4f}, "
        f"mean={stats['mean']:.4f}, std={stats['std']:.4f}"
    )
    if note:
        line += f"\n  change: {note}"
    return line


def preprocess_pil_image(
    img: Image.Image,
    image_size: int = 128,
    channels: int = 3,
    normalization: str = "zscore",
    rotation_deg: float = 0.0,
    brightness: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Preprocess a PIL MRI slice into a `(C, H, W)` float32 tensor with summary stats."""
    work = img.convert("RGB" if channels == 3 else "L")

    if abs(rotation_deg) > 1e-4:
        work = work.rotate(rotation_deg, resample=Image.Resampling.BILINEAR, fillcolor=0)
    if abs(brightness - 1.0) > 1e-4:
        work = ImageEnhance.Brightness(work).enhance(float(brightness))

    work = work.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(work, dtype=np.float32) / 255.0

    if arr.ndim == 2:
        arr = arr[None, :, :]  # (1, H, W)
    else:
        arr = np.transpose(arr, (2, 0, 1))  # (3, H, W)

    norm_mode = normalization.lower().strip()
    if norm_mode == "minmax":
        norm_arr = arr
    elif norm_mode == "zscore":
        mean = float(arr.mean())
        std = float(arr.std())
        norm_arr = (arr - mean) / max(std, 1e-5)
    elif norm_mode == "imagenet":
        if arr.shape[0] == 1:
            norm_arr = (arr - 0.5) / 0.25
        else:
            norm_arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    else:
        raise ValueError(f"Unsupported normalization mode: {normalization}")

    tensor = torch.from_numpy(norm_arr.astype(np.float32))
    stats = describe_tensor(
        tensor,
        name=f"Preprocessed Tensor ({norm_mode})",
        note=f"Resized to {image_size}x{image_size}, channels={channels}, rot={rotation_deg:.1f}deg, brightness={brightness:.2f}",
    )
    return tensor, stats


class AlzheimerMRIDataset(Dataset):
    """PyTorch Dataset wrapping an audited, leak-safe split DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_size: int = 128,
        channels: int = 3,
        normalization: str = "zscore",
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_size = int(image_size)
        self.channels = int(channels)
        self.normalization = normalization
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        rot = 0.0
        bright = 1.0
        if self.augment:
            rot = float(self.rng.uniform(-6.0, 6.0))
            bright = float(self.rng.uniform(0.93, 1.07))

        with Image.open(row["filepath"]) as im:
            tensor, _ = preprocess_pil_image(
                im,
                image_size=self.image_size,
                channels=self.channels,
                normalization=self.normalization,
                rotation_deg=rot,
                brightness=bright,
            )
        return tensor, int(row["label"])


def create_dataloaders(
    splits_df: pd.DataFrame,
    config: Dict[str, Any],
) -> Dict[str, DataLoader]:
    """Create train, val, and test DataLoaders from a splits DataFrame."""
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})

    image_size = int(data_cfg.get("image_size", 128))
    channels = int(data_cfg.get("channels", 3))
    normalization = str(data_cfg.get("normalization", "zscore"))
    batch_size = int(train_cfg.get("batch_size", 16))
    seed = int(train_cfg.get("seed", 42))
    num_workers = int(train_cfg.get("num_workers", 0))

    loaders: Dict[str, DataLoader] = {}
    for split_name in ("train", "val", "test"):
        sub = splits_df[splits_df["split"] == split_name].reset_index(drop=True)
        ds = AlzheimerMRIDataset(
            sub,
            image_size=image_size,
            channels=channels,
            normalization=normalization,
            augment=(split_name == "train"),
            seed=seed,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=min(batch_size, max(1, len(ds))),
            shuffle=(split_name == "train"),
            num_workers=num_workers,
        )
    return loaders
