from __future__ import annotations

from src.data.audit import audit_dataset, compute_dhash, compute_sha256, hamming_distance
from src.data.dataset import (
    CLASS_NAMES,
    AlzheimerMRIDataset,
    create_dataloaders,
    describe_tensor,
    format_tensor_contract,
    preprocess_pil_image,
    resolve_dataset_dir,
)
from src.data.splits import create_leak_safe_splits
from src.data.synthetic_demo import generate_demo_dataset

__all__ = [
    "AlzheimerMRIDataset",
    "CLASS_NAMES",
    "audit_dataset",
    "compute_dhash",
    "compute_sha256",
    "create_dataloaders",
    "create_leak_safe_splits",
    "describe_tensor",
    "format_tensor_contract",
    "generate_demo_dataset",
    "hamming_distance",
    "preprocess_pil_image",
    "resolve_dataset_dir",
]
