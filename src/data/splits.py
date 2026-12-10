from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from src.utils.io import ensure_dir, save_json


def create_leak_safe_splits(
    records_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    save_csv_path: Optional[Union[str, Path]] = None,
    save_summary_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Split dataset into train/val/test while locking duplicate clusters to a single split.

    All images sharing a `group_id` (exact or near-duplicate cluster) are assigned together
    to the same split, preventing train/val/test leakage on upsampled datasets.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    if "group_id" not in records_df.columns:
        raise ValueError("records_df must include 'group_id' from audit_dataset()")

    # Build cluster metadata: majority class + image indices
    cluster_rows: Dict[str, List[int]] = defaultdict(list)
    for idx, gid in enumerate(records_df["group_id"].tolist()):
        cluster_rows[gid].append(idx)

    class_to_clusters: Dict[str, List[str]] = defaultdict(list)
    for gid, idxs in sorted(cluster_rows.items()):
        cls_counts = Counter(records_df.iloc[idxs]["class_name"].tolist())
        majority_cls = sorted(cls_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        class_to_clusters[majority_cls].append(gid)

    rng = random.Random(seed)
    group_to_split: Dict[str, str] = {}

    for cls_name in sorted(class_to_clusters.keys()):
        gids = list(class_to_clusters[cls_name])
        rng.shuffle(gids)
        total_imgs = sum(len(cluster_rows[g]) for g in gids)

        if len(gids) < 3:
            # Edge fallback for tiny unit tests
            for i, g in enumerate(gids):
                group_to_split[g] = ["train", "val", "test"][i % 3]
            continue

        # Target image counts per split for this class
        target_val = max(1, round(total_imgs * val_ratio))
        target_test = max(1, round(total_imgs * test_ratio))

        val_gids: List[str] = []
        test_gids: List[str] = []
        train_gids: List[str] = []
        val_count = 0
        test_count = 0

        # Assign smallest-or-shuffled clusters first until val/test reach targets, keeping >=1 for train
        for idx_g, g in enumerate(gids):
            remaining = len(gids) - idx_g
            sz = len(cluster_rows[g])
            if remaining == 1 and not train_gids:
                train_gids.append(g)
            elif val_count < target_val and (len(val_gids) == 0 or val_count + sz <= target_val + 1):
                val_gids.append(g)
                val_count += sz
            elif test_count < target_test and (len(test_gids) == 0 or test_count + sz <= target_test + 1):
                test_gids.append(g)
                test_count += sz
            else:
                train_gids.append(g)

        for g in train_gids:
            group_to_split[g] = "train"
        for g in val_gids:
            group_to_split[g] = "val"
        for g in test_gids:
            group_to_split[g] = "test"

    splits_df = records_df.copy()
    splits_df["split"] = splits_df["group_id"].map(group_to_split)

    # Strict zero-leakage assertions
    split_sets: Dict[str, Dict[str, set]] = {}
    for split_name in ("train", "val", "test"):
        sub = splits_df[splits_df["split"] == split_name]
        split_sets[split_name] = {
            "rel_path": set(sub["rel_path"].tolist()),
            "sha256": set(sub["sha256"].tolist()),
            "group_id": set(sub["group_id"].tolist()),
        }

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        for key in ("rel_path", "sha256", "group_id"):
            overlap = split_sets[a][key] & split_sets[b][key]
            if overlap:
                raise AssertionError(
                    f"Leakage detected between {a} and {b} on '{key}': {len(overlap)} overlapping items"
                )

    per_split_counts: Dict[str, Dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        sub = splits_df[splits_df["split"] == split_name]
        per_split_counts[split_name] = {
            "total": int(len(sub)),
            "clusters": int(sub["group_id"].nunique()),
            "by_class": {
                str(k): int(v) for k, v in sub["class_name"].value_counts().to_dict().items()
            },
        }

    summary: Dict[str, Any] = {
        "seed": int(seed),
        "requested_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "total_images": int(len(splits_df)),
        "per_split": per_split_counts,
        "leakage_checks": {
            "path_overlap": 0,
            "sha256_overlap": 0,
            "group_id_overlap": 0,
            "verified_leak_free": True,
        },
    }

    if save_csv_path is not None:
        csv_out = Path(save_csv_path)
        ensure_dir(csv_out.parent)
        splits_df.to_csv(csv_out, index=False)

    if save_summary_path is not None:
        save_json(summary, save_summary_path)

    return splits_df, summary
