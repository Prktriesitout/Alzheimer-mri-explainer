from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image

from src.data.synthetic_demo import DEFAULT_CLASSES
from src.utils.io import save_json

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def compute_sha256(path: Union[str, Path]) -> str:
    """Compute SHA-256 hex digest of a file for exact-duplicate detection."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) from a PIL image."""
    gray = pil_img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(h1: int, h2: int) -> int:
    """Compute bitwise Hamming distance between two integer hashes (Python 3.9 safe)."""
    return bin(h1 ^ h2).count("1")


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def audit_dataset(
    dataset_dir: Union[str, Path],
    classes: Optional[List[str]] = None,
    dhash_threshold: int = 4,
    max_samples_per_class: Optional[int] = None,
    seed: int = 42,
    save_report_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Scan class folders, inspect image properties, and cluster exact/near duplicates.

    Args:
        max_samples_per_class: Optional deterministic cap per class for rapid CPU runs
            on large datasets (~44k images). Set None to audit every file on disk.

    Returns:
        records_df: Per-image audit table with `group_id` for leak-safe splitting.
        report_dict: Summary dictionary suitable for JSON reporting and notebooks.
    """
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    class_names = list(classes) if classes is not None else list(DEFAULT_CLASSES)
    records: List[Dict[str, Any]] = []
    corrupt_files: List[Dict[str, str]] = []
    on_disk_class_counts: Dict[str, int] = {}
    rng = random.Random(seed)

    for label_idx, cls_name in enumerate(class_names):
        cls_dir = root / cls_name
        if not cls_dir.exists():
            on_disk_class_counts[cls_name] = 0
            continue
        files = sorted(
            p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        on_disk_class_counts[cls_name] = len(files)
        if max_samples_per_class is not None and len(files) > int(max_samples_per_class):
            files = rng.sample(files, int(max_samples_per_class))
            files.sort()
        for img_path in files:
            rel_path = img_path.relative_to(root).as_posix()
            try:
                sha256 = compute_sha256(img_path)
                with Image.open(img_path) as im:
                    im.load()
                    width, height = im.size
                    mode = im.mode
                    dhash_int = compute_dhash(im, hash_size=8)
                    arr = np.asarray(im.convert("L"), dtype=np.float32)
                    px_min = float(arr.min())
                    px_max = float(arr.max())
                    px_mean = float(arr.mean())
                    px_std = float(arr.std())

                records.append(
                    {
                        "filepath": str(img_path.resolve()),
                        "rel_path": rel_path,
                        "class_name": cls_name,
                        "label": label_idx,
                        "width": int(width),
                        "height": int(height),
                        "mode": mode,
                        "channels": len(im.getbands()),
                        "pixel_min": px_min,
                        "pixel_max": px_max,
                        "pixel_mean": px_mean,
                        "pixel_std": px_std,
                        "sha256": sha256,
                        "dhash": f"{dhash_int:016x}",
                        "dhash_int": dhash_int,
                    }
                )
            except Exception as exc:
                corrupt_files.append({"rel_path": rel_path, "error": str(exc)})

    if not records:
        raise RuntimeError(f"No valid images found under {root} for classes {class_names}")

    df = pd.DataFrame(records)
    n = len(df)
    uf = _UnionFind(n)

    # 1. Link exact byte duplicates via SHA-256
    sha_groups: Dict[str, List[int]] = defaultdict(list)
    for idx, sha in enumerate(df["sha256"].tolist()):
        sha_groups[sha].append(idx)
    for idxs in sha_groups.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # 2. Cluster near-duplicates via bounded-diameter leader clustering on dHash
    #    (avoids transitive single-linkage mega-clusters across unrelated MRI slices)
    dhash_to_indices: Dict[int, List[int]] = defaultdict(list)
    for idx, dh in enumerate(df["dhash_int"].tolist()):
        dhash_to_indices[dh].append(idx)
    for idxs in dhash_to_indices.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    unique_hashes = list(dhash_to_indices.keys())
    cluster_reps: List[int] = []
    if len(unique_hashes) <= 5000:
        for h in unique_hashes:
            matched_rep: Optional[int] = None
            for rep_h in cluster_reps:
                if hamming_distance(h, rep_h) <= dhash_threshold:
                    matched_rep = rep_h
                    break
            if matched_rep is not None:
                uf.union(dhash_to_indices[matched_rep][0], dhash_to_indices[h][0])
            else:
                cluster_reps.append(h)
    else:
        # 4-band 16-bit LSH index for fast bounded-diameter clustering on ~44k scans
        buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for h in unique_hashes:
            matched_rep = None
            seen_cands = set()
            for band in range(4):
                part = (h >> (band * 16)) & 0xFFFF
                for rep_h in buckets[(band, part)]:
                    if rep_h in seen_cands:
                        continue
                    seen_cands.add(rep_h)
                    if hamming_distance(h, rep_h) <= dhash_threshold:
                        matched_rep = rep_h
                        break
                if matched_rep is not None:
                    break
            if matched_rep is not None:
                uf.union(dhash_to_indices[matched_rep][0], dhash_to_indices[h][0])
            else:
                for band in range(4):
                    part = (h >> (band * 16)) & 0xFFFF
                    buckets[(band, part)].append(h)

    # Assign contiguous readable cluster group_id
    root_to_gid: Dict[int, str] = {}
    group_ids: List[str] = []
    for idx in range(n):
        r = uf.find(idx)
        if r not in root_to_gid:
            root_to_gid[r] = f"grp_{len(root_to_gid):05d}"
        group_ids.append(root_to_gid[r])

    df["group_id"] = group_ids
    cluster_sizes = Counter(group_ids)
    df["cluster_size"] = df["group_id"].map(cluster_sizes)
    df["is_exact_dup"] = df["sha256"].map(lambda s: len(sha_groups[s]) > 1)
    df["is_clustered_dup"] = df["cluster_size"] > 1

    # Drop internal int column before exporting CSV/records
    df = df.drop(columns=["dhash_int"])

    class_counts = {cls: int((df["class_name"] == cls).sum()) for cls in class_names}
    mode_counts = {str(k): int(v) for k, v in df["mode"].value_counts().to_dict().items()}
    size_counts = {
        f"{int(w)}x{int(h)}": int(c)
        for (w, h), c in df.groupby(["width", "height"]).size().to_dict().items()
    }
    exact_dup_files = int(sum(len(v) - 1 for v in sha_groups.values() if len(v) > 1))
    multi_item_clusters = sum(1 for sz in cluster_sizes.values() if sz > 1)
    images_in_dup_clusters = int(sum(sz for sz in cluster_sizes.values() if sz > 1))

    report: Dict[str, Any] = {
        "dataset_dir": str(root.resolve()),
        "total_files_on_disk": int(sum(on_disk_class_counts.values())),
        "on_disk_class_counts": on_disk_class_counts,
        "max_samples_per_class": int(max_samples_per_class) if max_samples_per_class is not None else None,
        "total_images": int(n),
        "corrupt_file_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "class_counts": class_counts,
        "mode_distribution": mode_counts,
        "resolution_distribution": size_counts,
        "pixel_stats": {
            "global_min": float(df["pixel_min"].min()),
            "global_max": float(df["pixel_max"].max()),
            "mean_of_means": float(df["pixel_mean"].mean()),
            "mean_of_stds": float(df["pixel_std"].mean()),
        },
        "duplicate_audit": {
            "dhash_hamming_threshold": int(dhash_threshold),
            "unique_sha256_count": len(sha_groups),
            "exact_duplicate_extra_copies": exact_dup_files,
            "total_clusters": len(cluster_sizes),
            "clusters_with_duplicates": int(multi_item_clusters),
            "images_in_duplicate_clusters": images_in_dup_clusters,
        },
    }

    if save_report_path is not None:
        save_json(report, save_report_path)

    return df, report
