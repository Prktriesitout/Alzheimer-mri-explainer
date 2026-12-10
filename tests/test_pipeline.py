from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from explainer_app.app import app
from src.data.audit import audit_dataset
from src.data.dataset import CLASS_NAMES, create_dataloaders, preprocess_pil_image
from src.data.splits import create_leak_safe_splits
from src.data.synthetic_demo import generate_demo_dataset
from src.eval.gradcam import GradCAM, overlay_gradcam
from src.eval.metrics import compute_classification_metrics
from src.models.baseline_cnn import BaselineAlzheimerCNN
from src.models.tensor_inspector import inspect_image_tensor
from src.models.transfer_model import TransferAlzheimerModel
from src.utils.io import load_config


def test_demo_audit_and_leak_safe_splits(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo_mri"
    generate_demo_dataset(demo_dir, samples_per_class=12, image_size=128, seed=42)

    records_df, report = audit_dataset(demo_dir, classes=CLASS_NAMES, dhash_threshold=4)
    assert report["total_images"] == 48
    assert report["corrupt_file_count"] == 0
    assert report["duplicate_audit"]["exact_duplicate_extra_copies"] >= 8
    assert report["duplicate_audit"]["clusters_with_duplicates"] >= 4

    splits_df, summary = create_leak_safe_splits(
        records_df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    assert summary["leakage_checks"]["verified_leak_free"] is True

    # Verify zero overlap across train/val/test on paths, hashes, and cluster group_ids
    for col in ("rel_path", "sha256", "group_id"):
        tr = set(splits_df[splits_df["split"] == "train"][col])
        va = set(splits_df[splits_df["split"] == "val"][col])
        te = set(splits_df[splits_df["split"] == "test"][col])
        assert tr.isdisjoint(va)
        assert tr.isdisjoint(te)
        assert va.isdisjoint(te)

    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    loaders = create_dataloaders(splits_df, cfg)
    xb, yb = next(iter(loaders["train"]))
    assert xb.ndim == 4 and xb.shape[1:] == (3, 128, 128)
    assert yb.ndim == 1


def test_preprocessing_and_models_with_inspector() -> None:
    arr = np.random.randint(0, 255, size=(128, 128), dtype=np.uint8)
    pil_img = Image.fromarray(arr, mode="L")
    tensor_chw, stats = preprocess_pil_image(pil_img, image_size=128, channels=3, normalization="zscore")
    assert tuple(tensor_chw.shape) == (3, 128, 128)
    assert abs(stats["mean"]) < 1e-3

    for model in (
        BaselineAlzheimerCNN(in_channels=3, num_classes=4),
        TransferAlzheimerModel(backbone="resnet18", in_channels=3, num_classes=4, pretrained=False),
    ):
        report = inspect_image_tensor(model, tensor_chw, class_names=CLASS_NAMES, top_k_maps=4)
        assert len(report["stages"]) == 6
        assert report["predicted_class"] in CLASS_NAMES
        assert abs(sum(report["probabilities"].values()) - 1.0) < 1e-4


def test_metrics_and_gradcam() -> None:
    y_true = [0, 0, 1, 1, 2, 2, 3, 3]
    y_pred = [0, 1, 1, 1, 2, 3, 3, 3]
    metrics = compute_classification_metrics(y_true, y_pred, class_names=CLASS_NAMES)
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert metrics["stage_error_analysis"]["exact_matches"] == 6
    assert metrics["stage_error_analysis"]["adjacent_stage_confusions"] == 2
    assert metrics["stage_error_analysis"]["distant_confusions"] == 0

    model = BaselineAlzheimerCNN(in_channels=3, num_classes=4)
    x = torch.randn(3, 128, 128)
    gc = GradCAM(model)
    heatmap, used_cls, logits = gc.generate(x)
    assert heatmap.shape == (128, 128)
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0
    assert 0 <= used_cls < 4
    assert tuple(logits.shape) == (1, 4)

    base_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    overlay = overlay_gradcam(base_rgb, heatmap, alpha=0.5)
    assert overlay.shape == (128, 128, 3) and overlay.dtype == np.uint8


def test_explainer_fastapi_endpoints() -> None:
    client = TestClient(app)

    res_home = client.get("/")
    assert res_home.status_code == 200
    assert "Inside 4-Class Alzheimer's MRI Classification" in res_home.text

    res_samples = client.get("/api/samples")
    assert res_samples.status_code == 200
    samples_data = res_samples.json()
    assert len(samples_data["samples"]) >= 4

    sid_a = samples_data["samples"][0]["sample_id"]
    sid_b = samples_data["samples"][-1]["sample_id"]

    res_inspect = client.post("/api/inspect", json={"sample_id": sid_a, "arch": "baseline_cnn"})
    assert res_inspect.status_code == 200
    insp = res_inspect.json()
    assert len(insp["stages"]) == 8
    assert insp["gradcam"]["overlay_b64"].startswith("data:image/png;base64,")

    # Also test custom image base64 upload
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64), 120, dtype=np.uint8), mode="L").save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    res_upload = client.post(
        "/api/inspect",
        json={"image_base64": f"data:image/jpeg;base64,{b64}", "normalization": "minmax"},
    )
    assert res_upload.status_code == 200
    assert res_upload.json()["probabilities"]["error_status"] == "unlabeled_upload"

    res_cmp = client.post("/api/compare", json={"sample_id_a": sid_a, "sample_id_b": sid_b})
    assert res_cmp.status_code == 200
    cmp_data = res_cmp.json()
    assert cmp_data["sample_a"]["sample_id"] == sid_a
    assert cmp_data["sample_b"]["sample_id"] == sid_b
