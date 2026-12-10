from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from src.data.audit import audit_dataset
from src.data.dataset import (
    CLASS_NAMES,
    create_dataloaders,
    preprocess_pil_image,
    resolve_dataset_dir,
)
from src.data.splits import create_leak_safe_splits
from src.eval.gradcam import GradCAM, overlay_gradcam
from src.eval.metrics import compute_classification_metrics
from src.models.tensor_inspector import inspect_image_tensor
from src.models.transfer_model import build_model
from src.utils.io import ensure_dir, load_config, resolve_path, save_checkpoint, save_json
from src.utils.seed import set_seed


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Train model for one epoch and return `(avg_loss, accuracy)`."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        bs = int(y.size(0))
        total_loss += float(loss.item()) * bs
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == y).sum().item())
        total += bs

    return total_loss / max(1, total), correct / max(1, total)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Evaluate model on a DataLoader and return loss plus detailed metrics."""
    model.eval()
    total_loss = 0.0
    total = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    all_probs: List[List[float]] = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        bs = int(y.size(0))
        total_loss += float(loss.item()) * bs
        total += bs
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        y_true.extend(y.cpu().tolist())
        y_pred.extend(preds.tolist())
        all_probs.extend(probs.tolist())

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names or CLASS_NAMES,
    )
    metrics["loss"] = total_loss / max(1, total)
    metrics["y_true"] = y_true
    metrics["y_pred"] = y_pred
    metrics["probabilities"] = all_probs
    return metrics


def fit_model(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    epochs: int = 4,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: Optional[torch.device] = None,
    class_names: Optional[List[str]] = None,
) -> Tuple[nn.Module, List[Dict[str, float]], Dict[str, Any]]:
    """Train model with AdamW + best-val Macro F1 tracking, then evaluate on test."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: List[Dict[str, float]] = []
    best_val_f1 = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, dev)
        val_metrics = evaluate_model(model, loaders["val"], criterion, dev, class_names=class_names)
        row = {
            "epoch": epoch,
            "train_loss": float(tr_loss),
            "train_acc": float(tr_acc),
            "val_loss": float(val_metrics["loss"]),
            "val_acc": float(val_metrics["accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
        }
        history.append(row)

        if val_metrics["macro_f1"] >= best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_metrics = evaluate_model(model, loaders["test"], criterion, dev, class_names=class_names)
    return model, history, test_metrics


def export_sample_assets(
    model: nn.Module,
    splits_df: pd.DataFrame,
    config: Dict[str, Any],
    exports_dir: Path,
) -> Dict[str, Any]:
    """Export representative samples across all 4 classes with Grad-CAM & tensor summaries."""
    ensure_dir(exports_dir)
    samples_dir = ensure_dir(exports_dir / "samples")
    gradcam_dir = ensure_dir(exports_dir / "gradcam")

    data_cfg = config.get("data", {})
    classes = config.get("classes", CLASS_NAMES)
    image_size = int(data_cfg.get("image_size", 128))
    channels = int(data_cfg.get("channels", 3))
    normalization = str(data_cfg.get("normalization", "zscore"))

    # Prefer test split samples so explainer shows unseen slices first
    manifest_samples: List[Dict[str, Any]] = []
    gradcam = GradCAM(model)

    for cls_name in classes:
        cls_sub = splits_df[(splits_df["class_name"] == cls_name) & (splits_df["split"] == "test")]
        if cls_sub.empty:
            cls_sub = splits_df[splits_df["class_name"] == cls_name]
        chosen = cls_sub.head(2)

        for idx_in_cls, (_, row) in enumerate(chosen.iterrows()):
            sample_id = f"{cls_name.lower()}_{idx_in_cls}"
            src_path = Path(row["filepath"])
            with Image.open(src_path) as im:
                rgb_resized = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
                sample_out = samples_dir / f"{sample_id}.jpg"
                rgb_resized.save(sample_out, format="JPEG", quality=92)
                tensor, _ = preprocess_pil_image(
                    im,
                    image_size=image_size,
                    channels=channels,
                    normalization=normalization,
                )

            insp = inspect_image_tensor(model, tensor, class_names=classes, top_k_maps=4)
            heatmap, used_cls, _ = gradcam.generate(tensor, target_class=None)
            overlay_rgb = overlay_gradcam(np.asarray(rgb_resized), heatmap, alpha=0.45)
            overlay_out = gradcam_dir / f"{sample_id}_gradcam.png"
            Image.fromarray(overlay_rgb).save(overlay_out)

            manifest_samples.append(
                {
                    "sample_id": sample_id,
                    "true_class": cls_name,
                    "true_index": int(row["label"]),
                    "split": str(row["split"]),
                    "group_id": str(row["group_id"]),
                    "image_rel_path": sample_out.relative_to(exports_dir).as_posix(),
                    "gradcam_rel_path": overlay_out.relative_to(exports_dir).as_posix(),
                    "predicted_class": insp["predicted_class"],
                    "predicted_index": insp["predicted_index"],
                    "confidence": insp["confidence"],
                    "probabilities": insp["probabilities"],
                    "stage_shapes": {
                        st["stage"]: st["output_shape"] for st in insp["stages"]
                    },
                }
            )

    manifest = {
        "image_size": image_size,
        "channels": channels,
        "normalization": normalization,
        "classes": classes,
        "samples": manifest_samples,
    }
    save_json(manifest, exports_dir / "manifest.json")
    return manifest


def run_demo_pipeline(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Run end-to-end audit, leak-safe split, training, evaluation, and explainer export."""
    config = load_config(config_path)
    classes = config.get("classes", CLASS_NAMES)
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    out_cfg = config.get("outputs", {})

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    dataset_dir, used_demo = resolve_dataset_dir(config)
    reports_dir = ensure_dir(resolve_path(out_cfg.get("reports", "outputs/reports")))
    checkpoints_dir = ensure_dir(resolve_path(out_cfg.get("checkpoints", "outputs/checkpoints")))
    exports_dir = ensure_dir(resolve_path(out_cfg.get("exports", "outputs/exports")))

    max_per_class = data_cfg.get("max_samples_per_class")
    print(
        f"[1/4] Auditing dataset at {dataset_dir} (used_demo={used_demo}, "
        f"max_samples_per_class={max_per_class})...",
        flush=True,
    )
    records_df, audit_report = audit_dataset(
        dataset_dir=dataset_dir,
        classes=classes,
        dhash_threshold=int(data_cfg.get("dhash_hamming_threshold", 4)),
        max_samples_per_class=int(max_per_class) if max_per_class is not None else None,
        seed=seed,
        save_report_path=reports_dir / "audit_report.json",
    )

    print(
        f"[2/4] Building leak-safe splits over {len(records_df)} images "
        f"({audit_report['duplicate_audit']['total_clusters']} clusters)...",
        flush=True,
    )
    ratios = data_cfg.get("split_ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    splits_df, split_summary = create_leak_safe_splits(
        records_df=records_df,
        train_ratio=float(ratios.get("train", 0.70)),
        val_ratio=float(ratios.get("val", 0.15)),
        test_ratio=float(ratios.get("test", 0.15)),
        seed=seed,
        save_csv_path=reports_dir / "splits.csv",
        save_summary_path=reports_dir / "split_summary.json",
    )

    loaders = create_dataloaders(splits_df, config)
    model = build_model(
        arch=str(model_cfg.get("arch", "baseline_cnn")),
        in_channels=int(data_cfg.get("channels", 3)),
        num_classes=int(model_cfg.get("num_classes", len(classes))),
        dropout=float(model_cfg.get("dropout", 0.3)),
        pretrained=bool(model_cfg.get("pretrained", False)),
    )

    epochs = int(train_cfg.get("epochs", 3))
    print(f"[3/4] Training {model_cfg.get('arch', 'baseline_cnn')} for {epochs} epochs...", flush=True)
    model, history, test_metrics = fit_model(
        model=model,
        loaders=loaders,
        epochs=epochs,
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        class_names=classes,
    )

    ckpt_path = checkpoints_dir / f"{model_cfg.get('arch', 'baseline_cnn')}_demo.pt"
    save_checkpoint(
        model=model,
        metadata={
            "arch": model_cfg.get("arch", "baseline_cnn"),
            "classes": classes,
            "image_size": int(data_cfg.get("image_size", 128)),
            "channels": int(data_cfg.get("channels", 3)),
            "normalization": str(data_cfg.get("normalization", "zscore")),
            "test_accuracy": test_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
        },
        path=ckpt_path,
    )

    eval_report = {
        "used_demo_dataset": used_demo,
        "checkpoint": str(ckpt_path),
        "history": history,
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "probabilities"},
        "audit_summary": audit_report["duplicate_audit"],
        "split_summary": split_summary["per_split"],
    }
    save_json(eval_report, reports_dir / "eval_report.json")
    print("[4/4] Exporting sample predictions and Grad-CAM visuals...", flush=True)
    manifest = export_sample_assets(model, splits_df, config, exports_dir)

    return {
        "used_demo_dataset": used_demo,
        "checkpoint": str(ckpt_path),
        "history": history,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "exported_samples": len(manifest["samples"]),
    }


if __name__ == "__main__":
    summary = run_demo_pipeline()
    print(
        f"Demo pipeline complete | used_demo={summary['used_demo_dataset']} | "
        f"test_acc={summary['test_accuracy']:.3f} | test_macro_f1={summary['test_macro_f1']:.3f} | "
        f"exported_samples={summary['exported_samples']}"
    )
