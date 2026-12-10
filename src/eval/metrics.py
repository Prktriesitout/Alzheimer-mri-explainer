from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.data.dataset import CLASS_NAMES


def compute_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = 4,
) -> np.ndarray:
    """Compute a `(num_classes, num_classes)` confusion matrix (rows=true, cols=pred)."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
            cm[int(t), int(p)] += 1
    return cm


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute multi-class accuracy, Macro F1, per-class metrics, and adjacent-stage error context."""
    names = list(class_names) if class_names is not None else list(CLASS_NAMES)
    num_classes = len(names)
    yt = np.asarray(list(y_true), dtype=np.int64)
    yp = np.asarray(list(y_pred), dtype=np.int64)

    if len(yt) == 0:
        raise ValueError("Cannot compute metrics on empty predictions.")

    cm = compute_confusion_matrix(yt, yp, num_classes=num_classes)
    total = int(len(yt))
    accuracy = float(np.sum(yt == yp) / total)

    per_class: Dict[str, Dict[str, float]] = {}
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []

    for idx, cls_name in enumerate(names):
        tp = float(cm[idx, idx])
        fp = float(cm[:, idx].sum() - tp)
        fn = float(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[cls_name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    # Adjacent-stage confusion breakdown (key clinical/educational context for ordered dementia stages)
    diffs = np.abs(yt - yp)
    exact_matches = int(np.sum(diffs == 0))
    adjacent_confusions = int(np.sum(diffs == 1))
    distant_confusions = int(np.sum(diffs >= 2))
    total_errors = int(np.sum(diffs > 0))

    error_pairs: Counter = Counter()
    for t, p in zip(yt.tolist(), yp.tolist()):
        if t != p:
            error_pairs[f"{names[t]} -> {names[p]}"] += 1

    return {
        "total_samples": total,
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": names,
        "stage_error_analysis": {
            "exact_matches": exact_matches,
            "adjacent_stage_confusions": adjacent_confusions,
            "distant_confusions": distant_confusions,
            "adjacent_share_of_errors": float(adjacent_confusions / total_errors) if total_errors > 0 else 0.0,
            "top_confused_pairs": [
                {"pair": pair, "count": int(cnt)} for pair, cnt in error_pairs.most_common(5)
            ],
        },
    }
