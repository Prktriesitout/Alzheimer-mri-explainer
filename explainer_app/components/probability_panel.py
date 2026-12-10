from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.data.dataset import CLASS_NAMES


def build_probability_payload(
    probabilities: Dict[str, float],
    logits: Sequence[float],
    predicted_index: int,
    true_class: Optional[str] = None,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Any]:
    """Compute class probability breakdown, entropy, and adjacent-stage confusion context."""
    names = list(class_names)
    probs_arr = np.array([probabilities[c] for c in names], dtype=np.float64)
    probs_safe = np.clip(probs_arr, 1e-12, 1.0)
    entropy = float(-np.sum(probs_safe * np.log(probs_safe)))
    max_entropy = float(np.log(len(names)))

    predicted_class = names[predicted_index]
    confidence = float(probs_arr[predicted_index])

    error_status = "unlabeled_upload"
    stage_distance: Optional[int] = None
    error_message = "Uploaded slice has no ground-truth label; inspect predicted stage & Grad-CAM focus."

    if true_class is not None and true_class in names:
        true_idx = names.index(true_class)
        stage_distance = abs(int(predicted_index) - int(true_idx))
        if stage_distance == 0:
            error_status = "exact_match"
            error_message = f"Exact match: model predicted {predicted_class}, matching ground truth."
        elif stage_distance == 1:
            error_status = "adjacent_stage_confusion"
            error_message = (
                f"Adjacent-stage confusion (distance=1): ground truth is {true_class}, "
                f"but model predicted neighboring stage {predicted_class}."
            )
        else:
            error_status = "distant_confusion"
            error_message = (
                f"Distant stage mismatch (distance={stage_distance}): ground truth is {true_class}, "
                f"model predicted {predicted_class}."
            )

    rows: List[Dict[str, Any]] = []
    for idx, cls_name in enumerate(names):
        rows.append(
            {
                "index": idx,
                "class_name": cls_name,
                "probability": float(probabilities[cls_name]),
                "logit": float(logits[idx]),
                "is_predicted": idx == predicted_index,
                "is_true": (true_class == cls_name),
            }
        )

    return {
        "predicted_class": predicted_class,
        "predicted_index": int(predicted_index),
        "true_class": true_class,
        "confidence": confidence,
        "entropy": entropy,
        "normalized_entropy": entropy / max(max_entropy, 1e-8),
        "error_status": error_status,
        "stage_distance": stage_distance,
        "error_message": error_message,
        "classes": rows,
    }
