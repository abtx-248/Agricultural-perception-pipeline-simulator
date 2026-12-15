"""Pixel-level segmentation metrics on the source image grid."""

import numpy as np

from perception.phenobench import CLASS_NAMES, IGNORE


def score(truth: np.ndarray, prediction: np.ndarray) -> dict:
    if truth.shape != prediction.shape:
        raise ValueError(f"Prediction shape {prediction.shape} must match mask {truth.shape}")
    if not np.issubdtype(prediction.dtype, np.integer) or not np.isin(prediction, (0, 1, 2)).all():
        raise ValueError("Prediction must contain only integer class IDs 0, 1 and 2")

    valid = truth != IGNORE
    count = len(CLASS_NAMES)
    encoded = count * truth[valid].astype(np.int64) + prediction[valid]
    confusion = np.bincount(encoded, minlength=count**2).reshape(count, count)
    return summarize(confusion, int(truth.size - valid.sum()))


def summarize(confusion: np.ndarray, ignored_pixels: int) -> dict:
    """Compute scores from summed pixel counts across one or more frames."""
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        hits = int(confusion[index, index])
        actual = int(confusion[index, :].sum())
        predicted = int(confusion[:, index].sum())
        union = actual + predicted - hits
        per_class[name] = {
            "support": actual,
            "iou": hits / union if union else None,
            "precision": hits / predicted if predicted else None,
            "recall": hits / actual if actual else None,
        }

    ious = [entry["iou"] for entry in per_class.values() if entry["iou"] is not None]
    return {
        "valid_pixels": int(confusion.sum()),
        "ignored_pixels": ignored_pixels,
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
        "mean_iou": sum(ious) / len(ious) if ious else None,
    }
