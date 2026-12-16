"""Explicit multiclass confusion-derived metrics with documented empty-class handling."""

from __future__ import annotations

import torch

CLASS_NAMES = {0: "background", 1: "RV", 2: "MYO", 3: "LV"}


def confusion_counts(prediction: torch.Tensor, target: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError(f"Prediction and target shapes differ: {prediction.shape} vs {target.shape}")
    prediction, target = prediction.long().reshape(-1), target.long().reshape(-1)
    if prediction.numel() and (prediction.min() < 0 or prediction.max() >= num_classes):
        raise ValueError("Prediction has label outside configured class range")
    if target.numel() and (target.min() < 0 or target.max() >= num_classes):
        raise ValueError("Target has label outside configured class range")
    encoded = target * num_classes + prediction
    return torch.bincount(encoded, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def metrics_from_confusion(confusion: torch.Tensor) -> dict:
    confusion = confusion.to(torch.float64)
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError("Confusion matrix must be square")
    tp = confusion.diag()
    fp = confusion.sum(0) - tp
    fn = confusion.sum(1) - tp
    per_class = {}
    for class_id in range(confusion.shape[0]):
        denominator_dice = 2 * tp[class_id] + fp[class_id] + fn[class_id]
        denominator_iou = tp[class_id] + fp[class_id] + fn[class_id]
        # Empty target and prediction yields 1 for overlap. Sensitivity is undefined if
        # the target has no positives and is represented as None / excluded from macro.
        dice = 1.0 if denominator_dice == 0 else float((2 * tp[class_id] / denominator_dice).item())
        iou = 1.0 if denominator_iou == 0 else float((tp[class_id] / denominator_iou).item())
        target_positive = tp[class_id] + fn[class_id]
        sensitivity = None if target_positive == 0 else float((tp[class_id] / target_positive).item())
        specificity_denominator = tp[class_id] + fp[class_id]
        precision = None if specificity_denominator == 0 else float((tp[class_id] / specificity_denominator).item())
        per_class[CLASS_NAMES.get(class_id, str(class_id))] = {
            "dice": dice, "iou": iou, "sensitivity": sensitivity, "precision": precision,
            "tp": int(tp[class_id].item()), "fp": int(fp[class_id].item()), "fn": int(fn[class_id].item()),
        }
    foreground = [per_class[CLASS_NAMES[i]] for i in range(1, min(4, confusion.shape[0]))]
    macro = {}
    for metric in ("dice", "iou", "sensitivity", "precision"):
        values = [entry[metric] for entry in foreground if entry[metric] is not None]
        macro[metric] = sum(values) / len(values) if values else None
    return {"per_class": per_class, "macro_foreground": macro}


def segmentation_metrics(prediction: torch.Tensor, target: torch.Tensor, num_classes: int = 4) -> dict:
    return metrics_from_confusion(confusion_counts(prediction, target, num_classes))
