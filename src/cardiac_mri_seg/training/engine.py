"""Small-batch, device-aware training and validation loop."""

from __future__ import annotations

import json
import logging
import platform
import random
import sys
import tempfile
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch
from torch.utils.data import DataLoader

from cardiac_mri_seg.metrics.segmentation import confusion_counts, metrics_from_confusion
from cardiac_mri_seg.training.losses import DiceCrossEntropyLoss

LOGGER = logging.getLogger("cardiac_mri_seg")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # MPS operations are seeded where supported; full cross-device bitwise identity
    # is not guaranteed and is documented in the methodology.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable in this PyTorch/macOS environment")
    return device


def evaluate_model(model, loader: DataLoader, criterion, device: torch.device) -> dict:
    model.eval()
    total_loss, batches = 0.0, 0
    patient_confusions: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=False)
            labels = batch["label"].to(device, non_blocking=False)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item())
            batches += 1
            predictions = logits.argmax(dim=1)
            patient_ids = batch["patient_id"]
            for index, patient_id in enumerate(patient_ids):
                cm = confusion_counts(predictions[index].cpu(), labels[index].cpu(), logits.shape[1])
                patient_confusions[patient_id] = patient_confusions.get(patient_id, torch.zeros_like(cm)) + cm
    per_patient = {pid: metrics_from_confusion(cm) for pid, cm in sorted(patient_confusions.items())}
    metric_names = ("dice", "iou", "sensitivity", "precision")
    summary = {}
    for class_name in ("RV", "MYO", "LV"):
        summary[class_name] = {}
        for metric in metric_names:
            values = [v["per_class"][class_name][metric] for v in per_patient.values() if v["per_class"][class_name][metric] is not None]
            summary[class_name][metric] = float(np.mean(values)) if values else None
    macro = {metric: float(np.mean([summary[c][metric] for c in summary if summary[c][metric] is not None]))
             if any(summary[c][metric] is not None for c in summary) else None for metric in metric_names}
    return {
        "loss": total_loss / max(batches, 1),
        "metrics": {"per_class_patient_mean": summary, "macro_foreground_patient_mean": macro},
        "patients_evaluated": list(per_patient),
        "per_patient": per_patient,
    }


def train_one_epoch(model, loader: DataLoader, optimizer, criterion, device: torch.device) -> float:
    model.train()
    total_loss, batches = 0.0, 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=False)
        labels = batch["label"].to(device, non_blocking=False)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().item())
        batches += 1
    if batches == 0:
        raise ValueError("Training loader is empty")
    return total_loss / batches


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp_path = Path(f.name)
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def fit(model, train_loader: DataLoader, validation_loader: DataLoader, config: dict,
        *, checkpoint_dir: Path, log_path: Path, split: dict, run_metadata: dict | None = None,
        history_path: Path | None = None) -> list[dict]:
    if len(train_loader) == 0 or len(validation_loader) == 0:
        raise ValueError("Training and validation loaders must both contain at least one batch")
    seed_everything(int(config["seed"]))
    device = resolve_device(config.get("device", "auto"))
    model = model.to(device)
    criterion = DiceCrossEntropyLoss(
        dice_weight=float(config.get("dice_weight", 1.0)),
        cross_entropy_weight=float(config.get("cross_entropy_weight", 1.0)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"])
    )
    checkpoint_dir, log_path = Path(checkpoint_dir), Path(log_path)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Checkpoint selection and patience use validation macro foreground Dice.
    # Validation loss remains recorded as a secondary diagnostic.
    best_validation_dice = float("-inf")
    patience = int(config.get("early_stopping_patience", config["epochs"]))
    if patience < 1:
        raise ValueError("early_stopping_patience must be >= 1")
    stale_epochs = 0
    history = []
    software = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__}
    for package in ("monai", "scipy", "matplotlib", "nibabel", "SimpleITK", "streamlit"):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            software[package] = None
    with log_path.open("a") as log_file:
        log_file.write(json.dumps({"event": "run_start", "seed": config["seed"], "device": str(device),
                                  "training_config": config, "split": split, "run_metadata": run_metadata or {},
                                  "software_versions": software}, allow_nan=False) + "\n")
        log_file.flush()
        for epoch in range(1, int(config["epochs"]) + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            validation = evaluate_model(model, validation_loader, criterion, device)
            record = {"epoch": epoch, "train_loss": train_loss, "validation": validation, "device": str(device)}
            history.append(record)
            log_file.write(json.dumps(record, allow_nan=False) + "\n")
            log_file.flush()
            LOGGER.info("epoch=%d train_loss=%.5f val_loss=%.5f val_macro_dice=%s", epoch, train_loss,
                        validation["loss"], validation["metrics"]["macro_foreground_patient_mean"]["dice"])
            payload = {
                    "epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                    "model_config": {"in_channels": model.in_channels, "num_classes": model.num_classes,
                                     "base_channels": model.base_channels, "depth": model.depth},
                    "training_config": config, "split": split, "validation": validation,
                    "run_metadata": run_metadata or {}, "software_versions": software,
                    "checkpoint_selection_metric": "macro_foreground_patient_mean.dice",
                }
            # Keep a recoverable state even if a later epoch fails. Run directories
            # are unique, so this cannot replace an earlier experiment's artifact.
            _atomic_torch_save(payload, checkpoint_dir / "latest.pt")
            current_dice = validation["metrics"]["macro_foreground_patient_mean"]["dice"]
            if current_dice is not None and current_dice > best_validation_dice:
                best_validation_dice = current_dice
                stale_epochs = 0
                _atomic_torch_save(payload, checkpoint_dir / "best.pt")
            else:
                stale_epochs += 1
            if history_path is not None:
                history_target = Path(history_path)
                history_target.parent.mkdir(parents=True, exist_ok=True)
                history_target.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
            if stale_epochs >= patience:
                LOGGER.info("early stopping after %d epochs without validation Dice improvement", patience)
                break
    return history
