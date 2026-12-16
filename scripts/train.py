#!/usr/bin/env python3
"""Train U-Net using only the saved training/validation patient split."""

import argparse
import json
import logging
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cardiac_mri_seg.data.dataset import ACDCSliceDataset
from cardiac_mri_seg.data.splits import load_patient_split
from cardiac_mri_seg.models.unet import UNet2D
from cardiac_mri_seg.training.engine import evaluate_model, fit, resolve_device, seed_everything
from cardiac_mri_seg.training.losses import DiceCrossEntropyLoss


def _save_training_curves(history, destination: Path):
    epochs = [row["epoch"] for row in history]
    losses = [row["validation"]["loss"] for row in history]
    dice = [row["validation"]["metrics"]["macro_foreground_patient_mean"]["dice"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Training")
    axes[0].plot(epochs, losses, label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Dice + cross-entropy loss", title="Training and validation loss")
    axes[0].legend(frameon=False)
    axes[1].plot(epochs, dice, color="#1769aa", marker="o", markersize=3)
    axes[1].set(xlabel="Epoch", ylabel="Patient-mean macro Dice", ylim=(0, 1), title="Validation foreground Dice")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.savefig(destination, dpi=220)
    plt.close(fig)


def _save_validation_overlay(checkpoint_path: Path, manifest_path: Path, patient_ids: list[str], config: dict, destination: Path):
    dataset = ACDCSliceDataset(manifest_path, patient_ids, augment=False, seed=config["seed"])
    candidates = []
    for index, (_, slice_index, patient_id) in enumerate(dataset.samples):
        item = dataset[index]
        area = int((item["label"] > 0).sum())
        if area:
            candidates.append((area, index, patient_id, slice_index, item))
    if not candidates:
        raise RuntimeError("No annotated foreground was found in validation samples")
    _, _, patient_id, slice_index, item = max(candidates, key=lambda entry: entry[0])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = UNet2D(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        prediction = model(item["image"].unsqueeze(0)).argmax(dim=1)[0].numpy()
    image, target = item["image"][0].numpy(), item["label"].numpy()
    colors = np.array([[0, 0, 0], [0.1, 0.7, 1.0], [1.0, 0.75, 0.1], [0.9, 0.1, 0.2]])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    axes[0].imshow(image, cmap="gray"); axes[0].set_title(f"Validation MRI\n{patient_id}, slice {slice_index}")
    axes[1].imshow(image, cmap="gray"); axes[1].imshow(colors[target], alpha=(target > 0) * 0.55); axes[1].set_title("Ground truth")
    axes[2].imshow(image, cmap="gray"); axes[2].imshow(colors[prediction], alpha=(prediction > 0) * 0.55); axes[2].set_title("Best-checkpoint prediction")
    for ax in axes:
        ax.axis("off")
    fig.savefig(destination, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/training.json"))
    parser.add_argument("--split", type=Path, default=Path("configs/patient_split.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed_acdc/manifest.csv"))
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    split = load_patient_split(args.split)
    train_ids, val_ids = split["train_patient_ids"], split["validation_patient_ids"]
    expected = {f"patient{i:03d}" for i in range(1, 101)}
    if (len(train_ids) != 80 or len(val_ids) != 20 or set(train_ids) & set(val_ids)
            or set(train_ids) | set(val_ids) != expected
            or split.get("official_testing_patient_ids_used") != []):
        raise ValueError("Saved split does not match the approved 80/20 patient-only training protocol")

    run_dir = args.run_dir or Path("artifacts/runs") / datetime.now(timezone.utc).strftime("acdc_unet_%Y%m%dT%H%M%SZ")
    run_dir = run_dir.resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory already contains files; refusing to overwrite: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    config = dict(config)
    config["checkpoint_dir"] = str(run_dir / "checkpoints")
    config["log_path"] = str(run_dir / "logs" / "training.jsonl")
    config["history_path"] = str(run_dir / "history.json")
    config["early_stopping_patience"] = int(config.get("early_stopping_patience", 6))
    config["monitor"] = "macro_foreground_patient_mean.dice (maximize)"
    config["run_started_utc"] = datetime.now(timezone.utc).isoformat()
    config["patient_counts"] = {"training": len(train_ids), "validation": len(val_ids), "official_testing_used": 0}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    # This training pipeline accepts only the preprocessed official training cohort.
    train_data = ACDCSliceDataset(args.manifest, train_ids, augment=config["augmentation"], seed=config["seed"])
    validation_data = ACDCSliceDataset(args.manifest, val_ids, augment=False, seed=config["seed"])
    loader_args = {
        "batch_size": int(config["batch_size"]), "num_workers": int(config["num_workers"]),
        "pin_memory": bool(config["data_loader"]["pin_memory"]),
        "persistent_workers": bool(config["data_loader"]["persistent_workers"]),
        "drop_last": bool(config["data_loader"]["drop_last"]),
    }
    generator = torch.Generator().manual_seed(int(config["seed"]))
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_args)
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_args)
    seed_everything(int(config["seed"]))
    model = UNet2D(**config["model"])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    preprocess_config = json.loads(Path(config["preprocessing_config"]).read_text())
    if config.get("device", "auto") == "auto":
        config["device"] = "mps" if torch.backends.mps.is_available() else "cpu"
    metadata = {
        "preprocessing_config": preprocess_config,
        "preprocessing_config_path": config["preprocessing_config"],
        "split_path": str(args.split.resolve()), "manifest_path": str(args.manifest.resolve()),
        "official_testing_accessed": False, "host": platform.platform(), "device": config["device"],
        "resource_benchmark": config.get("resource_benchmark", {}),
    }
    started = time.perf_counter()
    history = []
    try:
        history = fit(model, train_loader, validation_loader, config,
                      checkpoint_dir=Path(config["checkpoint_dir"]), log_path=Path(config["log_path"]),
                      split=split, run_metadata=metadata, history_path=Path(config["history_path"]))
        duration = time.perf_counter() - started
        if not history:
            raise RuntimeError("Training returned no epoch history")
        checkpoint_path = Path(config["checkpoint_dir"]) / "best.pt"
        if not checkpoint_path.exists():
            raise RuntimeError("No best validation checkpoint was created")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        best_model = UNet2D(**checkpoint["model_config"])
        best_model.load_state_dict(checkpoint["model_state_dict"])
        best_model.to(resolve_device(config["device"]))
        evaluation_started = time.perf_counter()
        validation = evaluate_model(
            best_model, validation_loader,
            DiceCrossEntropyLoss(float(config.get("dice_weight", 1.0)), float(config.get("cross_entropy_weight", 1.0))),
            resolve_device(config["device"]),
        )
        post_training_validation_seconds = time.perf_counter() - evaluation_started
        (run_dir / "validation_metrics.json").write_text(json.dumps({
            "evaluation_cohort": "validation only (20 patients from official training cohort)",
            "checkpoint_epoch": checkpoint["epoch"], "selection_metric": checkpoint["checkpoint_selection_metric"],
            "results": validation,
        }, indent=2, allow_nan=False) + "\n")
        _save_training_curves(history, run_dir / "training_curves.png")
        _save_validation_overlay(checkpoint_path, args.manifest, val_ids, config, run_dir / "validation_visualization.png")
        summary = {
            "status": "completed", "duration_seconds": duration, "epochs_completed": len(history),
            "best_epoch": checkpoint["epoch"], "best_validation_macro_foreground_dice":
                validation["metrics"]["macro_foreground_patient_mean"]["dice"],
            "early_stopped": len(history) < int(config["epochs"]),
            "post_training_validation_seconds": post_training_validation_seconds,
            "max_process_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "mps_driver_allocated_bytes_at_end": int(torch.mps.driver_allocated_memory()) if torch.backends.mps.is_available() else None,
            "training_patients": len(train_ids), "validation_patients": len(val_ids),
            "official_testing_patients_accessed": 0, "run_directory": str(run_dir),
        }
        (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        logging.info("training complete: %s", json.dumps(summary))
    except Exception as error:
        summary = {"status": "failed", "error": repr(error), "duration_seconds": time.perf_counter() - started,
                   "epochs_recorded": len(history),
                   "latest_checkpoint_exists": (Path(config["checkpoint_dir"]) / "latest.pt").exists(),
                   "run_directory": str(run_dir)}
        (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
