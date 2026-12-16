#!/usr/bin/env python3
"""Recompute patient-wise validation metrics for a saved best checkpoint only."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cardiac_mri_seg.data.dataset import ACDCSliceDataset
from cardiac_mri_seg.data.splits import load_patient_split
from cardiac_mri_seg.models.unet import UNet2D
from cardiac_mri_seg.training.engine import evaluate_model, resolve_device
from cardiac_mri_seg.training.losses import DiceCrossEntropyLoss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--split", type=Path, default=Path("configs/patient_split.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed_acdc/manifest.csv"))
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    output = run_dir / "validation_metrics_patientwise.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing validation report: {output}")
    config = json.loads((run_dir / "config.json").read_text())
    split = load_patient_split(args.split)
    train_ids, val_ids = set(split["train_patient_ids"]), set(split["validation_patient_ids"])
    if len(train_ids) != 80 or len(val_ids) != 20 or train_ids & val_ids or split.get("official_testing_patient_ids_used") != []:
        raise ValueError("Invalid split: expected disjoint training-derived 80/20 patients and zero official test IDs")
    data = ACDCSliceDataset(args.manifest, sorted(val_ids), augment=False, seed=int(config["seed"]))
    loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=0)
    checkpoint = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    model = UNet2D(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    device = resolve_device(config["device"])
    model.to(device)
    result = evaluate_model(model, loader, DiceCrossEntropyLoss(
        float(config.get("dice_weight", 1.0)), float(config.get("cross_entropy_weight", 1.0))), device)
    report = {
        "evaluation_cohort": "20 validation patients from the official ACDC training cohort",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "selection_metric": checkpoint["checkpoint_selection_metric"],
        "training_patient_count": len(train_ids), "validation_patient_count": len(val_ids),
        "official_testing_patients_accessed": 0,
        "metrics": result["metrics"], "patients_evaluated": result["patients_evaluated"],
        "per_patient": result["per_patient"],
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"report": str(output), "checkpoint_epoch": checkpoint["epoch"],
                      "macro_foreground_patient_mean": result["metrics"]["macro_foreground_patient_mean"]}, indent=2))


if __name__ == "__main__":
    main()
