#!/usr/bin/env python3
"""Exercise preprocessing, patient split, Dataset, U-Net, loss, validation and checkpoint on synthetic NIfTI data."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cardiac_mri_seg.data.dataset import ACDCSliceDataset
from cardiac_mri_seg.data.preprocess import prepare_training_data
from cardiac_mri_seg.data.splits import make_patient_split, save_patient_split
from cardiac_mri_seg.models.unet import UNet2D
from cardiac_mri_seg.training.engine import fit, seed_everything


def main():
    with tempfile.TemporaryDirectory(prefix="acdc_synthetic_smoke_") as temp:
        root = Path(temp)
        training_root = root / "training"
        rng = np.random.default_rng(31)
        affine = np.diag([1.0, 1.0, 2.0, 1.0])
        for patient_number in range(1, 5):
            patient_id = f"patient{patient_number:03}"
            patient_dir = training_root / patient_id
            patient_dir.mkdir(parents=True)
            (patient_dir / "Info.cfg").write_text("Group: NOR\nED: 1\nES: 2\nNbFrame: 2\n")
            for frame in (1, 2):
                image = rng.uniform(0.2, 1.0, size=(24, 24, 2)).astype(np.float32)
                image[:3] = 0
                label = np.zeros((24, 24, 2), dtype=np.uint8)
                label[3:8, 3:8, :] = 1
                label[8:13, 3:8, :] = 2
                label[13:18, 3:8, :] = 3
                stem = f"{patient_id}_frame{frame:02d}"
                nib.save(nib.Nifti1Image(image, affine), patient_dir / f"{stem}.nii.gz")
                nib.save(nib.Nifti1Image(label, affine), patient_dir / f"{stem}_gt.nii.gz")

        processed = root / "processed"
        manifest = prepare_training_data(training_root, processed, target_spacing_mm=1.0, output_size=32)
        split = make_patient_split(training_root, validation_fraction=0.25, seed=31)
        split_path = root / "split.json"
        save_patient_split(split, split_path)
        assert set(split["train_patient_ids"]).isdisjoint(split["validation_patient_ids"])
        train_ds = ACDCSliceDataset(manifest, split["train_patient_ids"], augment=False)
        val_ds = ACDCSliceDataset(manifest, split["validation_patient_ids"], augment=False)
        train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(31))
        val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)
        seed_everything(31)
        model = UNet2D(in_channels=1, num_classes=4, base_channels=4, depth=2)
        config = {
            "seed": 31, "device": "cpu", "epochs": 1, "learning_rate": 0.001, "weight_decay": 0.0,
            "dice_weight": 1.0, "cross_entropy_weight": 1.0,
        }
        history = fit(model, train_loader, val_loader, config,
                      checkpoint_dir=root / "checkpoints", log_path=root / "smoke.jsonl", split=split)
        checkpoint = torch.load(root / "checkpoints/best.pt", map_location="cpu", weights_only=False)
        assert len(history) == 1
        assert checkpoint["epoch"] == 1
        assert checkpoint["split"]["official_testing_patient_ids_used"] == []
        assert checkpoint["validation"]["patients_evaluated"] == split["validation_patient_ids"]
        print("Synthetic preprocessing + patient split + dataset + U-Net + loss + validation + checkpoint: PASSED")
        print("No real ACDC patients were read by this smoke test; no model metrics are reported as research results.")


if __name__ == "__main__":
    main()
