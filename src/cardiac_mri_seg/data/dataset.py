"""Slice-level PyTorch dataset for the prepared ACDC training/validation split."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import affine_transform
from torch.utils.data import Dataset


class ACDCSliceDataset(Dataset):
    def __init__(self, manifest_path: Path, patient_ids: list[str], augment: bool | dict = False, seed: int = 1337):
        self.manifest_path = Path(manifest_path).resolve()
        self.root = self.manifest_path.parent
        allowed = set(patient_ids)
        if not allowed or any(
            not p.startswith("patient") or not p.removeprefix("patient").isdigit()
            or not 1 <= int(p.removeprefix("patient")) <= 100 for p in allowed
        ):
            raise ValueError("A non-empty list of IDs from the ACDC training cohort (patient001–patient100) is required")
        with self.manifest_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if any(row["cohort"] != "training" for row in rows):
            raise ValueError("Processed manifest contains a non-training cohort")
        manifest_ids = {row["patient_id"] for row in rows}
        if not allowed <= manifest_ids:
            raise ValueError(f"Patient IDs absent from training manifest: {sorted(allowed - manifest_ids)}")
        self.samples = []
        for row in rows:
            if row["patient_id"] in allowed:
                path = Path(row["processed_path"])
                if not path.is_absolute():
                    path = (self.root / path).resolve()
                if not path.is_file():
                    raise FileNotFoundError(path)
                # One frame cache is opened once; slices remain lazy until requested.
                with np.load(path, allow_pickle=False) as data:
                    n_slices = int(data["image"].shape[0])
                self.samples.extend((path, slice_index, row["patient_id"]) for slice_index in range(n_slices))
        self.augmentation = augment if isinstance(augment, dict) else ({"enabled": augment} if augment else {})
        self.seed = seed
        self._cache_path = None
        self._cache_image = None
        self._cache_label = None

    def __len__(self):
        return len(self.samples)

    def _augment(self, image: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        angle = random.uniform(-float(self.augmentation.get("rotation_degrees", 10)),
                                float(self.augmentation.get("rotation_degrees", 10)))
        scale_low, scale_high = self.augmentation.get("scale_range", [0.95, 1.05])
        scale = random.uniform(float(scale_low), float(scale_high))
        radians = np.deg2rad(angle)
        matrix = scale * np.array([[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]])
        center = (np.asarray(image.shape, dtype=np.float64) - 1) / 2
        offset = center - matrix @ center
        image = affine_transform(image, matrix, offset, order=1, mode="constant", cval=0.0, prefilter=False)
        label = affine_transform(label, matrix, offset, order=0, mode="constant", cval=0, prefilter=False)
        if random.random() < float(self.augmentation.get("horizontal_flip_probability", 0.5)):
            image = np.flip(image, axis=0)
            label = np.flip(label, axis=0)
        if random.random() < float(self.augmentation.get("vertical_flip_probability", 0.5)):
            image = np.flip(image, axis=1)
            label = np.flip(label, axis=1)
        intensity_low, intensity_high = self.augmentation.get("intensity_scale_range", [0.9, 1.1])
        shift_low, shift_high = self.augmentation.get("intensity_shift_range", [-0.05, 0.05])
        foreground = image != 0
        image[foreground] = np.clip(
            image[foreground] * random.uniform(float(intensity_low), float(intensity_high))
            + random.uniform(float(shift_low), float(shift_high)), 0, 1
        )
        return image.copy(), label.copy()

    def __getitem__(self, index):
        path, slice_index, patient_id = self.samples[index]
        if path != self._cache_path:
            with np.load(path, allow_pickle=False) as data:
                self._cache_image = data["image"]
                self._cache_label = data["label"]
            self._cache_path = path
        image = self._cache_image[slice_index].astype(np.float32)
        label = self._cache_label[slice_index].astype(np.int64)
        if self.augmentation.get("enabled", False):
            image, label = self._augment(image, label)
        return {
            "image": torch.from_numpy(image[None]),
            "label": torch.from_numpy(label),
            "patient_id": patient_id,
        }
