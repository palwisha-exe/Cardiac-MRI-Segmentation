"""Canonicalize and resample annotated ED/ES NIfTI frames into 2D slice caches."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

from .splits import read_info

LABEL_IDS = {0, 1, 2, 3}


def _fit_canvas(volume: np.ndarray, size: int, is_label: bool) -> tuple[np.ndarray, tuple[int, int]]:
    if volume.shape[0] > size or volume.shape[1] > size:
        raise ValueError(
            f"Resampled in-plane shape {volume.shape[:2]} exceeds configured canvas {size}; "
            "increase output_size rather than silently cropping anatomy"
        )
    output_shape = (size, size, volume.shape[2])
    out = np.zeros(output_shape, dtype=np.uint8 if is_label else np.float32)
    start0 = (size - volume.shape[0]) // 2
    start1 = (size - volume.shape[1]) // 2
    out[start0:start0 + volume.shape[0], start1:start1 + volume.shape[1], :] = volume
    return out, (start0, start1)


def preprocess_pair(
    image_path: Path,
    label_path: Path,
    *,
    target_spacing_mm: float = 1.4,
    output_size: int = 384,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return normalized image and integer label volumes in canonical RAS orientation.

    In-plane voxels are resampled with linear interpolation for MR and nearest-neighbour
    for labels. Through-plane spacing is retained. The full field of view must fit the
    requested canvas; this function refuses any operation that would crop it.
    """
    if target_spacing_mm <= 0 or output_size <= 0:
        raise ValueError("target_spacing_mm and output_size must be positive")
    image_obj, label_obj = nib.load(str(image_path)), nib.load(str(label_path))
    if image_obj.shape != label_obj.shape:
        raise ValueError(f"Image/mask shape mismatch: {image_obj.shape} vs {label_obj.shape}")
    if not np.allclose(image_obj.affine, label_obj.affine, atol=1e-4):
        raise ValueError("Image and mask affine matrices differ")
    if len(image_obj.shape) != 3:
        raise ValueError(f"Expected a 3D annotated frame, got shape {image_obj.shape}")

    source_shape = list(image_obj.shape)
    source_affine = np.asarray(image_obj.affine).round(8).tolist()

    image_obj = nib.as_closest_canonical(image_obj)
    label_obj = nib.as_closest_canonical(label_obj)
    if image_obj.shape != label_obj.shape or not np.allclose(image_obj.affine, label_obj.affine, atol=1e-4):
        raise ValueError("Canonical image/mask geometry mismatch")
    image = np.asarray(image_obj.dataobj, dtype=np.float32)
    raw_label = np.asarray(label_obj.dataobj)
    rounded = np.rint(raw_label)
    if not np.allclose(raw_label, rounded, atol=1e-4):
        raise ValueError("Segmentation contains non-integer label values")
    labels = rounded.astype(np.uint8)
    unknown = set(np.unique(labels).tolist()) - LABEL_IDS
    if unknown:
        raise ValueError(f"Unexpected ACDC label IDs: {sorted(unknown)}")

    spacing = nib.affines.voxel_sizes(image_obj.affine)[:3]
    factors = (float(spacing[0]) / target_spacing_mm, float(spacing[1]) / target_spacing_mm, 1.0)
    image = zoom(image, factors, order=1, mode="constant", cval=0.0, prefilter=False).astype(np.float32)
    labels = zoom(labels, factors, order=0, mode="constant", cval=0, prefilter=False).astype(np.uint8)
    zoom_shape = image.shape
    # scipy.ndimage.zoom maps endpoint voxel centers onto endpoint voxel centers;
    # record the resulting effective spacing instead of claiming an exact target
    # when rounded output dimensions introduce a sub-voxel difference.
    step_i = (image_obj.shape[0] - 1) / (zoom_shape[0] - 1) if zoom_shape[0] > 1 else 1.0
    step_j = (image_obj.shape[1] - 1) / (zoom_shape[1] - 1) if zoom_shape[1] > 1 else 1.0
    image, offsets = _fit_canvas(image, output_size, is_label=False)
    labels, _ = _fit_canvas(labels, output_size, is_label=True)

    foreground = image[np.isfinite(image) & (image != 0)]
    if foreground.size == 0:
        raise ValueError(f"No nonzero finite MR voxels in {image_path}")
    low, high = np.percentile(foreground, [1.0, 99.0]).astype(float)
    if high <= low:
        raise ValueError(f"Degenerate intensity range in {image_path}")
    image = np.clip((image - low) / (high - low), 0.0, 1.0).astype(np.float32)
    image[~np.isfinite(image)] = 0.0

    # Network layout: slices, height, width. Axis 2 is superior/inferior after RAS canonicalization.
    image_slices = np.transpose(image, (2, 1, 0)).copy()
    label_slices = np.transpose(labels, (2, 1, 0)).copy()
    padding_transform = np.eye(4)
    padding_transform[0, 0] = step_i
    padding_transform[1, 1] = step_j
    padding_transform[0, 3] = -offsets[0] * step_i
    padding_transform[1, 3] = -offsets[1] * step_j
    processed_affine = np.asarray(image_obj.affine) @ padding_transform
    actual_spacing = nib.affines.voxel_sizes(processed_affine)[:3]
    metadata = {
        "source_image": str(image_path),
        "source_label": str(label_path),
        "original_shape": source_shape,
        "original_affine": source_affine,
        "canonical_shape": list(image_obj.shape),
        "canonical_orientation": "RAS",
        "canonical_affine": np.asarray(image_obj.affine).round(8).tolist(),
        "original_spacing_mm": [float(x) for x in spacing],
        "target_inplane_spacing_mm": target_spacing_mm,
        "output_spacing_mm": [float(x) for x in actual_spacing],
        "processed_volume_affine": processed_affine.round(8).tolist(),
        "array_layout": "slice, height, width (canonical axes z, y, x)",
        "output_size": output_size,
        "center_pad_before_xy": list(offsets),
        "normalization": "foreground p1-p99 scaled to [0,1]; zero background retained",
        "label_mapping": {"0": "background", "1": "RV", "2": "MYO", "3": "LV"},
    }
    return image_slices, label_slices, metadata


def prepare_training_data(
    training_root: Path,
    output_root: Path,
    *,
    target_spacing_mm: float = 1.4,
    output_size: int = 384,
    overwrite: bool = False,
) -> Path:
    """Prepare only Info.cfg ED/ES frames from the official training directory."""
    training_root, output_root = Path(training_root), Path(output_root)
    if training_root.name != "training":
        raise ValueError("Preprocessing accepts only the ACDC training directory")
    rows = []
    patients = sorted(p for p in training_root.glob("patient*") if p.is_dir())
    if not patients:
        raise ValueError(f"No training patient folders found under {training_root}")
    for patient_dir in patients:
        patient_id = patient_dir.name
        suffix = patient_id.removeprefix("patient")
        if not suffix.isdigit() or not 1 <= int(suffix) <= 100:
            raise ValueError(f"Patient is outside the official ACDC training cohort: {patient_id}")
        info = read_info(patient_dir / "Info.cfg")
        frames = sorted({int(info[k]) for k in ("ED", "ES")})
        for frame in frames:
            image_path = patient_dir / f"{patient_id}_frame{frame:02d}.nii.gz"
            label_path = patient_dir / f"{patient_id}_frame{frame:02d}_gt.nii.gz"
            if not image_path.is_file() or not label_path.is_file():
                raise FileNotFoundError(f"Missing annotated ED/ES pair for {patient_id}, frame {frame}")
            rel = Path(patient_id) / f"frame{frame:02d}.npz"
            output_path = output_root / rel
            if output_path.exists() and not overwrite:
                raise FileExistsError(f"Processed output already exists: {output_path}; pass overwrite=True to replace")
            images, labels, metadata = preprocess_pair(
                image_path, label_path, target_spacing_mm=target_spacing_mm, output_size=output_size
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output_path, image=images.astype(np.float16), label=labels,
                                metadata=np.asarray(json.dumps(metadata)))
            rows.append({
                "cohort": "training", "patient_id": patient_id, "group": info.get("Group", ""),
                "frame": frame, "phase": "ED" if frame == int(info["ED"]) else "ES",
                "source_image": image_path.as_posix(), "source_label": label_path.as_posix(),
                "processed_path": rel.as_posix(), "slices": int(images.shape[0]),
                "height": int(images.shape[1]), "width": int(images.shape[2]),
                "label_values": json.dumps([int(x) for x in np.unique(labels)]),
            })
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path
