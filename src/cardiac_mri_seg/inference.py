"""Low-memory upload preprocessing and slice-wise inference for 3D NIfTI MRI."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

from cardiac_mri_seg.models.unet import UNet2D

if TYPE_CHECKING:
    import nibabel as nib

CLASS_NAMES = {0: "Background", 1: "Right Ventricle (RV)", 2: "Myocardium (MYO)", 3: "Left Ventricle (LV)"}
CLASS_COLORS = {1: "#35B8E8", 2: "#F2B84B", 3: "#F06474"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SANITIZED_CHECKPOINT = PROJECT_ROOT / "artifacts/model_serving/phase4_unet/model.safetensors"
ORIGINAL_CHECKPOINT = PROJECT_ROOT / "artifacts/runs/acdc_unet_phase4_20261214/checkpoints/best.pt"
DEFAULT_CHECKPOINT = SANITIZED_CHECKPOINT if SANITIZED_CHECKPOINT.is_file() else ORIGINAL_CHECKPOINT
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
MAX_INPUT_VOXELS = 64_000_000
MAX_SLICES = 512
PUBLIC_MODEL_REPO_ID = "palwisha-exe/cardiac-mri-segmentation"
PUBLIC_MODEL_SHA256 = "6983d97a34cabe07d661ca81c5f7c3083d21b0207ab99a802240c0cc3b839b29"
PUBLIC_MANIFEST_SHA256 = "d4cd903775d77b3781090a44881b4962303f328df00f0acee376c36904e67fdb"


@dataclass
class PreparedMRIVolume:
    """Model input plus the original canonical MRI grid needed for display."""

    model_slices: np.ndarray  # (slice, height, width), float32, normalized as in training
    canonical_volume: np.ndarray  # original MRI intensities, canonical RAS (x, y, z)
    canonical_affine: np.ndarray
    metadata: dict


def choose_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _load_safetensors_bundle(checkpoint_path: Path, manifest_path: Path | None = None) -> tuple[UNet2D, dict]:
    """Load model tensors and public-safe aggregate metadata from a sidecar manifest."""
    manifest_path = Path(manifest_path) if manifest_path else checkpoint_path.with_name("manifest.json")
    if not checkpoint_path.is_file():
        raise FileNotFoundError("Configured model artifact is missing. Set CARDIAC_MRI_CHECKPOINT to a local artifact path.")
    if not manifest_path.is_file():
        raise ValueError("Safetensors model artifact requires an adjacent manifest.json.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Model artifact or manifest could not be read.") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Model manifest must be a JSON object.")
    expected_hash = manifest.get("artifact", {}).get("sha256")
    if not isinstance(expected_hash, str) or actual_hash != expected_hash:
        raise ValueError("Model artifact SHA-256 does not match its manifest.")
    config = manifest.get("model", {}).get("configuration")
    if not isinstance(config, dict) or set(config) != {"in_channels", "num_classes", "base_channels", "depth"}:
        raise ValueError("Manifest is missing the required U-Net architecture configuration.")
    try:
        model = UNet2D(**{name: int(value) for name, value in config.items()})
        state_dict = load_file(str(checkpoint_path), device="cpu")
        model.load_state_dict(state_dict, strict=True)
    except (OSError, RuntimeError, TypeError, ValueError, SafetensorError) as exc:
        raise ValueError("Safetensors tensors do not strictly match the configured U-Net architecture.") from exc

    validation = manifest.get("validation_only_results", {})
    if not isinstance(validation, dict):
        raise ValueError("Manifest validation summary has an invalid structure.")
    class_metrics = validation.get("patient_mean_per_class", {})
    macro_metrics = validation.get("macro_foreground_patient_mean", {})
    if not isinstance(class_metrics, dict) or set(class_metrics) != {"RV", "MYO", "LV"}:
        raise ValueError("Manifest is missing the three validation class summaries.")
    if not isinstance(macro_metrics, dict) or "dice" not in macro_metrics:
        raise ValueError("Manifest is missing the macro foreground validation summary.")
    checkpoint = {
        "epoch": manifest.get("source", {}).get("selected_epoch"),
        "validation": {"metrics": {
            "per_class_patient_mean": class_metrics,
            "macro_foreground_patient_mean": macro_metrics,
        }},
        "artifact_format": "safetensors",
        # Deliberately omit the patient split, training configuration, and seed.
    }
    return model, checkpoint


def load_public_model(device: torch.device | None = None) -> tuple[UNet2D, dict, torch.device]:
    """Load only the sanitized public Safetensors artifact and its manifest.

    By default, files are downloaded anonymously from the public Hugging Face
    model repository and cached by huggingface_hub. For local development,
    CARDIAC_MRI_MODEL_DIR may point to a directory containing only the matching
    model.safetensors and manifest.json files. This function never loads a .pt.
    """
    local_dir = os.environ.get("CARDIAC_MRI_MODEL_DIR")
    if local_dir:
        directory = Path(local_dir).expanduser()
        weights_path = directory / "model.safetensors"
        manifest_path = directory / "manifest.json"
        if not weights_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError("Local Safetensors package is incomplete; expected model.safetensors and manifest.json.")
    else:
        try:
            manifest_path = Path(hf_hub_download(
                repo_id=PUBLIC_MODEL_REPO_ID,
                filename="manifest.json",
                repo_type="model",
                token=False,
            ))
            weights_path = Path(hf_hub_download(
                repo_id=PUBLIC_MODEL_REPO_ID,
                filename="model.safetensors",
                repo_type="model",
                token=False,
            ))
        except Exception as exc:
            raise RuntimeError("Public model package could not be downloaded. The synthetic demo remains available.") from exc
    # Pin both public files so a changed manifest cannot silently replace the
    # displayed validation claims or architecture, and a changed weight file
    # cannot be accepted just because a matching hash was written into it.
    if hashlib.sha256(weights_path.read_bytes()).hexdigest() != PUBLIC_MODEL_SHA256:
        raise ValueError("Public model artifact does not match the reviewed SHA-256.")
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != PUBLIC_MANIFEST_SHA256:
        raise ValueError("Public model manifest does not match the reviewed SHA-256.")
    model, metadata = _load_safetensors_bundle(weights_path, manifest_path)
    device = device or choose_device()
    model.to(device)
    model.eval()
    return model, metadata, device


def load_best_model(checkpoint_path: Path | None = None, device: torch.device | None = None):
    """Load the configured Phase 4 model artifact; never starts or resumes training.

    CARDIAC_MRI_CHECKPOINT may select a local .safetensors or legacy .pt file.
    Safetensors loading requires its adjacent manifest and does not read training
    metadata, optimizer state, or patient-level split records.
    """
    configured_path = checkpoint_path or os.environ.get("CARDIAC_MRI_CHECKPOINT") or DEFAULT_CHECKPOINT
    checkpoint_path = Path(configured_path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Configured Phase 4 model artifact is missing. Set CARDIAC_MRI_CHECKPOINT to a local .safetensors "
            "artifact or restore the local best checkpoint; the application does not train a replacement model."
        )
    if checkpoint_path.suffix.lower() == ".safetensors":
        model, checkpoint = _load_safetensors_bundle(checkpoint_path)
        device = device or choose_device()
        model.to(device)
        model.eval()
        return model, checkpoint, device
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required = {"model_state_dict", "model_config", "validation", "split", "epoch"}
    if not isinstance(checkpoint, dict) or not required <= checkpoint.keys():
        raise ValueError("Checkpoint is incomplete or is not a Cardiac MRI Segmentation training checkpoint")
    split = checkpoint["split"]
    if (len(split.get("train_patient_ids", [])) != 80 or len(split.get("validation_patient_ids", [])) != 20
            or split.get("official_testing_patient_ids_used") != []):
        raise ValueError("Checkpoint split metadata does not match the approved 80/20 training-only split")
    model = UNet2D(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    device = device or choose_device()
    model.to(device)
    model.eval()
    return model, checkpoint, device


def preprocess_nifti_image(image_obj: nib.spatialimages.SpatialImage, source_name: str = "uploaded MRI") -> PreparedMRIVolume:
    """Apply the Phase 3 1.4 mm/RAS/384/p1-p99 preprocessing to an MRI only."""
    import nibabel as nib
    from scipy.ndimage import zoom

    if len(image_obj.shape) != 3:
        raise ValueError(f"Expected one 3D MRI volume; received shape {image_obj.shape}. 4D cine and 2D files are unsupported.")
    if int(np.prod(image_obj.shape)) > MAX_INPUT_VOXELS:
        raise ValueError(f"Input contains more than {MAX_INPUT_VOXELS:,} voxels and exceeds the safe memory limit.")
    affine = np.asarray(image_obj.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError("NIfTI has missing, non-finite, or singular spatial geometry.")
    spatial_units, _ = image_obj.header.get_xyzt_units()
    if spatial_units != "mm":
        raise ValueError(f"NIfTI spatial units must be declared as millimeters (mm); found {spatial_units!r}.")

    canonical = nib.as_closest_canonical(image_obj)
    canonical_volume = np.asarray(canonical.dataobj, dtype=np.float32)
    if not np.isfinite(canonical_volume).all():
        raise ValueError("MRI contains NaN or infinite voxels; correct the source volume before uploading.")
    if not np.any(canonical_volume != 0):
        raise ValueError("MRI contains no nonzero voxels.")
    if canonical.shape[2] > MAX_SLICES:
        raise ValueError(f"MRI has {canonical.shape[2]} slices; the safe limit is {MAX_SLICES}.")

    # Match src/cardiac_mri_seg/data/preprocess.py: zoom only in canonical in-plane
    # axes, keep through-plane sampling, linear interpolation and 384 zero canvas.
    target_spacing_mm, output_size = 1.4, 384
    spacing = nib.affines.voxel_sizes(canonical.affine)[:3]
    factors = (float(spacing[0]) / target_spacing_mm, float(spacing[1]) / target_spacing_mm, 1.0)
    resampled = zoom(canonical_volume, factors, order=1, mode="constant", cval=0.0, prefilter=False).astype(np.float32)
    resampled_shape = resampled.shape
    if resampled.shape[0] > output_size or resampled.shape[1] > output_size:
        raise ValueError(
            f"MRI resamples to {resampled.shape[:2]}, larger than the model's {output_size}×{output_size} canvas. "
            "No cropping was performed; use a supported field of view."
        )
    start0, start1 = (output_size - resampled.shape[0]) // 2, (output_size - resampled.shape[1]) // 2
    canvas = np.zeros((output_size, output_size, resampled.shape[2]), dtype=np.float32)
    canvas[start0:start0 + resampled.shape[0], start1:start1 + resampled.shape[1], :] = resampled
    foreground = canvas[np.isfinite(canvas) & (canvas != 0)]
    if foreground.size == 0:
        raise ValueError("MRI has no finite foreground intensities after canonicalization.")
    low, high = np.percentile(foreground, [1.0, 99.0]).astype(float)
    if high <= low:
        raise ValueError("MRI has a degenerate intensity range and cannot be normalized safely.")
    normalized = np.clip((canvas - low) / (high - low), 0.0, 1.0).astype(np.float32)
    normalized[~np.isfinite(normalized)] = 0.0
    model_slices = np.transpose(normalized, (2, 1, 0)).copy()

    step_i = (canonical.shape[0] - 1) / (resampled_shape[0] - 1) if resampled_shape[0] > 1 else 1.0
    step_j = (canonical.shape[1] - 1) / (resampled_shape[1] - 1) if resampled_shape[1] > 1 else 1.0
    padding_transform = np.eye(4)
    padding_transform[0, 0], padding_transform[1, 1] = step_i, step_j
    padding_transform[0, 3], padding_transform[1, 3] = -start0 * step_i, -start1 * step_j
    processed_affine = np.asarray(canonical.affine) @ padding_transform
    unpadded_affine = processed_affine @ np.array([
        [1, 0, 0, start0], [0, 1, 0, start1], [0, 0, 1, 0], [0, 0, 0, 1]
    ], dtype=np.float64)
    metadata = {
        "source_name": Path(source_name).name,
        "original_shape": list(image_obj.shape),
        "canonical_shape": list(canonical.shape),
        "canonical_orientation": "RAS",
        "canonical_affine": np.asarray(canonical.affine).round(8).tolist(),
        "original_spacing_mm": [float(v) for v in spacing],
        "target_inplane_spacing_mm": target_spacing_mm,
        "output_size": output_size,
        "resampled_shape": list(resampled_shape),
        "center_pad_before_xy": [start0, start1],
        "normalization": "foreground p1-p99 scaled to [0,1]; zero background retained",
        "processed_volume_affine": processed_affine.round(8).tolist(),
        "unpadded_resampled_affine": unpadded_affine.round(8).tolist(),
    }
    return PreparedMRIVolume(model_slices, canonical_volume, np.asarray(canonical.affine), metadata)


def prepare_uploaded_nifti(contents: bytes, filename: str) -> PreparedMRIVolume:
    """Validate and prepare one user-supplied .nii or .nii.gz without retaining it."""
    import nibabel as nib

    name = Path(filename).name
    if not (name.lower().endswith(".nii") or name.lower().endswith(".nii.gz")):
        raise ValueError("Unsupported format. Upload one NIfTI MRI file ending in .nii or .nii.gz.")
    if not contents:
        raise ValueError("The uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB safety limit.")
    suffix = ".nii.gz" if name.lower().endswith(".nii.gz") else ".nii"
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix) as temporary:
            temporary.write(contents)
            temporary.flush()
            image_obj = nib.load(temporary.name)
            return preprocess_nifti_image(image_obj, source_name=name)
    except (OSError, nib.filebasedimages.ImageFileError, EOFError) as exc:
        raise ValueError(f"Could not read this NIfTI file: {exc}") from exc


def predict_slices(model: torch.nn.Module, model_slices: np.ndarray, device: torch.device) -> np.ndarray:
    """Predict one slice at a time to keep peak memory low on 8 GB Macs."""
    if model_slices.ndim != 3 or model_slices.shape[1:] != (384, 384):
        raise ValueError(f"Expected (slices, 384, 384) model input; got {model_slices.shape}")
    predictions = np.empty(model_slices.shape, dtype=np.uint8)
    model.eval()
    with torch.inference_mode():
        for index, image_slice in enumerate(model_slices):
            tensor = torch.from_numpy(np.ascontiguousarray(image_slice[None, None], dtype=np.float32)).to(device)
            logits = model(tensor)
            if logits.ndim != 4 or logits.shape[1] != 4:
                raise RuntimeError(f"Model must return four-class BCHW logits, received {tuple(logits.shape)}")
            predictions[index] = logits.argmax(dim=1)[0].to("cpu", dtype=torch.uint8).numpy()
            del tensor, logits
    if device.type == "mps":
        torch.mps.synchronize()
    return predictions


def restore_prediction_to_canonical(predicted_slices: np.ndarray, metadata: dict) -> np.ndarray:
    """Unpad and nearest-neighbour resample labels onto the original canonical MRI grid."""
    import nibabel as nib
    from nibabel.processing import resample_from_to

    if predicted_slices.ndim != 3 or predicted_slices.shape[1:] != (384, 384):
        raise ValueError("Prediction slices must have shape (slices, 384, 384)")
    canvas_volume = np.transpose(predicted_slices, (2, 1, 0)).astype(np.uint8, copy=False)
    start0, start1 = metadata["center_pad_before_xy"]
    shape = metadata["resampled_shape"]
    unpadded = canvas_volume[start0:start0 + shape[0], start1:start1 + shape[1], :]
    if list(unpadded.shape) != list(shape):
        raise ValueError("Predicted mask shape does not match recorded preprocessing geometry")
    source = nib.Nifti1Image(unpadded, np.asarray(metadata["unpadded_resampled_affine"]))
    target = (tuple(metadata["canonical_shape"]), np.asarray(metadata["canonical_affine"]))
    restored = resample_from_to(source, target, order=0, mode="constant", cval=0)
    mask = np.asarray(restored.dataobj, dtype=np.uint8)
    if not set(np.unique(mask).tolist()) <= {0, 1, 2, 3}:
        raise RuntimeError("Restored model mask contains an invalid class ID")
    return mask


def segmentation_measurements(mask: np.ndarray, affine: np.ndarray, slice_index: int) -> dict:
    """Voxel-count-derived predicted class areas and volumes in physical units."""
    affine = np.asarray(affine, dtype=np.float64)
    if mask.ndim != 3 or affine.shape != (4, 4):
        raise ValueError("Expected a 3D mask and 4×4 affine")
    if not 0 <= int(slice_index) < mask.shape[2]:
        raise ValueError("Slice index is outside the mask volume")
    pixel_area_mm2 = float(np.linalg.norm(np.cross(affine[:3, 0], affine[:3, 1])))
    voxel_volume_mm3 = float(abs(np.linalg.det(affine[:3, :3])))
    results = {}
    for class_id in (1, 2, 3):
        slice_pixels = int(np.count_nonzero(mask[:, :, slice_index] == class_id))
        total_voxels = int(np.count_nonzero(mask == class_id))
        results[class_id] = {
            "slice_pixels": slice_pixels,
            "slice_area_mm2": slice_pixels * pixel_area_mm2,
            "volume_voxels": total_voxels,
            "volume_ml": total_voxels * voxel_volume_mm3 / 1000.0,
        }
    return results
