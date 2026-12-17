from __future__ import annotations

import hashlib
import json

import nibabel as nib
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from cardiac_mri_seg.data.preprocess import preprocess_pair
from cardiac_mri_seg.inference import (
    load_public_model,
    load_best_model,
    prepare_uploaded_nifti,
    preprocess_nifti_image,
    predict_slices,
    restore_prediction_to_canonical,
    segmentation_measurements,
)
from cardiac_mri_seg.models.unet import UNet2D


def _synthetic_nifti(shape=(48, 64, 5), spacing=(1.4, 1.4, 8.0)):
    x, y = np.indices(shape[:2])
    center_x, center_y = shape[0] / 2, shape[1] / 2
    radius = ((x - center_x) / 12) ** 2 + ((y - center_y) / 17) ** 2
    z = np.arange(shape[2])[None, None, :]
    image = np.where(radius[:, :, None] < 5, 10 + x[:, :, None] * 0.12 + y[:, :, None] * 0.07 + z * 0.2, 0).astype(np.float32)
    affine = np.diag([*spacing, 1.0])
    nii = nib.Nifti1Image(image, affine)
    nii.header.set_xyzt_units("mm")
    return nii


def test_upload_preprocessing_matches_training_pipeline(tmp_path):
    nii = _synthetic_nifti()
    image_path = tmp_path / "synthetic_mri.nii.gz"
    label_path = tmp_path / "synthetic_gt.nii.gz"
    nib.save(nii, image_path)
    label = nib.Nifti1Image(np.zeros(nii.shape, dtype=np.uint8), nii.affine)
    label.header.set_xyzt_units("mm")
    nib.save(label, label_path)

    expected_slices, _, expected_metadata = preprocess_pair(image_path, label_path)
    prepared = preprocess_nifti_image(nib.load(str(image_path)), image_path.name)
    np.testing.assert_allclose(prepared.model_slices, expected_slices, rtol=0, atol=1e-7)
    assert prepared.metadata["canonical_orientation"] == expected_metadata["canonical_orientation"] == "RAS"
    assert prepared.model_slices.shape == (5, 384, 384)


def test_preprocessing_rejects_4d_and_unknown_spatial_units():
    four_dimensional = nib.Nifti1Image(np.ones((16, 16, 4, 2), dtype=np.float32), np.eye(4))
    four_dimensional.header.set_xyzt_units("mm")
    with pytest.raises(ValueError, match="one 3D MRI volume"):
        preprocess_nifti_image(four_dimensional)

    unknown_units = _synthetic_nifti()
    unknown_units.header.set_xyzt_units("unknown")
    with pytest.raises(ValueError, match="units must be declared"):
        preprocess_nifti_image(unknown_units)


def test_upload_validation_explains_unsupported_and_empty_files():
    with pytest.raises(ValueError, match="Upload one NIfTI MRI file"):
        prepare_uploaded_nifti(b"not a NIfTI", "scan.mha")
    with pytest.raises(ValueError, match="file is empty"):
        prepare_uploaded_nifti(b"", "scan.nii.gz")


class _ClassOneModel(torch.nn.Module):
    def forward(self, x):
        zeros = torch.zeros_like(x)
        return torch.cat((zeros, zeros + 1, zeros, zeros), dim=1)


def test_slice_prediction_and_restore_preserve_native_canonical_geometry():
    nii = _synthetic_nifti(shape=(48, 64, 5))
    prepared = preprocess_nifti_image(nii)
    model = _ClassOneModel().eval()
    predictions = predict_slices(model, prepared.model_slices, torch.device("cpu"))
    assert predictions.shape == prepared.model_slices.shape
    assert set(np.unique(predictions).tolist()) == {1}
    restored = restore_prediction_to_canonical(predictions, prepared.metadata)
    assert restored.shape == nii.shape
    assert set(np.unique(restored).tolist()) <= {0, 1}
    assert np.count_nonzero(restored == 1) > 0


def test_measurements_use_affine_pixel_area_and_voxel_volume():
    mask = np.zeros((4, 5, 3), dtype=np.uint8)
    mask[0:2, 1:3, 1] = 2
    mask[0:2, 1:3, 2] = 2
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    result = segmentation_measurements(mask, affine, 1)[2]
    assert result["slice_pixels"] == 4
    assert result["slice_area_mm2"] == pytest.approx(24.0)
    assert result["volume_voxels"] == 8
    assert result["volume_ml"] == pytest.approx(0.192)


def _write_synthetic_safetensors_bundle(directory, *, corrupt_hash=False):
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "synthetic.safetensors"
    model = UNet2D(in_channels=1, num_classes=4, base_channels=4, depth=1).eval()
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    save_file(state, str(model_path))
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if corrupt_hash:
        digest = "0" * 64
    manifest = {
        "artifact": {"sha256": digest},
        "source": {"selected_epoch": 20},
        "model": {"configuration": {"in_channels": 1, "num_classes": 4, "base_channels": 4, "depth": 1}},
        "validation_only_results": {
            "patient_mean_per_class": {
                name: {metric: 0.0 for metric in ("dice", "iou", "sensitivity", "precision")}
                for name in ("RV", "MYO", "LV")
            },
            "macro_foreground_patient_mean": {
                metric: 0.0 for metric in ("dice", "iou", "sensitivity", "precision")
            },
        },
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return model_path, model


def test_safetensors_loader_needs_no_training_or_patient_metadata(tmp_path, monkeypatch):
    model_path, expected_model = _write_synthetic_safetensors_bundle(tmp_path / "bundle")
    monkeypatch.setenv("CARDIAC_MRI_CHECKPOINT", str(model_path))
    actual_model, metadata, device = load_best_model(device=torch.device("cpu"))

    assert device.type == "cpu"
    assert metadata["artifact_format"] == "safetensors"
    assert metadata["epoch"] == 20
    assert "split" not in metadata
    assert "training_config" not in metadata
    sample = torch.randn(1, 1, 32, 32)
    with torch.inference_mode():
        torch.testing.assert_close(actual_model(sample), expected_model(sample), rtol=0, atol=0)


def test_safetensors_loader_rejects_hash_mismatch(tmp_path):
    model_path, _ = _write_synthetic_safetensors_bundle(tmp_path / "bundle", corrupt_hash=True)
    with pytest.raises(ValueError, match="SHA-256"):
        load_best_model(model_path, device=torch.device("cpu"))


def test_public_model_loader_downloads_only_public_manifest_and_weights(tmp_path, monkeypatch):
    model_path, expected_model = _write_synthetic_safetensors_bundle(tmp_path / "public")
    import cardiac_mri_seg.inference as inference

    monkeypatch.setattr(inference, "PUBLIC_MODEL_SHA256", hashlib.sha256(model_path.read_bytes()).hexdigest())
    monkeypatch.setattr(inference, "PUBLIC_MANIFEST_SHA256", hashlib.sha256((tmp_path / "public" / "manifest.json").read_bytes()).hexdigest())
    calls = []

    # The test bundle uses a synthetic filename; map requested public filenames
    # to the local fixture without accessing the network.
    def mapped_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path / "public" / ("manifest.json" if kwargs["filename"] == "manifest.json" else model_path.name))

    monkeypatch.setattr("cardiac_mri_seg.inference.hf_hub_download", mapped_download)
    monkeypatch.delenv("CARDIAC_MRI_MODEL_DIR", raising=False)
    model, metadata, device = load_public_model(device=torch.device("cpu"))
    assert device.type == "cpu"
    assert metadata["artifact_format"] == "safetensors"
    assert [call["filename"] for call in calls] == ["manifest.json", "model.safetensors"]
    assert all(call["repo_id"] == "palwisha-exe/cardiac-mri-segmentation" for call in calls)
    assert all(call["token"] is False for call in calls)
    sample = torch.randn(1, 1, 32, 32)
    with torch.inference_mode():
        torch.testing.assert_close(model(sample), expected_model(sample), rtol=0, atol=0)
