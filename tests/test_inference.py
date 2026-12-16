from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest
import torch

from cardiac_mri_seg.data.preprocess import preprocess_pair
from cardiac_mri_seg.inference import (
    prepare_uploaded_nifti,
    preprocess_nifti_image,
    predict_slices,
    restore_prediction_to_canonical,
    segmentation_measurements,
)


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
