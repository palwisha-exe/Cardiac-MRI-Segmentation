import csv
import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from cardiac_mri_seg.data.preprocess import preprocess_pair
from cardiac_mri_seg.data.splits import load_patient_split, make_patient_split, save_patient_split
from cardiac_mri_seg.metrics.segmentation import segmentation_metrics
from cardiac_mri_seg.models.unet import UNet2D
from cardiac_mri_seg.training.losses import DiceCrossEntropyLoss


def test_preprocess_canonicalizes_resamples_and_preserves_labels(tmp_path):
    image = np.zeros((12, 16, 3), dtype=np.float32)
    image[2:10, 3:13, :] = np.arange(80, dtype=np.float32).reshape(8, 10, 1) + 1
    label = np.zeros((12, 16, 3), dtype=np.uint8)
    label[3:5, 4:6, :] = 1
    label[5:7, 4:6, :] = 2
    label[7:9, 4:6, :] = 3
    affine = np.diag([-1.0, 1.5, 2.0, 1.0])
    image_path, label_path = tmp_path / "frame.nii.gz", tmp_path / "frame_gt.nii.gz"
    nib.save(nib.Nifti1Image(image, affine), image_path)
    nib.save(nib.Nifti1Image(label, affine), label_path)
    image_slices, label_slices, metadata = preprocess_pair(
        image_path, label_path, target_spacing_mm=1.0, output_size=32
    )
    assert image_slices.shape == label_slices.shape == (3, 32, 32)
    assert image_slices.dtype == np.float32
    assert label_slices.dtype == np.uint8
    assert set(np.unique(label_slices)) == {0, 1, 2, 3}
    assert image_slices.min() >= 0 and image_slices.max() <= 1
    assert metadata["canonical_orientation"] == "RAS"
    assert metadata["output_spacing_mm"][0] == pytest.approx(1.0)
    assert metadata["output_spacing_mm"][1] == pytest.approx(15 * 1.5 / 23)
    assert metadata["output_spacing_mm"][2] == pytest.approx(2.0)
    assert np.asarray(metadata["processed_volume_affine"]).shape == (4, 4)


def test_preprocess_rejects_mismatched_geometry(tmp_path):
    a = np.zeros((8, 8, 2), dtype=np.float32)
    image_path, label_path = tmp_path / "im.nii.gz", tmp_path / "gt.nii.gz"
    nib.save(nib.Nifti1Image(a, np.eye(4)), image_path)
    nib.save(nib.Nifti1Image(a, np.diag([1, 1, 1, 1])), label_path)
    # Matching geometry is valid; then shift only the label affine to check the guard.
    shifted = np.eye(4)
    shifted[0, 3] = 2
    nib.save(nib.Nifti1Image(a, shifted), label_path)
    with pytest.raises(ValueError, match="affine"):
        preprocess_pair(image_path, label_path, output_size=16)


def test_patient_split_is_deterministic_stratified_and_excludes_test(tmp_path):
    training = tmp_path / "training"
    testing = tmp_path / "testing"
    testing.mkdir()
    (testing / "patient999").mkdir()
    for index, group in enumerate(["NOR", "NOR", "NOR", "NOR", "DCM", "DCM", "DCM", "DCM"], 1):
        patient = training / f"patient{index:03}"
        patient.mkdir(parents=True)
        (patient / "Info.cfg").write_text(f"Group: {group}\nED: 1\nES: 2\n")
    first = make_patient_split(training, validation_fraction=0.25, seed=7)
    second = make_patient_split(training, validation_fraction=0.25, seed=7)
    assert first == second
    assert len(first["train_patient_ids"]) == 6
    assert len(first["validation_patient_ids"]) == 2
    assert set(first["train_patient_ids"]).isdisjoint(first["validation_patient_ids"])
    assert "patient999" not in first["train_patient_ids"] + first["validation_patient_ids"]
    split_path = tmp_path / "split.json"
    save_patient_split(first, split_path)
    assert load_patient_split(split_path) == first
    with pytest.raises(ValueError, match="training directory"):
        make_patient_split(testing)


def test_split_cli_never_prints_patient_ids_and_redacts_custom_output_path(tmp_path):
    training = tmp_path / "training"
    for index, group in enumerate(["NOR"] * 4 + ["DCM"] * 4, 1):
        patient = training / f"patient{index:03}"
        patient.mkdir(parents=True)
        (patient / "Info.cfg").write_text(f"Group: {group}\nED: 1\nES: 2\n")
    output = tmp_path / "private_patient007" / "split_patient008.json"
    script = Path(__file__).resolve().parents[1] / "scripts/create_patient_split.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--training-root",
            str(training),
            "--output",
            str(output),
            "--seed",
            "7",
            "--validation-fraction",
            "0.25",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Training patients: 6" in result.stdout
    assert "Validation patients: 2" in result.stdout
    assert "Random seed: 7" in result.stdout
    assert "<outside-project>/split_patient[redacted].json" in result.stdout
    assert "patient007" not in result.stdout
    assert "patient008" not in result.stdout
    assert all(f"patient{i:03}" not in result.stdout for i in range(1, 9))
    saved = json.loads(output.read_text())
    assert len(saved["train_patient_ids"]) == 6
    assert len(saved["validation_patient_ids"]) == 2


def test_unet_multiclass_output_shape_and_loss_backward():
    model = UNet2D(in_channels=1, num_classes=4, base_channels=8, depth=2)
    image = torch.randn(2, 1, 65, 71)
    labels = torch.randint(0, 4, (2, 65, 71))
    logits = model(image)
    assert logits.shape == (2, 4, 65, 71)
    loss = DiceCrossEntropyLoss()(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.head.weight.grad is not None


def test_known_metrics_and_empty_target_sensitivity_policy():
    target = torch.tensor([[0, 1, 1, 3]])
    prediction = torch.tensor([[0, 1, 2, 3]])
    result = segmentation_metrics(prediction, target)
    assert result["per_class"]["RV"]["dice"] == pytest.approx(2 / 3)
    assert result["per_class"]["RV"]["iou"] == pytest.approx(1 / 2)
    assert result["per_class"]["RV"]["sensitivity"] == pytest.approx(1 / 2)
    assert result["per_class"]["MYO"]["sensitivity"] is None
    assert result["per_class"]["LV"]["dice"] == pytest.approx(1.0)


@pytest.mark.data_dependent
def test_saved_project_split_uses_only_training_patient_ids():
    root = Path(__file__).resolve().parents[1]
    split = load_patient_split(root / "configs/patient_split.json")
    train = set(split["train_patient_ids"])
    validation = set(split["validation_patient_ids"])
    assert len(train) == 80
    assert len(validation) == 20
    assert train.isdisjoint(validation)
    assert all(pid[-3:].isdigit() and int(pid[-3:]) <= 100 for pid in train | validation)
    assert split["official_testing_patient_ids_used"] == []
    assert {v["validation"] for v in split["group_counts"].values()} == {4}


@pytest.mark.data_dependent
def test_prepared_project_cache_contains_only_training_ed_es_frames():
    root = Path(__file__).resolve().parents[1]
    manifest_path = root / "data/processed_acdc/manifest.csv"
    assert manifest_path.is_file(), "Run scripts/prepare_dataset.py before training"
    with manifest_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200
    assert {row["cohort"] for row in rows} == {"training"}
    assert {row["phase"] for row in rows} == {"ED", "ES"}
    split = json.loads((root / "configs/patient_split.json").read_text())
    split_ids = set(split["train_patient_ids"]) | set(split["validation_patient_ids"])
    assert {row["patient_id"] for row in rows} == split_ids
    assert all("/testing/" not in row["source_image"] for row in rows)
    for row in rows:
        cache_path = root / "data/processed_acdc" / row["processed_path"]
        assert cache_path.is_file()
        with np.load(cache_path, allow_pickle=False) as cache:
            image, label = cache["image"], cache["label"]
            assert image.shape == label.shape == (int(row["slices"]), 384, 384)
            assert image.dtype == np.float16
            assert label.dtype == np.uint8
            assert np.isfinite(image).all()
            assert set(np.unique(label)).issubset({0, 1, 2, 3})
            assert json.loads(str(cache["metadata"]))["canonical_orientation"] == "RAS"
