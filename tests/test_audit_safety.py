from pathlib import Path

import nibabel as nib
import numpy as np

from scripts.audit_dataset import audit


def _write_nifti(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros((4, 5, 2), dtype=np.uint8), np.eye(4)), path)


def test_audit_defaults_to_training_only_and_never_reads_other_cohort_masks(tmp_path, monkeypatch):
    root = tmp_path / "ACDC"
    train = root / "database" / "training" / "patient000"
    other = root / "database" / "testing" / "patient999"
    _write_nifti(train / "patient000_frame01.nii.gz")
    _write_nifti(train / "patient000_frame01_gt.nii.gz")
    _write_nifti(other / "patient999_frame01.nii.gz")
    _write_nifti(other / "patient999_frame01_gt.nii.gz")

    import scripts.audit_dataset as audit_module

    original_inspect = audit_module.inspect_nifti
    inspected = []

    def guarded_inspect(path, is_mask):
        inspected.append(path)
        assert "testing" not in path.parts
        return original_inspect(path, is_mask)

    monkeypatch.setattr(audit_module, "inspect_nifti", guarded_inspect)
    result = audit(root)

    assert set(result["report"]["cohorts"]) == {"training"}
    assert result["report"]["audit_scope"] == "training cohort only"
    assert result["report"]["nontraining_masks_inspected"] is False
    assert all("testing" not in path.parts for path in inspected)


def test_opt_in_other_cohort_inventory_skips_nontraining_masks(tmp_path, monkeypatch):
    root = tmp_path / "ACDC"
    train = root / "database" / "training" / "patient000"
    other = root / "database" / "testing" / "patient999"
    _write_nifti(train / "patient000_frame01.nii.gz")
    _write_nifti(other / "patient999_frame01.nii.gz")
    _write_nifti(other / "patient999_frame01_gt.nii.gz")

    import scripts.audit_dataset as audit_module

    original_inspect = audit_module.inspect_nifti
    inspected = []

    def guarded_inspect(path, is_mask):
        inspected.append(path)
        assert not ("testing" in path.parts and is_mask)
        return original_inspect(path, is_mask)

    monkeypatch.setattr(audit_module, "inspect_nifti", guarded_inspect)
    result = audit(root, include_other_cohorts=True)

    assert set(result["report"]["cohorts"]) == {"training", "testing"}
    assert result["report"]["nontraining_masks_inspected"] is False
    assert any("testing" in path.parts for path in inspected)
    assert not any("testing" in path.parts and path.name.endswith("_gt.nii.gz") for path in inspected)


def test_data_dependent_marker_is_excluded_from_default_pytest_configuration():
    project = Path(__file__).resolve().parents[1]
    config = (project / "pyproject.toml").read_text()
    assert "addopts = \"-m 'not data_dependent'\"" in config
    assert "data_dependent:" in config
