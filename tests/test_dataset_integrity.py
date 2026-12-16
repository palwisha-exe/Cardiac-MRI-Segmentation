"""Structural integrity checks against the audited local ACDC dataset."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"
DATA_ROOT = PROJECT_ROOT / "data" / "ACDC"

pytestmark = pytest.mark.data_dependent


def load_manifest():
    path = REPORT_DIR / "dataset_manifest.csv"
    assert path.is_file(), "Run scripts/audit_dataset.py to create the dataset manifest"
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_audit_reports_no_integrity_issues():
    audit = json.loads((REPORT_DIR / "dataset_audit.json").read_text())
    assert audit["archive_crc_check"].startswith("passed")
    assert audit["issues"] == []
    assert audit["corrupt_nifti_count"] == 0
    assert audit["patient_id_overlap_between_cohorts"] == []


def test_expected_cohort_counts_and_patient_disjointness():
    audit = json.loads((REPORT_DIR / "dataset_audit.json").read_text())
    assert audit["cohorts"]["training"]["patients"] == 100
    assert audit["cohorts"]["testing"]["patients"] == 50
    train_ids = set(audit["cohorts"]["training"]["patient_ids"])
    test_ids = set(audit["cohorts"]["testing"]["patient_ids"])
    assert train_ids.isdisjoint(test_ids)


def test_all_manifest_paths_exist_and_files_are_readable():
    rows = load_manifest()
    assert len(rows) == 750
    for row in rows:
        assert row["status"] == "ok", row
        assert (PROJECT_ROOT / row["path"]).is_file(), row["path"]


def test_every_frame_image_has_exactly_one_shape_and_affine_matched_mask():
    pairs = defaultdict(dict)
    for row in load_manifest():
        if "_frame" not in row["file_name"]:
            continue
        stem = row["file_name"].removesuffix("_gt.nii.gz").removesuffix(".nii.gz")
        key = (row["cohort"], row["patient_id"], stem)
        role = "mask" if row["is_mask"] == "True" else "image"
        assert role not in pairs[key], f"Duplicate {role}: {key}"
        pairs[key][role] = row
    assert len(pairs) == 300
    for key, pair in pairs.items():
        assert set(pair) == {"image", "mask"}, key
        assert pair["image"]["shape"] == pair["mask"]["shape"], key
        assert np.allclose(
            json.loads(pair["image"]["affine"]),
            json.loads(pair["mask"]["affine"]),
            atol=1e-4,
        ), key


def test_masks_have_only_acdc_label_ids():
    rows = [r for r in load_manifest() if r["is_mask"] == "True"]
    assert len(rows) == 300
    for row in rows:
        labels = set(json.loads(row["label_values"]))
        assert labels.issubset({0, 1, 2, 3}), (row["path"], labels)
        assert labels == {0, 1, 2, 3}, row["path"]
        assert not json.loads(row["unexpected_label_values"] or "[]")


def test_each_patient_has_two_annotated_frames_in_both_archive_cohorts():
    per_patient = Counter(
        (r["cohort"], r["patient_id"])
        for r in load_manifest()
        if r["is_mask"] == "True"
    )
    assert len(per_patient) == 150
    assert set(per_patient.values()) == {2}
    assert sum(1 for cohort, _ in per_patient if cohort == "training") == 100
    assert sum(1 for cohort, _ in per_patient if cohort == "testing") == 50
