import hashlib

import numpy as np
import pytest
import torch

from scripts.evaluate_official_test import (
    _stats,
    assert_hashes_unchanged,
    assert_split_separated,
    extended_metrics,
    patient_metric_summary,
    sha256_file,
)


def test_extended_metrics_compute_specificity_and_acdc_class_order():
    # Rows are reference labels and columns are predicted labels: 0, RV, MYO, LV.
    confusion = torch.tensor([
        [5, 1, 0, 0],
        [2, 3, 1, 0],
        [0, 1, 4, 0],
        [0, 0, 1, 2],
    ])
    result = extended_metrics(confusion)
    assert list(result["per_class"])[1:] == ["RV", "MYO", "LV"]
    assert result["per_class"]["RV"]["tp"] == 3
    assert result["per_class"]["RV"]["fp"] == 2
    assert result["per_class"]["RV"]["fn"] == 3
    assert result["per_class"]["RV"]["tn"] == 12
    assert result["per_class"]["RV"]["specificity"] == pytest.approx(12 / 14)


def test_empty_class_policy_is_explicit_and_json_friendly():
    confusion = torch.tensor([
        [9, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ])
    result = extended_metrics(confusion)
    rv = result["per_class"]["RV"]
    assert rv["dice"] == 1.0
    assert rv["iou"] == 1.0
    assert rv["sensitivity"] is None
    assert rv["precision"] is None
    assert rv["specificity"] == 1.0
    assert result["macro_foreground"]["sensitivity"] is None


def test_patient_level_aggregation_reports_mean_and_sample_standard_deviation():
    patients = {}
    for patient_id, score in (("patient000", 0.6), ("patient999", 0.8)):
        patients[patient_id] = {
            "per_class": {
                name: {metric: score for metric in ("dice", "iou", "sensitivity", "precision", "specificity")}
                for name in ("RV", "MYO", "LV")
            },
            "surface_metrics": {
                name: {"assd_mm": score, "hd95_mm": score + 1}
                for name in ("RV", "MYO", "LV")
            },
        }
    summary = patient_metric_summary(patients)
    assert summary["per_class"]["RV"]["dice"] == {"mean": 0.7, "std": pytest.approx(np.sqrt(0.02)), "n": 2}
    assert summary["per_class"]["MYO"]["assd_mm"]["mean"] == pytest.approx(0.7)
    assert summary["macro_foreground"]["dice"]["n"] == 2
    assert _stats([]) == {"mean": None, "std": None, "n": 0}


def test_test_cohort_must_be_disjoint_from_train_and_validation():
    assert_split_separated(["patient001"], ["patient002"], ["patient999"])
    with pytest.raises(ValueError, match="must be disjoint"):
        assert_split_separated(["patient001"], ["patient002"], ["patient002"])


def test_sha256_helper_matches_known_content(tmp_path):
    artifact = tmp_path / "immutable.bin"
    artifact.write_bytes(b"phase 4 preserved")
    assert sha256_file(artifact) == hashlib.sha256(b"phase 4 preserved").hexdigest()


def test_phase4_validation_artifact_hash_guard_rejects_changes():
    original = {"validation_metrics.json": "a", "best.pt": "b"}
    assert_hashes_unchanged(original, dict(original), "Phase 4 artifact")
    with pytest.raises(RuntimeError, match="validation_metrics.json"):
        assert_hashes_unchanged(original, {"validation_metrics.json": "changed", "best.pt": "b"}, "Phase 4 artifact")
