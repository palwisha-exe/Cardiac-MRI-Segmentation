"""Patient-level split helpers that only enumerate the labelled training cohort."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path


def read_info(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            result[key.strip()] = value.strip()
    return result


def make_patient_split(training_root: Path, validation_fraction: float = 0.2, seed: int = 1337) -> dict:
    """Create a deterministic pathology-stratified split from training/ only."""
    training_root = Path(training_root)
    if training_root.name != "training":
        raise ValueError("Split source must be the ACDC training directory; testing data are forbidden")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    groups: dict[str, list[str]] = defaultdict(list)
    patients = sorted(p for p in training_root.glob("patient*") if p.is_dir())
    for patient_dir in patients:
        suffix = patient_dir.name.removeprefix("patient")
        if not suffix.isdigit() or not 1 <= int(suffix) <= 100:
            raise ValueError(f"Patient is outside the official training cohort: {patient_dir.name}")
        info_path = patient_dir / "Info.cfg"
        if not info_path.is_file():
            raise ValueError(f"Missing Info.cfg for {patient_dir.name}")
        group = read_info(info_path).get("Group")
        if not group:
            raise ValueError(f"Missing pathology Group for {patient_dir.name}")
        groups[group].append(patient_dir.name)

    rng = random.Random(seed)
    train_ids, validation_ids, group_counts = [], [], {}
    for group in sorted(groups):
        ids = sorted(groups[group])
        rng.shuffle(ids)
        n_validation = max(1, round(len(ids) * validation_fraction))
        if n_validation >= len(ids):
            raise ValueError(f"Not enough patients in group {group!r} for this validation fraction")
        validation_ids.extend(ids[:n_validation])
        train_ids.extend(ids[n_validation:])
        group_counts[group] = {"total": len(ids), "train": len(ids) - n_validation, "validation": n_validation}
    train_ids.sort()
    validation_ids.sort()
    if set(train_ids) & set(validation_ids):
        raise AssertionError("Internal error: patient overlap in split")
    return {
        "dataset": "ACDC",
        "source_cohort": "training",
        "seed": seed,
        "validation_fraction": validation_fraction,
        "stratification": "pathology_group_from_Info.cfg",
        "train_patient_ids": train_ids,
        "validation_patient_ids": validation_ids,
        "group_counts": group_counts,
        "official_testing_patient_ids_used": [],
    }


def save_patient_split(split: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2) + "\n")


def load_patient_split(path: Path) -> dict:
    split = json.loads(Path(path).read_text())
    if split.get("source_cohort") != "training" or split.get("official_testing_patient_ids_used") != []:
        raise ValueError("Split metadata must isolate official testing patients")
    train_ids = set(split["train_patient_ids"])
    validation_ids = set(split["validation_patient_ids"])
    if train_ids & validation_ids:
        raise ValueError("Patient overlap between training and validation split")
    for patient in train_ids | validation_ids:
        suffix = patient.removeprefix("patient")
        if not patient.startswith("patient") or not suffix.isdigit() or not 1 <= int(suffix) <= 100:
            raise ValueError(f"Patient ID is outside the official training cohort: {patient}")
    return split
