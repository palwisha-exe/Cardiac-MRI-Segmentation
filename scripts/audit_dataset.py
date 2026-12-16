#!/usr/bin/env python3
"""Audit an extracted ACDC directory and write manifest/report artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np


PATIENT_RE = re.compile(r"patient\d{3}$")
FRAME_RE = re.compile(r"(?P<patient>patient\d{3})_frame(?P<frame>\d+)(?P<gt>_gt)?\.nii\.gz$")
LABELS = {0: "background", 1: "RV", 2: "MYO", 3: "LV"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_info(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                values[key.strip()] = value.strip()
    return values


def inspect_nifti(path: Path, is_mask: bool) -> dict:
    try:
        portable_path = path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        portable_path = path.as_posix()
    record: dict = {"path": portable_path, "format": "NIfTI-1 gzip (.nii.gz)", "is_mask": is_mask}
    try:
        image = nib.load(str(path))
        header = image.header
        record.update(
            status="ok",
            shape=[int(x) for x in image.shape],
            ndim=len(image.shape),
            dtype=str(header.get_data_dtype()),
            voxel_spacing=[round(float(x), 6) for x in header.get_zooms()],
            affine=np.asarray(image.affine).round(6).tolist(),
            orientation="".join(nib.aff2axcodes(image.affine)),
            qform_code=int(header["qform_code"]),
            sform_code=int(header["sform_code"]),
        )
        # Force gzip decompression for every volume so truncated/corrupt payloads
        # are detected, not just broken headers. Keep one volume in memory at once.
        data = np.asanyarray(image.dataobj)
        if is_mask:
            values, counts = np.unique(data, return_counts=True)
            record["label_values"] = [int(x) for x in values]
            record["label_counts"] = {str(int(k)): int(v) for k, v in zip(values, counts)}
            record["unexpected_label_values"] = [int(x) for x in values if int(x) not in LABELS]
    except Exception as exc:  # report corruption instead of aborting the complete audit
        record.update(status="error", error=f"{type(exc).__name__}: {exc}")
    return record


def audit(root: Path, *, include_other_cohorts: bool = False) -> dict:
    """Audit training data by default; optionally inspect non-training MRI metadata.

    The opt-in mode never loads, decompresses, or inspects non-training mask files.
    It is an inventory/metadata audit only, not a segmentation evaluation.
    """
    root = root.resolve()
    db = root / "database"
    if not db.is_dir():
        raise SystemExit(f"Expected ACDC database directory not found: {db}")

    records: list[dict] = []
    patient_summaries: list[dict] = []
    issues: list[str] = []
    totals = Counter()
    geometry_mismatches: list[str] = []
    cohort_patients: dict[str, set[str]] = defaultdict(set)

    if include_other_cohorts:
        cohort_dirs = sorted(p for p in db.iterdir() if p.is_dir())
    else:
        training_dir = db / "training"
        cohort_dirs = [training_dir] if training_dir.is_dir() else []
    if not any(p.name == "training" for p in cohort_dirs):
        raise SystemExit(f"Training cohort directory not found under: {db}")

    for cohort_dir in cohort_dirs:
        cohort = cohort_dir.name
        patient_dirs = sorted(p for p in cohort_dir.iterdir() if p.is_dir() and PATIENT_RE.fullmatch(p.name))
        cohort_patients[cohort] = {p.name for p in patient_dirs}
        totals[f"{cohort}_patients"] = len(patient_dirs)
        for patient_dir in patient_dirs:
            patient = patient_dir.name
            files = sorted(p for p in patient_dir.iterdir() if p.is_file())
            nii_files = [p for p in files if p.name.endswith(".nii.gz")]
            all_masks = [p for p in nii_files if p.name.endswith("_gt.nii.gz")]
            # Non-training mask files are deliberately excluded, including from
            # NIfTI loading/decompression, label inspection, and pair checks.
            masks = all_masks if cohort == "training" else []
            frame_images = [p for p in nii_files if FRAME_RE.fullmatch(p.name) and not p.name.endswith("_gt.nii.gz")]
            full_volumes = [p for p in nii_files if p.name.endswith("_4d.nii.gz")]
            audited_files = [p for p in nii_files if cohort == "training" or p not in all_masks]
            totals[f"{cohort}_nifti_files"] += len(audited_files)
            totals[f"{cohort}_images"] += len(audited_files)
            totals[f"{cohort}_frame_images"] += len(frame_images)
            totals[f"{cohort}_masks"] += len(masks)

            frame_keys: dict[tuple[str, str], Path] = {}
            for image_path in frame_images:
                match = FRAME_RE.fullmatch(image_path.name)
                key = (match.group("patient"), str(int(match.group("frame"))))
                if key in frame_keys:
                    issues.append(f"Duplicate frame image key {key} in {patient_dir}")
                frame_keys[key] = image_path
            mask_keys: dict[tuple[str, str], Path] = {}
            for mask_path in masks:
                match = FRAME_RE.fullmatch(mask_path.name)
                if not match:
                    issues.append(f"Unrecognized mask filename: {mask_path}")
                    continue
                key = (match.group("patient"), str(int(match.group("frame"))))
                if key in mask_keys:
                    issues.append(f"Duplicate mask key {key} in {patient_dir}")
                mask_keys[key] = mask_path
            for key in sorted(frame_keys.keys() - mask_keys.keys()):
                # Testing cohort has images but no reference masks by design.
                if cohort != "testing":
                    issues.append(f"Missing mask for {frame_keys[key]}")
            for key in sorted(mask_keys.keys() - frame_keys.keys()):
                issues.append(f"Mask has no matching frame image: {mask_keys[key]}")

            info = parse_info(patient_dir / "Info.cfg")
            mandatory_citation = (patient_dir / "MANDATORY_CITATION.md").exists()
            geometry_by_pair: dict[str, dict] = {}
            patient_records = []
            for path in audited_files:
                is_mask = path.name.endswith("_gt.nii.gz")
                item = inspect_nifti(path, is_mask)
                item.update(cohort=cohort, patient_id=patient, file_name=path.name)
                records.append(item)
                patient_records.append(item)
                if item["status"] != "ok":
                    issues.append(f"Unreadable NIfTI: {path}: {item.get('error')}")
                    continue
                if is_mask:
                    if item.get("unexpected_label_values"):
                        issues.append(f"Unexpected label value(s) in {path}: {item['unexpected_label_values']}")
                    key = (patient, str(int(FRAME_RE.fullmatch(path.name).group("frame"))))
                    mate = frame_keys.get(key)
                    if mate:
                        image_item = next((x for x in patient_records if x["file_name"] == mate.name), None)
                        if image_item:
                            if item["shape"] != image_item["shape"]:
                                geometry_mismatches.append(f"Shape mismatch: {mate.name} vs {path.name}")
                            if not np.allclose(item["affine"], image_item["affine"], atol=1e-4):
                                geometry_mismatches.append(f"Affine mismatch: {mate.name} vs {path.name}")

            patient_summaries.append({
                "cohort": cohort,
                "patient_id": patient,
                "group": info.get("Group", ""),
                "ed_frame": info.get("ED", ""),
                "es_frame": info.get("ES", ""),
                "number_of_frames": info.get("NbFrame", ""),
                "nifti_files": len(audited_files),
                "frame_images": len(frame_images),
                "full_4d_volumes": len(full_volumes),
                "annotated_frames": len(masks),
                "has_info_cfg": (patient_dir / "Info.cfg").exists(),
                "has_mandatory_citation": mandatory_citation,
            })

    all_patients = set().union(*cohort_patients.values()) if cohort_patients else set()
    cohort_overlap = set.intersection(*cohort_patients.values()) if len(cohort_patients) > 1 else set()
    if cohort_overlap:
        issues.append(f"Patient IDs occur in multiple cohorts: {sorted(cohort_overlap)}")
    for cohort, names in cohort_patients.items():
        if cohort not in {"training", "testing"}:
            issues.append(f"Unexpected cohort folder: {cohort}")

    for cohort in cohort_patients:
        for patient in sorted(cohort_patients[cohort]):
            summary = next(x for x in patient_summaries if x["cohort"] == cohort and x["patient_id"] == patient)
            if not summary["has_info_cfg"]:
                issues.append(f"Missing Info.cfg: {cohort}/{patient}")
            if not summary["has_mandatory_citation"]:
                issues.append(f"Missing mandatory citation file: {cohort}/{patient}")

    issues.extend(geometry_mismatches)
    masks_records = [r for r in records if r.get("is_mask") and r.get("status") == "ok"]
    label_union = sorted({v for r in masks_records for v in r.get("label_values", [])})
    metadata_summary = {}
    for cohort in sorted(cohort_patients):
        cohort_records = [r for r in records if r.get("cohort") == cohort and r.get("status") == "ok"]
        spacings = [r["voxel_spacing"][:3] for r in cohort_records]
        metadata_summary[cohort] = {
            "unique_shapes": len({tuple(r["shape"]) for r in cohort_records}),
            "orientation_counts": dict(Counter(r["orientation"] for r in cohort_records)),
            "qform_code_counts": dict(Counter(str(r["qform_code"]) for r in cohort_records)),
            "sform_code_counts": dict(Counter(str(r["sform_code"]) for r in cohort_records)),
            "voxel_spacing_min_mm": [round(min(v[i] for v in spacings), 6) for i in range(3)] if spacings else [],
            "voxel_spacing_max_mm": [round(max(v[i] for v in spacings), 6) for i in range(3)] if spacings else [],
        }
    report = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root),
        "cohorts": {name: {"patients": len(ids), "patient_ids": sorted(ids)} for name, ids in sorted(cohort_patients.items())},
        "patient_count": len(all_patients),
        "nifti_file_count": len(records),
        "image_file_count": sum(1 for r in records if not r["is_mask"]),
        "frame_image_count": sum(totals[f"{name}_frame_images"] for name in cohort_patients),
        "full_4d_volume_count": sum(1 for r in records if r["file_name"].endswith("_4d.nii.gz")),
        "mask_file_count": sum(1 for r in records if r["is_mask"]),
        "annotated_patient_count": len({r["patient_id"] for r in masks_records}),
        "annotated_frame_count": len(masks_records),
        "patient_id_overlap_between_cohorts": sorted(cohort_overlap),
        "label_value_union": label_union,
        "label_mapping_from_acdc_convention": LABELS,
        "metadata_summary_by_cohort": metadata_summary,
        "issues": issues,
        "corrupt_nifti_count": sum(1 for r in records if r["status"] != "ok"),
        "archive_crc_check": "not checked by this extracted-directory audit",
        "audit_scope": "all discovered cohorts; non-training mask files excluded without reading" if include_other_cohorts else "training cohort only",
        "nontraining_masks_inspected": False,
        "usage_terms_file": "ACDC/database/LICENSE_TERMS.md",
        "mandatory_citation_file": "ACDC/database/MANDATORY_CITATION.md",
    }
    return {"report": report, "records": records, "patients": patient_summaries}


def write_outputs(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_audit.json").write_text(json.dumps(result["report"], indent=2) + "\n")
    with (output_dir / "dataset_manifest.csv").open("w", newline="") as f:
        if result["records"]:
            fieldnames = list(dict.fromkeys(k for row in result["records"] for k in row))
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(result["records"])
    with (output_dir / "patient_manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["patients"][0].keys()) if result["patients"] else [])
        if result["patients"]:
            writer.writeheader()
            writer.writerows(result["patients"])
    report = result["report"]
    lines = [
        "# ACDC dataset audit",
        "",
        f"Audit timestamp (UTC): {report['audit_timestamp_utc']}",
        f"Dataset root: `{report['dataset_root']}`",
        "",
        "## Summary",
        "",
        f"- Patients: {report['patient_count']}",
        f"- NIfTI files: {report['nifti_file_count']} ({report['image_file_count']} images, {report['mask_file_count']} masks)",
        f"- Cine 4D volumes: {report['full_4d_volume_count']}; ED/ES frame images: {report['frame_image_count']}",
        f"- Annotated patients: {report['annotated_patient_count']}; annotated frame masks: {report['annotated_frame_count']}",
        f"- Label values observed: {report['label_value_union']} (ACDC convention 0 background, 1 RV, 2 MYO, 3 LV)",
        f"- Archive CRC: {report['archive_crc_check']}",
        f"- Corrupt/unreadable NIfTI files: {report['corrupt_nifti_count']}",
        "",
        "## Cohorts",
        "",
    ]
    for name, cohort in report["cohorts"].items():
        lines.append(f"- {name}: {cohort['patients']} patients")
    lines += ["", "| Cohort | Unique shapes | Orientation counts | Voxel spacing range (mm, first three axes) | qform codes | sform codes |", "|---|---:|---|---|---|---|"]
    for name, meta in report["metadata_summary_by_cohort"].items():
        lines.append(f"| {name} | {meta['unique_shapes']} | `{meta['orientation_counts']}` | `{meta['voxel_spacing_min_mm']}–{meta['voxel_spacing_max_mm']}` | `{meta['qform_code_counts']}` | `{meta['sform_code_counts']}` |")
    lines += ["", "Shapes vary by subject and include 3D annotated frames and 4D cine volumes. Orientation and spacing variation should be handled explicitly in preprocessing; the manifest records each file affine for traceability."]
    lines += ["", "## Image metadata", "", "Per-file shape, voxel spacing, affine, orientation, qform/sform codes, dtype, and mask label counts are in `dataset_manifest.csv`. Patient IDs, ED/ES frame numbers, pathology groups, and annotation counts are in `patient_manifest.csv`.", "", "## Integrity findings", ""]
    if report["issues"]:
        lines += [f"- {x}" for x in report["issues"]]
    else:
        lines.append("No structural or metadata integrity issues detected by this audit.")
    lines += [
        "",
        "## Dataset terms and citation",
        "",
        "The archive terms should be reviewed for the specific registered download. The supplied terms state CC BY-NC-SA 4.0 and restrict use to non-commercial scientific research. Cite Bernard et al., *IEEE Transactions on Medical Imaging*, 37(11), 2514–2525 (2018), DOI: 10.1109/TMI.2018.2837502.",
        "",
        "## Split and evaluation caution",
        "",
        "The default audit reads only the `training` cohort. With `--include-other-cohorts`, it inventories non-training image metadata, but it still skips non-training mask files without loading or decompressing them. This utility does not compute segmentation metrics. Form validation partitions at patient level from the training cohort and record the split before model development.",
        "",
        "No data were modified, no model was trained, and no performance metrics were generated.",
    ]
    (output_dir / "dataset_audit.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ACDC training data without touching other cohorts by default.")
    parser.add_argument("--root", type=Path, default=Path("data/ACDC"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument(
        "--include-other-cohorts",
        action="store_true",
        help=("Explicitly include non-training cohort MRI image metadata in the inventory. "
              "Non-training mask files are always skipped and never loaded; this does not evaluate masks."),
    )
    args = parser.parse_args()
    result = audit(args.root, include_other_cohorts=args.include_other_cohorts)
    write_outputs(result, args.output)
    print(json.dumps(result["report"], indent=2))


if __name__ == "__main__":
    main()
