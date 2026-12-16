#!/usr/bin/env python3
"""Save the deterministic patient-level training/validation split."""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cardiac_mri_seg.data.splits import make_patient_split, save_patient_split


def _display_output_location(output: Path, project_root: Path) -> str:
    """Return a useful output location without logging patient IDs or home paths."""
    resolved = output.expanduser().resolve()
    root = project_root.resolve()
    try:
        displayed = resolved.relative_to(root).as_posix()
    except ValueError:
        displayed = f"<outside-project>/{resolved.name}"
    return re.sub(r"patient[_ -]?\d+", "patient[redacted]", displayed, flags=re.IGNORECASE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", type=Path, default=Path("data/ACDC/database/training"))
    parser.add_argument("--output", type=Path, default=Path("configs/patient_split.json"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    output_resolved = args.output.expanduser().resolve()
    try:
        relative_output = output_resolved.relative_to(project_root.resolve())
    except ValueError:
        relative_output = None

    # Any split JSON written inside the project must match the recursive
    # .gitignore rule. Outputs outside the project are local user-selected files.
    if relative_output is not None and not (
        "split" in output_resolved.name.lower() and output_resolved.suffix.lower() == ".json"
    ):
        parser.error("A split written inside the project must be a split-named .json file covered by .gitignore")

    try:
        split = make_patient_split(args.training_root, args.validation_fraction, args.seed)
        save_patient_split(split, output_resolved)
    except Exception:
        print(
            "Split generation failed; error details are omitted to avoid logging patient-linked data or paths.",
            file=sys.stderr,
        )
        return 1

    print(f"Training patients: {len(split['train_patient_ids'])}")
    print(f"Validation patients: {len(split['validation_patient_ids'])}")
    print(f"Random seed: {args.seed}")
    print(f"Output location: {_display_output_location(output_resolved, project_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
