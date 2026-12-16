#!/usr/bin/env python3
"""Prepare only the audited training cohort's ED/ES frames."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cardiac_mri_seg.data.preprocess import prepare_training_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/preprocess.json"))
    parser.add_argument("--overwrite", action="store_true", help="Replace processed outputs only; source NIfTI files remain untouched")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config["dataset_root"])
    result = prepare_training_data(
        root / config["training_subdirectory"], Path(config["output_root"]),
        target_spacing_mm=float(config["target_inplane_spacing_mm"]),
        output_size=int(config["output_size"]), overwrite=args.overwrite,
    )
    print(f"Wrote training-only ED/ES manifest: {result}")


if __name__ == "__main__":
    main()
