# Contributing

This repository is a research prototype. Contributions that improve code clarity, reproducibility, documentation, and synthetic tests are welcome for review. No contribution should include patient data or dataset-derived artifacts.

## Before opening an issue or pull request

- Do not attach ACDC images, masks, patient IDs/manifests, processed caches, checkpoints, logs, or patient-specific figures.
- Redact absolute local paths, usernames, credentials, and private correspondence from logs and examples.
- Do not include model outputs or metrics as new claims unless generated under an approved, documented protocol and reviewed by the project owner.
- Do not run official test evaluation or alter the frozen Phase 4 results without a separately approved research plan.
- Do not assume that ACDC permission licenses project source code, derived figures, or commercial use.

## Development checks

Use Python 3.11 and install the pinned dependencies as described in the README. Run the clean default checks:

```bash
python -m pytest -q
python -m pip check
```

The default tests use synthetic inputs and should not require local ACDC data, patient split IDs, caches, or checkpoints. Tests marked `data_dependent` are excluded by default and require the documented local inputs.

## Changes to research behavior

Changes to preprocessing, metrics, model behavior, patient splitting, or evaluation protocol should include tests and documentation. Do not overwrite existing checkpoints, validation reports, or figures; use a distinct run/output directory and preserve the previous artifacts.

## License status

The original project source code is All Rights Reserved under the root `LICENSE`. Contributions do not grant a license to project code, ACDC, model weights, or third-party components. Coordinate proposed contributions with the project owner before submitting them.
