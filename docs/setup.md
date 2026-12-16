# Environment setup record

## Verified machine

- Device: Apple M1 MacBook Air
- Architecture: ARM64
- macOS: 27.0
- Memory: 8 GB unified memory
- Isolated interpreter: Python 3.11.18 in repository-local `.venv/`
- Virtual environment: repository-local `.venv/`
- System Python was not modified.

## Compatibility and installed versions

All required packages installed using published macOS ARM64-compatible wheels in this environment. Import and version checks were run from `.venv`.

| Package | Version | Import check | Notes |
|---|---:|---|---|
| PyTorch | 2.15.0 | Passed | MPS compiled and available (`torch.backends.mps.is_built()` and `is_available()` both true) |
| MONAI | 1.6.2 | Passed | Core package import passed |
| NumPy | 2.4.6 | Passed | ARM64 wheel |
| SciPy | 1.17.1 | Passed | ARM64 wheel |
| Matplotlib | 3.11.2 | Passed | Import passed; first import built the font cache |
| NiBabel | 5.5.0 | Passed | Import passed |
| SimpleITK | 2.5.8 | Passed | CPython 3.11 ABI3 macOS ARM64 wheel |
| Streamlit | 1.68.0 | Passed | Import passed |
| pytest | 9.2.0 | Passed | Import passed |

`python -m pip check` reported no broken requirements. Exact versions for all installed packages are recorded in `requirements-lock.txt`; requested/direct dependencies are pinned in `requirements.txt`.

## Recreate the environment

The following uses the Homebrew-managed Python 3.11 formula and does not replace macOS system Python:

```bash
python3 --version  # must report Python 3.11.x
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
```

Use a Python 3.11 interpreter available on your system. The `python3` command
must resolve to Python 3.11 before creating the environment; if it resolves to
another version, select your installed Python 3.11 interpreter and use it for
the `-m venv` command. Virtual-environment activation syntax varies by shell;
for example, POSIX shells use `source .venv/bin/activate`, while Windows
PowerShell uses `.venv\\Scripts\\Activate.ps1`.

To recreate the full resolved dependency set on the same platform:

```bash
python -m pip install -r requirements-lock.txt
```

Verify the requested modules and Apple GPU backend:

```bash
python - <<'PY'
import platform, sys
import torch, monai, numpy, scipy, matplotlib, nibabel, SimpleITK, streamlit, pytest
print('Python:', sys.version.split()[0], platform.machine())
for module in (torch, monai, numpy, scipy, matplotlib, nibabel, SimpleITK, streamlit, pytest):
    print(module.__name__, getattr(module, '__version__', 'unknown'))
print('MPS built:', torch.backends.mps.is_built())
print('MPS available:', torch.backends.mps.is_available())
PY
python -m pip check
```

## Compatibility notes

- This environment is native ARM64; no Rosetta translation was used.
- PyTorch exposes Apple's MPS backend in this build. This verifies backend availability only; no model operation or training was run.
- The Mac has 8 GB unified memory. Treat larger 3D workloads as potentially memory constrained; evaluate any training plan separately before starting it.
- The package set was verified on the current macOS/Python combination. Recheck wheels and dependency constraints before changing Python, macOS, or package versions.
- Dataset acquisition was not performed during Phase 1. Access is through the official [Human Heart Project page](https://humanheart-project.creatis.insa-lyon.fr/database/); its current registration and terms must be reviewed by the researcher.

## Dataset preparation (optional)

Obtain ACDC through the official access process, review the license terms, and extract it locally so the training files are under `data/ACDC/database/training/`. Do not commit the archive or extracted data. From the project root, regenerate the deterministic training/validation split and ED/ES preprocessing cache with:

```bash
python scripts/create_patient_split.py --seed 1337 --validation-fraction 0.2
python scripts/prepare_dataset.py
```

The generated `configs/patient_split.json` contains dataset-derived patient IDs and is intentionally ignored by Git. Split generation prints only training/validation counts, the seed, and a sanitized output location; it never prints patient IDs. A custom split JSON written inside the project must have `split` in its filename so the recursive `.gitignore` rule excludes it. Keep custom outputs outside the repository local and private. The preprocessing script reads only the `training` subdirectory. It does not use `database/testing`. The project owner reports written permission for non-commercial evaluation of the supplied official test images and masks. No test evaluation has been run because NIfTI physical geometry remains unresolved; do not proceed until the convention is authoritatively clarified. Test data remain excluded from training, tuning, and checkpoint selection.
