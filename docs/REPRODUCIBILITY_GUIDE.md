# Reproducibility Guide

This guide describes the existing Phase 4 training and validation workflow from source and saved run records. It does not claim bitwise-identical results across machines. The original data, derived cache, patient ID split, logs, and weights are local-only and are not included in this repository.

## Reproduction boundary

- Input: ACDC training cohort only, under `data/ACDC/database/training/`.
- Annotation selection: each patient's ED and ES frames from `Info.cfg` and their matching `_gt` labels.
- Split: 80 training / 20 validation patients, patient-level and stratified by the five `Info.cfg` pathology groups. The split seed is 1337. All phases and slices of one patient remain together.
- Training updates: the 80 training patients only.
- Model selection and validation: the 20 held-out patients only, by macro foreground patient-mean Dice.
- Official test cohort: no use in training or checkpoint selection; no official test inference has been run. The project owner reports permission for one non-commercial scientific evaluation, but that evaluation remains pending geometry clarification.

The saved explicit split is `configs/patient_split.json`, ignored by Git because it contains dataset-derived patient IDs. It is produced deterministically by `scripts/create_patient_split.py`; do not regenerate it over an existing split when reproducing the historical run. Retain the original split and verify its hash/IDs locally.

## Environment recorded for Phase 4

The run-start log records macOS 27.0 ARM64 on an Apple M1 MacBook Air with 8 GB unified memory and Python 3.11.18. Recorded package versions were PyTorch 2.15.0, MONAI 1.6.2, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2, NiBabel 5.5.0, SimpleITK 2.5.8, and Streamlit 1.68.0. See `requirements.txt` for pinned direct dependencies and `requirements-lock.txt` for the captured resolved environment. A different platform or version may produce numerical differences.

Create a Python 3.11 environment and install dependencies as described in [setup.md](setup.md):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
```

## Data preparation and split

Obtain ACDC through its official access process and comply with its non-commercial scientific-research conditions and citation requirement. Do not redistribute the source archive or extracted data. The project owner reports written permission from Professor Pierre-Marc Jodoin for non-commercial test-cohort research evaluation, attributed publication of aggregate metrics and segmentation figures (only a few illustrative raw ACDC examples), and model-weight sharing under CC BY-NC-SA 4.0 with dataset and paper citations. This permission does not change the dataset license or permit dataset redistribution. The test cohort remains unevaluated; inference is on hold until a defensible geometry policy is established. Do not place original data or patient-level files in Git.

The preprocessing config is `configs/preprocess.json`: selected source `training` only, ED/ES frames, canonical RAS orientation, target in-plane spacing configuration 1.4, 384×384 canvas, labels 0 background / 1 RV / 2 MYO / 3 LV. The implementation uses NiBabel's selected affine, image linear interpolation, label nearest-neighbor interpolation, symmetric zero padding (no crop), and foreground p1–p99 intensity scaling. It stores float16 images and uint8 labels in the local processed cache. Run only after verifying the input archive and ensuring the output does not already exist:

```bash
python scripts/create_patient_split.py --seed 1337 --validation-fraction 0.2
python scripts/prepare_dataset.py
```

**Geometry qualification:** the Phase 10A header audit found inactive qform, active sform scales that differ from pixdim, and unknown spatial units. Therefore, the physical millimeter interpretation of the spacing used by this established pipeline is unresolved. The commands above reproduce the recorded software convention; they do not independently establish that convention as correct physical geometry. Do not silently substitute qform, pixdim, or another affine.

## Phase 4 training configuration

The source config is `configs/training_m1_phase4.json`; the frozen run copy is `artifacts/runs/acdc_unet_phase4_20261214/config.json` (local and ignored). Key settings:

| Setting | Recorded value |
|---|---|
| Seed | 1337 |
| Model | 2D U-Net, 1 input channel, 4 classes, base channels 8, depth 3 |
| Input | 384×384, float32 |
| Device / batch / workers | MPS / 1 / 0 |
| Optimizer | AdamW, learning rate 0.0003, weight decay 0.0001 |
| Loss | Cross-entropy + foreground Dice, weights 1.0 each |
| Epoch limit / patience | 20 / 5 |
| Selection | Maximize validation macro foreground patient-mean Dice |
| Augmentation | ±10° rotation; scale 0.95–1.05; horizontal and vertical flips p=0.5; intensity scale 0.9–1.1; shift −0.05–0.05 |

If intentionally running a new experiment, select a new, unique output run directory and use the saved split. Do not overwrite `artifacts/runs/acdc_unet_phase4_20261214/`:

```bash
python scripts/train.py \
  --config configs/training_m1_phase4.json \
  --split configs/patient_split.json \
  --run-dir artifacts/runs/<new-unique-run-name>
```

For the original Phase 4 result, do not rerun training: use the preserved checkpoint and saved records. The actual run completed 20 epochs in 2,622 seconds, selected epoch 20, and did not trigger early stopping. Checkpoint SHA-256: `9222ef47ab8cbf169a2af52afa297983bcc01019ebb5b7e899817e964b21f5d5`.

## Validation protocol and saved results

Validation is patient-disjoint and uses only the 20 IDs from the saved split. The trainer evaluates after each epoch and selects by macro foreground Dice. The saved epoch-20 overlap results are in the local `validation_metrics.json`; surface outputs are in `validation_surface_metrics.json`. Those surface values are labeled millimeters by the pipeline output, but that physical unit has not been verified because of unresolved source geometry. Do not present them as confirmed millimeter performance.

The validation table and metric definitions are in [the model card](MODEL_CARD.md). These are validation-only scores and not independent test performance. A separately authorized official test evaluation is pending geometry clarification and must not be used for tuning, selection, or model changes.

## Safe checks

The default pytest configuration excludes tests marked `data_dependent`. The default synthetic suite needs no patient split, dataset, processed cache, or checkpoint:

```bash
python -m pytest -q
```

This command tests software behavior; it does not reproduce model performance. The explicitly marked data-dependent checks need the local audited dataset/cache/split/checkpoint and should only be run within their declared scope. The app smoke test loads the actual checkpoint and performs synthetic inference; running it is not required to reproduce the saved training/validation results.

## Saved artifacts and privacy

The local run directory contains `best.pt`, `latest.pt`, epoch history, JSONL logs, frozen config, validation metrics, and figures. These files are ignored by Git. The best checkpoint is the Phase 4 model referenced by the app. Never include source data, extracted or processed data, patient IDs, absolute local paths, or validation patient-level records in public documentation. The project-specific permission allows attributed publication of aggregate metrics and segmentation figures, with only a few illustrative raw ACDC image examples; it also permits weight sharing under CC BY-NC-SA 4.0. This initial source-only release proposal continues to omit weights and patient-level outputs. Original ACDC data must never be redistributed.

## Known reproducibility limitations

- The project records versions, seeds, split, configs, checkpoint, and metrics, but Apple MPS operations may not be bitwise deterministic across software/hardware versions.
- The local data archive and cache are not part of the repository; a new researcher needs authorized ACDC access and must prepare a local copy.
- The current geometry convention is encoded consistently in training and validation software, but the source files' physical scale/unit interpretation is unresolved.
- Validation selected the checkpoint, so it is not an unbiased final generalization estimate.
- No official testing evaluation, external cohort evaluation, or clinical validation has been completed.

## Attribution

O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al. “Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?” *IEEE Transactions on Medical Imaging*, 37(11), 2514–2525, 2018. [doi:10.1109/TMI.2018.2837502](https://doi.org/10.1109/TMI.2018.2837502).
