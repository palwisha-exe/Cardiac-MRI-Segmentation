# Cardiac MRI Segmentation

A reproducible research pipeline and synthetic-only portfolio application for segmenting the right ventricle (RV), left ventricular myocardium (MYO), and left ventricle (LV) in cardiac MRI. This project uses the ACDC dataset and a compact four-class 2D PyTorch U-Net.

> **Research status:** The scores below are validation results from 20 patients in the ACDC training cohort. The validation partition selected the checkpoint. **No official test inference or test performance evaluation has been completed.** NIfTI spatial geometry remains unresolved, so physical spacing and surface distances are not verified. This prototype is **not clinically validated** and must not be used for diagnosis or treatment.

## Research objective

This project implements a patient-level separated, configurable cardiac MRI segmentation workflow, records its settings and outcomes, and provides a synthetic-only Streamlit portfolio demo. It is an engineering and reproducibility project, not a new segmentation architecture or a claim of state-of-the-art performance.

## Features

- Training-only ACDC dataset preparation for annotated ED/ES frames.
- Deterministic, pathology-stratified 80/20 patient-level training and validation split.
- Configurable 2D U-Net with four labels: background 0, RV 1, MYO 2, LV 3.
- Cross-entropy plus foreground soft Dice loss, synchronized geometric/intensity augmentation, logging, and checkpoint selection by validation macro Dice.
- Dice, IoU, sensitivity, and precision calculated per patient and averaged across patients.
- Streamlit portfolio page with a generated synthetic illustration and verified public model-package metadata.
- Synthetic default tests that run without the private ACDC archive, processed cache, patient split, or checkpoint.

## Method summary

The Phase 4 experiment used the 100-patient ACDC training cohort. Patients were split once: 80 for gradient updates and 20 for validation and checkpoint selection, with seed 1337. All slices and both annotated cardiac phases for a patient remained in that patient's partition. The official 50-patient testing cohort was not used for training, validation, checkpoint selection, inference, or performance reporting. Earlier integrity and geometry audits inspected test-file presence and metadata; no test predictions or performance metrics were generated.

The preprocessing code canonicalizes image/mask pairs using NiBabel's selected affine, resamples in-plane toward a configured spacing value of 1.4, pads to 384 × 384 without cropping, and scales nonzero intensities using p1–p99. **The source annotated NIfTI files have inactive qforms, active sform scales that differ from pixdim, and unknown spatial units. The configured spacing is not verified to be millimeters.** Training and validation used the same preprocessing convention, but physical geometry correctness is unresolved.

The Phase 4 model used a base width of 8 and depth of 3 (channels 8/16/32/64), GroupNorm and SiLU convolution blocks, max-pooling, bilinear decoder upsampling, and skip connections. Training used AdamW (learning rate 3×10⁻⁴, weight decay 1×10⁻⁴), batch size 1, float32 MPS on Apple M1, and cross-entropy plus foreground soft Dice loss. The saved run completed 20 epochs; epoch 20 was selected by validation macro foreground Dice.

## Verified validation results

| Structure | Patient-mean Dice |
|---|---:|
| RV | 0.8112 |
| MYO | 0.8202 |
| LV | 0.9147 |
| Macro foreground | 0.8487 |

These are patient-mean **validation** results over 20 patients in the ACDC training cohort. Validation selected the checkpoint, so these are not an independent generalization estimate. No official test metrics are available. Surface-distance values are not reported here because their physical millimeter interpretation is unverified.

The project owner reports written permission from Professor Pierre-Marc Jodoin (Université de Sherbrooke) for publication of aggregate metrics and segmentation figures with attribution, with only a few illustrative raw ACDC image examples. No figures are included in this initial source-only file proposal. Any later figure selection must follow that limit and must not expose patient identifiers or redistribute dataset files.

## Dataset access, attribution, and use conditions

Obtain ACDC through the [official Human Heart Project access page](https://humanheart-project.creatis.insa-lyon.fr/database/) and review its registration and terms. The supplied dataset terms identify CC BY-NC-SA 4.0 and restrict use to non-commercial scientific research. **Do not redistribute the original ACDC archive, images, or masks.**

The project owner reports written permission by email from Professor Pierre-Marc Jodoin (Université de Sherbrooke): non-commercial test-cohort research evaluation is permitted; aggregate metrics and segmentation figures may be published with attribution; only a few illustrative raw ACDC image examples may be shown; and model weights may be shared for non-commercial research under CC BY-NC-SA 4.0 with dataset and paper citations. This email does not change the dataset's underlying license or permit dataset redistribution. No commercial permission is claimed. Test inference has not occurred and remains pending a technically defensible resolution of the NIfTI geometry issue. Weights are not part of this initial source-only file proposal; if distributed later, they must carry CC BY-NC-SA 4.0.

Required citation:

> O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al. “Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?” *IEEE Transactions on Medical Imaging*. 2018;37(11):2514–2525. [doi:10.1109/TMI.2018.2837502](https://doi.org/10.1109/TMI.2018.2837502).

See [Dataset and License](docs/DATASET_AND_LICENSE.md) and [Third-party notices](THIRD_PARTY_NOTICES.md). The ACDC dataset may not be redistributed. The original project source code is **All Rights Reserved** under the root [`LICENSE`](LICENSE): without the copyright holder's prior written permission, no copying, modification, distribution, sublicensing, or commercial use is permitted, except where applicable law provides otherwise. This code notice does not apply to ACDC, model weights, or third-party components. Any model weights shared later must be licensed separately under CC BY-NC-SA 4.0 as required by the reported written permission.

## Installation

Python 3.11 is required. On Apple Silicon, install a compatible PyTorch build to enable MPS; elsewhere, the pipeline can use CPU when configured accordingly.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
```

Run the clean default test suite:

```bash
python -m pytest -q
```

The direct dependency file is pinned to versions verified in the original Apple M1 environment. `requirements-lock.txt` captures a fuller platform-specific resolution; check package availability for your OS and architecture before using it.

## Prepare data and train a new experiment

After obtaining ACDC through its official access process, place the extracted training cohort under `data/ACDC/database/training/`. The preparation and split scripts accept only the ACDC `training` cohort. They do not use the official testing cohort. Do not place the original archive, extracted data, patient manifests, or split IDs in Git.

```bash
python scripts/create_patient_split.py --seed 1337 --validation-fraction 0.2
python scripts/prepare_dataset.py
python scripts/train.py \
  --config configs/training.json \
  --split configs/patient_split.json \
  --manifest data/processed_acdc/manifest.csv \
  --run-dir artifacts/runs/<new-unique-run-name>
```

Use a new, empty run directory. Training settings can be changed in a separate config file; do not overwrite the historical Phase 4 run. `configs/training_m1_phase4.json` records that historical M1 experiment and specifies MPS. The split file contains dataset-derived patient IDs and is Git-ignored.

To recalculate validation metrics for a completed run, with its saved checkpoint, split, and processed cache available:

```bash
python scripts/evaluate_validation_checkpoint.py artifacts/runs/<run-name>
```

This evaluates only the saved validation IDs; it is not official test evaluation. The command refuses to overwrite an existing patient-wise report. See the [reproducibility guide](docs/REPRODUCIBILITY_GUIDE.md) and [methodology](docs/methodology.md) for details and limitations.

## Launch the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

The app is synthetic-demo-only: it has no MRI uploader and does not run predictions on real images. It downloads the sanitized Safetensors package anonymously from Hugging Face, verifies the manifest SHA-256, and strictly loads the declared U-Net architecture. The generated illustration is not MRI data, a ground-truth label, or a model prediction. Real-image inference remains disabled while NIfTI geometry is unresolved. See [application instructions](docs/application.md).

### Streamlit Community Cloud deployment settings

For a future deployment, choose:

- Repository: `palwisha-exe/Cardiac-MRI-Segmentation`
- Branch: `main`
- Main file path: `app/streamlit_app.py`
- Python version: `3.11`
- Dependency file: `app/requirements.txt`

Community Cloud checks for a dependency file beside the entrypoint before using a repository-root dependency file. The app-scoped file contains only runtime packages for the synthetic demo and public model verification. No Hugging Face token or Streamlit secrets are needed because the model repository is public and downloads are anonymous. The deployed app remains synthetic-demo-only; real patient MRI upload and inference are disabled. Linux/Community Cloud installation has not yet been validated.

## Limitations

- Validation used 20 patients and was used for checkpoint selection and early stopping; performance may be optimistic.
- There is one patient-level split, one baseline model, no matched benchmark comparison, and no external validation.
- The model is 2D and processes slices independently; it does not model 3D or temporal continuity.
- Cross-entropy includes zero-padded background pixels; the influence of padding/class imbalance has not been isolated.
- NIfTI qform/sform/pixdim and spatial units conflict. Physical spacing, surface distances, and geometry-derived measurements are unverified.
- No official test inference, clinical validation, or clinical utility study has been completed.
- Patient-specific and aggregate figures, checkpoints, and dataset-derived records are not part of the initial release.

The [model card](docs/MODEL_CARD.md) and [reproducibility guide](docs/REPRODUCIBILITY_GUIDE.md) provide additional details. The project-specific permission allows model-weight sharing under CC BY-NC-SA 4.0, but weights remain outside this initial source-only proposal. The independent test evaluation is authorized for non-commercial research but remains blocked until a defensible geometry policy is established.

## Project structure

```text
app/                 Streamlit application
configs/             Reusable preprocessing and training configurations
docs/                Setup, methodology, model card, and data-use documentation
scripts/             Dataset preparation, training, validation, and synthetic checks
src/cardiac_mri_seg/ Data, model, training, metrics, and inference modules
tests/               Automated synthetic/default and marked data-dependent tests
data/                Local dataset/cache only; ignored by Git
artifacts/           Local checkpoints and run outputs only; ignored by Git
reports/             Local research/audit outputs only; ignored by Git
manuscript/          Local manuscript and patient-linked figure references; ignored by Git
```

## Citation

For the ACDC dataset, cite Bernard et al. as listed above and follow the [official ACDC page](https://www.creatis.insa-lyon.fr/Challenge/acdc/). To cite the software project, see [`CITATION.cff`](CITATION.cff). The original source-code terms are stated in [`LICENSE`](LICENSE); third-party components retain their own licenses.

## Repository description and topics

Suggested description: **Reproducible 2D U-Net research pipeline for ACDC cardiac MRI segmentation, with patient-level validation and a local Streamlit demo.**

Suggested topics: `cardiac-mri`, `medical-image-segmentation`, `pytorch`, `unet`, `biomedical-engineering`, `acdc-dataset`, `research-reproducibility`.
