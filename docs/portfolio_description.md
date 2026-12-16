# Portfolio and graduate-application copy

## Graduate application description (192 words)

I developed a cardiac MRI segmentation research pipeline using the ACDC challenge dataset to delineate the right ventricle, left ventricular myocardium, and left ventricle. The project combines NIfTI preprocessing, verified ED/ES annotations, deterministic patient-level partitioning, a configurable four-class 2D PyTorch U-Net, and a local Streamlit inference interface. To prevent patient leakage, I split the 100-patient annotated training cohort into 80 training and 20 validation patients, stratified across five diagnostic groups, and excluded the 50-patient official testing cohort from model development and checkpoint selection. The best model was selected using validation macro Dice after 20 epochs on an Apple M1 system. On the validation patients, mean Dice was 0.811 for RV, 0.820 for myocardium, and 0.915 for LV. Surface distances were computed using pipeline-recorded spacing, but their millimeter interpretation is unverified because the NIfTI files have inactive qforms, conflicting sform and pixdim scales, and unknown spatial units. The project includes automated checks, experiment configuration, run logging, and research documentation. Validation informed checkpoint selection, official test evaluation is permitted according to project-owner correspondence but remains pending geometry clarification, and the prototype is not clinically validated. ACDC attribution and non-commercial terms are documented.

## CV entry

**Cardiac MRI Segmentation with ACDC — Research Software Project**

- Built an affine-aware preprocessing pipeline, deterministic patient-level 80/20 split, configurable four-class PyTorch U-Net, and Streamlit inference application for RV/MYO/LV segmentation.
- Trained for 20 epochs on 80 ACDC training patients; reported validation-only Dice of 0.811 (RV), 0.820 (MYO), and 0.915 (LV). Surface-distance outputs exist, but their physical units are unverified. Kept the official test cohort isolated; no independent test or clinical performance is claimed.
- Added automated tests, reproducible configuration/logging, dataset audit documentation, and a non-commercial license/citation review.

## Portfolio figure captions

Use these captions only with the locally generated validation figures after confirming ACDC-derived figure redistribution is permitted:

1. **Validation performance summary.** Patient-level Dice scores for the 20-patient validation partition (dots), with mean ± sample standard deviation (diamond and whisker), and recorded-pipeline ASSD/HD95 values over 40 annotated ED/ES validation frames. The surface-distance physical units are unverified. The epoch-20 checkpoint was selected by validation macro foreground Dice. These are validation results; the official testing cohort was not evaluated.
2. **Training history.** Recorded training and validation losses and validation macro foreground Dice across 20 epochs for the fixed Phase 4 run. Checkpoint selection used the validation partition; curves do not represent independent test performance.
3. **Qualitative validation example.** MRI slice, reference annotation, and model prediction from a validation patient. The visual is a validation example, not an independent test or clinical assessment. Do not include this patient-derived figure in a public repository until redistribution and de-identification requirements are confirmed.

## GitHub readiness checklist

### Ready as source, subject to final review

- [ ] Python source, tests, `pyproject.toml`, `requirements.txt`, and project configuration.
- [ ] Sanitized README, setup/methodology/application docs, portfolio copy, and citation.
- [ ] Validation result table and figure captions, clearly labelled validation only.
- [ ] Confirm all local outputs are ignored and inspect staged content before any commit.

### Keep local/private

- [ ] ACDC ZIP, extracted source data, processed caches, NIfTI/DICOM files.
- [ ] Dataset audit/manifests containing patient-specific records or local paths.
- [ ] `.venv`, model checkpoints, training logs, cache files, temporary uploads, credentials.
- [ ] Patient-level qualitative figures unless dataset-derived redistribution is explicitly allowed.
- [ ] Any report with personally identifying information, machine usernames, or local absolute paths.

### External authorization or decision still needed

- [ ] Resolve the NIfTI geometry convention before the permitted non-commercial official test evaluation; no such evaluation has been run.
- [ ] Apply the reported model-weight permission only with CC BY-NC-SA 4.0 attribution, non-commercial, and ShareAlike terms; do not redistribute original dataset files.
- [ ] Confirm permission for patient-specific figures and other derived materials separately; resolve NIfTI geometry before test evaluation.
- [ ] Review and stage the intended public file set; no commit or push has been made.
