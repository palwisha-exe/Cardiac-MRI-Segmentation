# Cardiac MRI Segmentation: methodology and experimental record

## Phase 3: scope and data boundary

The pipeline starts from the already audited `data/ACDC/database/training` tree. It enumerates patient folders under that directory only and reads the ED/ES frame numbers from each patient's `Info.cfg`. It does not scan, load, or use `database/testing`. The saved split contains 80 training and 20 validation patients; each of the five pathology groups contributes 16/4 patients. All slices and both phases for a patient stay in the same partition.

The archive supplied in this project includes masks under both archive cohorts. Their presence does not make the official testing cohort available for model development: its IDs and files remain out of the split and all training inputs. The project owner reports written permission from Professor Pierre-Marc Jodoin for non-commercial evaluation of the test images and masks, but evaluation is still pending because the source NIfTI geometry is unresolved. Do not use test data for tuning, selection, or training. Any future write-up must disclose use of the official test cohort.

## Preprocessing

`configs/preprocess.json` controls the source training directory, processed-cache directory, target in-plane spacing, output canvas, and label convention. `scripts/prepare_dataset.py` reads only each patient's ED/ES annotated frame and corresponding `_gt` mask, never the 4D sequence or unannotated cine frames.

For each image/mask pair, the preprocessing function:

1. Reads the NIfTI arrays and affine metadata with NiBabel, verifies equal shapes and numerically matching affines, and rejects non-3D inputs or non-integer/unrecognized mask labels.
2. Reorients both volumes to closest canonical RAS orientation using their NIfTI transforms. The same operation is applied to image and label; no axis orientation is inferred from array shape alone.
3. Resamples only the first two (in-plane) axes toward the configured 1.4 spacing value: linear interpolation for MR intensity and nearest-neighbour for segmentation. The through-plane axis and its selected-affine spacing are retained because the scans have anisotropic, sometimes gapped, slice geometry. Since interpolation output dimensions are integer-rounded, the resulting effective spacing is computed and stored. The configuration and cache field names use millimeter terminology, but the Phase 10A audit found unknown units and conflicting header geometry; physical millimeter interpretation remains unverified.
4. Fits each volume into a 384×384 canvas by symmetric zero padding. The earlier field-of-view audit reported a maximum of 480 mm and an approximate 538 mm canvas at the configured 1.4 spacing; these are selected-affine-derived estimates and are not verified physical measurements under the unresolved geometry. If a future case exceeds the canvas, preprocessing stops with an error instead of silently cropping anatomy. The padding amount and transformed output affine are saved in each cache's metadata.
5. Scales finite nonzero image voxels between their first and 99th percentiles to [0,1], retains zero background, and stores the image as float16 and labels as uint8 in compressed per-frame NPZ files.

The originals under `data/ACDC` are read-only inputs by convention and are excluded from Git. Derived caches are written to ignored `data/processed_acdc/`. Per-frame metadata and source paths are retained in the cache, while the CSV manifest records patient, phase, source pair, output dimensions, and observed labels.

## Patient split and reproducibility

`configs/patient_split.json` was generated with seed 1337 from the 100 training patient folders only. Split assignment is deterministic, sorted before serialization, stratified by the pathology group in `Info.cfg`, and stored as explicit patient IDs. It contains no testing IDs and declares `official_testing_patient_ids_used` as empty. `load_patient_split` rejects overlapping IDs or metadata that fails the cohort boundary. Regenerate only deliberately with `scripts/create_patient_split.py`; changing the split invalidates direct comparability with a future run.

Training seeds Python, NumPy, and PyTorch before model creation and data iteration; the data loader has a seeded generator, zero workers, no pinned memory, and batch size one by default. Exact bitwise reproducibility is not guaranteed across PyTorch versions, hardware, or all Apple MPS operators. The run-start JSONL record and checkpoint capture the full training configuration, preprocessing configuration, split IDs, random seed, device, software versions, and model settings.

## Model and optimization

`UNet2D` is a configurable encoder-decoder U-Net with two 3×3 convolution, GroupNorm, and SiLU operations per block; max-pooling in the encoder; bilinear upsampling with skip connections; and a 1×1 four-class output head. Defaults are one input channel, four classes, base width 16, and depth four. GroupNorm avoids small-batch BatchNorm instability. The model returns raw logits; softmax is used only where probabilities or metrics are needed.

The loss is multiclass cross-entropy plus foreground-only soft Dice loss. This preserves the ordinary pixelwise classification signal and adds overlap pressure for the three foreground structures. Training augmentation applies small in-plane rotation and scale, synchronized to labels with bilinear image/nearest label interpolation, plus intensity jitter and configured axis flips. Augmentation is disabled for validation.

The conservative Mac defaults are MPS when available, batch size 1, zero data-loader workers, float32 compute, and no pinned memory. The processed cache stores float16 to reduce disk and page-cache pressure; batches are converted to float32 before model execution. A CPU fallback is automatic. No CUDA, mixed precision, or full-volume 3D model is assumed.

## Evaluation metrics and empty structures

Metrics derive from a four-class confusion matrix. Dice, IoU, sensitivity (recall), and precision are reported for RV, MYO, and LV; background is excluded from the foreground macro average. Validation aggregation first pools pixels per patient, then averages patient-level class metrics so patients contribute equally despite differing slice counts. When a class is absent from a patient's ground truth, sensitivity and precision may be undefined and are excluded from their corresponding mean. If both prediction and ground truth are empty, Dice and IoU are defined as 1; if only one is empty, overlap is 0. Counts are retained for auditability.

The synthetic smoke test verifies pipeline execution only. Actual real-data validation results from Phase 4 are reported separately below; no synthetic metric is presented as a research result.

## Running the pipeline

From the repository root, with `.venv` active:

```bash
python scripts/create_patient_split.py
python scripts/prepare_dataset.py
python scripts/train.py --config configs/training_m1_phase4.json --split configs/patient_split.json --run-dir artifacts/runs/<new-unique-run-name>
python scripts/evaluate_validation_checkpoint.py artifacts/runs/<new-unique-run-name>
```

The real-data training command uses only the approved train/validation split and writes a new run directory. Use a new, empty path; the trainer refuses to overwrite a populated directory. The small end-to-end verification is separate:

```bash
python scripts/smoke_train.py
python -m pytest -q
```

The smoke test creates synthetic NIfTI cases in a temporary directory, runs preprocessing, patient splitting, dataset loading, one CPU epoch, validation, and checkpoint reload, and removes all temporary files afterward.

## Phase 4: real-data training experiment

### Cohorts and leakage controls

The run used `configs/patient_split.json`, with seed 1337 and 80 training patients (1,506 2D slices) for gradient updates and 20 validation patients (396 slices) for checkpoint selection and validation metrics. The saved lists are disjoint and cover the 100 official training patients; split stratification is 16/4 per pathology group. The preprocessing manifest used for this run contains only the official training cohort. The training pipeline and validation evaluator load no files from `data/ACDC/database/testing`; the training run records zero test patients used for training or checkpoint selection. The earlier Phase 2 archive-integrity audit inspected archive contents and metadata, but no test inference or quantitative performance evaluation was performed. These validation results must not be described as test performance.

### Resource benchmark and fixed settings

The host is an Apple M1 MacBook Air with 8 GB unified memory. Before training, a disposable model performed one bounded throughput probe on actual slices from the authorized training and validation partitions at the existing 384×384 input geometry. With MPS, batch 1, base width 8, and depth 3, the 24-slice train probe took 2.70 s (0.113 s/slice), and the 24-slice validation probe took 0.73 s (0.030 s/slice). The process maximum RSS during that benchmark was 462,405,632 bytes and MPS driver allocation was 189,431,808 bytes. Extrapolation estimated about 3.0 minutes per full epoch and 60 minutes for 20 epochs. This benchmark model was discarded and did not produce the final checkpoint.

The actual run used MPS, batch size 1, zero workers, float32, 384×384 images, U-Net base width 8/depth 3, AdamW at 3×10⁻⁴ with weight decay 10⁻⁴, Dice plus cross-entropy loss, and the existing training augmentation. The seed was 1337. These settings are frozen in `configs/training_m1_phase4.json` and copied with the final run metadata. There was no mixed precision, gradient accumulation, or test-cohort use.

The run-start record captured Python 3.11.18, PyTorch 2.15.0, NumPy 2.4.6, MONAI 1.6.2, SciPy 1.17.1, Matplotlib 3.11.2, NiBabel 5.5.0, SimpleITK 2.5.8, and Streamlit 1.68.0. The exact platform string and all versions are preserved in `logs/training.jsonl` and the checkpoint metadata.

### Checkpoint selection and stopping

The run completed 20 epochs in 2,622.0 seconds (43 min 42 s); it reached the configured epoch cap, so early stopping did not activate. Best checkpoint selection maximized validation macro foreground Dice. Epoch 20 was the best and final checkpoint. Training loss moved from 1.5469 (epoch 1) to 0.2522 (epoch 20); validation loss moved from 0.9917 to 0.2353. Validation macro foreground Dice moved from 0.2830 to 0.8487. Process maximum RSS for the run was 721,616,896 bytes; MPS driver allocated memory at process end was 189,431,808 bytes. The OS memory-pressure tool reported 27–38% free in snapshots during the run; this is not a continuous peak measurement.

The unique local run directory is `artifacts/runs/acdc_unet_phase4_20261214/`. It contains `config.json`, `logs/training.jsonl`, `history.json`, `run_summary.json`, `checkpoints/best.pt`, `checkpoints/latest.pt`, `validation_metrics.json`, `validation_metrics_patientwise.json`, `training_curves.png`, and `validation_visualization.png`. The best and latest checkpoints are separate. No pre-existing checkpoint was present or overwritten.

### Validation results

Metrics are computed per patient after pooling that patient's annotated slices, then averaged across the 20 validation patients. The table reports means at the selected epoch 20 checkpoint. Values are real validation measurements and are not test results.

| Class | Dice | IoU | Sensitivity | Precision |
|---|---:|---:|---:|---:|
| RV | 0.8112 | 0.6965 | 0.8986 | 0.7562 |
| MYO | 0.8202 | 0.7076 | 0.8436 | 0.8004 |
| LV | 0.9147 | 0.8518 | 0.9321 | 0.9026 |
| Macro foreground | 0.8487 | 0.7520 | 0.8914 | 0.8197 |

`validation_metrics_patientwise.json` includes the metric counts and each validation patient's class-wise metrics. `training_curves.png` plots actual epoch losses and validation Dice. `validation_visualization.png` compares the best checkpoint's actual prediction with the matching held-out validation annotation on a validation MRI slice.

### Verification and limitations

After training, the full automated suite passed: 13 tests. The independent patient-wise validation report was recomputed from `best.pt` using the validation IDs only. No independent test evaluation has been run. This is a 2D slice baseline trained on a modest dataset; it does not establish generalization to external scanners, cohorts, or clinical use. Run completion, metrics, settings, and hardware measurements are recorded in the local run outputs. Source code changes after the run expanded per-patient metric serialization and added a reproducible validation-report script; they do not change checkpoint weights or the training history.

## Dataset terms and citation

The supplied archive's `data/ACDC/database/LICENSE_TERMS.md` states CC BY-NC-SA 4.0 with an additional restriction to non-commercial scientific research. The project owner reports written permission by email from Professor Pierre-Marc Jodoin allowing non-commercial official test evaluation, attributed publication of aggregate metrics and segmentation figures (with only a few illustrative raw ACDC image examples), and model-weight sharing under CC BY-NC-SA 4.0. The email does not change the dataset license or permit redistribution of original ACDC data. Apply attribution, non-commercial, and ShareAlike terms to permitted weight sharing. The correspondence is not included in this repository. Original project source code is All Rights Reserved under the root `LICENSE`; third-party components and dataset materials are governed by their own terms.

Required citation: O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al., “Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?”, *IEEE Transactions on Medical Imaging*, vol. 37, no. 11, pp. 2514–2525, 2018. DOI: [10.1109/TMI.2018.2837502](https://doi.org/10.1109/TMI.2018.2837502).

This is a research prototype, not a medical device or clinical decision system. ACDC is a small, single-challenge dataset with heterogeneous acquisition geometry; generalization beyond its cohorts is not established.

## Phase 6: final validation-only evaluation

The dataset-specific terms specify CC BY-NC-SA 4.0 and limit use to non-commercial scientific research. The project owner reports written permission from Professor Pierre-Marc Jodoin for non-commercial test evaluation, attributed publication of aggregate metrics and segmentation figures (only a few illustrative raw ACDC image examples), and model-weight sharing under CC BY-NC-SA 4.0. This permission does not change the underlying dataset license and does not permit dataset redistribution. The pre-evaluation review stopped before inference because the NIfTI unit code and affine-derived spacing conflict with header pixdim values. Validation remains the only verified performance evaluation. See the [model card](MODEL_CARD.md), [reproducibility guide](REPRODUCIBILITY_GUIDE.md), and [dataset and license notes](DATASET_AND_LICENSE.md) for the public-safe project summary; detailed patient-level audit material remains local and is not linked here.

Using the unchanged epoch-20 checkpoint, the saved validation report was confirmed against the 20-patient validation split. The existing patient-level overlap values remain unchanged. A new script, `scripts/evaluate_validation_surfaces.py`, evaluated those patients over 40 ED/ES frames. It extracts 3D voxel surfaces using 3×3×3 binary erosion, computes symmetric ASSD and HD95 with SciPy's Euclidean distance transform and each cache's recorded anisotropic spacing in (z,y,x) array order, then reports an unweighted mean over valid frames. Stored values are RV: 1.4000 / 6.5425; MYO: 0.8952 / 4.0326; LV: 0.6021 / 3.4540 for ASSD / HD95. All classes were valid in all frames. Although the artifact labels these values millimeters, Phase 10A found unknown spatial units and inconsistent NIfTI geometry; physical millimeter interpretation is unverified. These are validation metrics, not independent test performance.

### Phase 10 geometry preflight finding

Before official test inference, a read-only preflight found that a coded NIfTI sform gives unit voxel scales while `pixdim` records different spacings, and `xyzt_units` is `unknown`; SimpleITK reports the `pixdim` spacing and warns that the sform scales are unexpected. The existing preprocessor uses NiBabel's selected affine to derive spacing. The Phase 4 cache and the earlier surface-distance outputs therefore reflect that affine-based geometry; their physical millimeter interpretation is not independently established. No test inference was run. Do not silently substitute `pixdim` for the frozen test evaluation. Resolve the ACDC geometry convention authoritatively before continuing.

`python scripts/plot_validation_results.py` generates a 300 dpi validation summary figure from the actual patient-wise report and surface report. Both Phase 6 scripts refuse to overwrite their default outputs. The full suite passed 19 tests; the synthetic app smoke check completed with the saved checkpoint on MPS without ground truth and is only an execution check.
