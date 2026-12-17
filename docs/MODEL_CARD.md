# Model Card: Cardiac MRI Segmentation

**Model:** Phase 4 best 2D U-Net checkpoint
**Checkpoint epoch:** 20
**Research status:** Validation-only; no official test inference has been performed
**Clinical status:** Research prototype; not clinically validated or intended for diagnosis or treatment

## Purpose and intended use

This model produces slice-wise multiclass segmentation predictions for the right ventricle (RV), left ventricular myocardium (MYO), and left ventricle (LV) in cardiac MRI. It is intended for non-commercial scientific research and software demonstration. It is not a medical device, and its predictions must not guide patient care.

## Data and attribution

The model was trained using the ACDC 2017 challenge dataset, described by Bernard et al. (2018). Only the two annotated end-diastolic/end-systolic (ED/ES) frames in each of the 100 training-cohort patients were used. A fixed patient-level split assigned 80 patients to gradient updates and 20 patients to validation and checkpoint selection. The 50 official testing patients were not used for development; the permitted independent evaluation has not yet been performed.

The supplied dataset terms identify CC BY-NC-SA 4.0 and restrict use to non-commercial scientific research. The project owner reports receiving written permission by email from Professor Pierre-Marc Jodoin (Université de Sherbrooke). The stated scope permits non-commercial evaluation using official test images and masks; publication of aggregate metrics and segmentation figures with attribution; showing only a few illustrative raw ACDC image examples; and public sharing of model weights under CC BY-NC-SA 4.0 with ACDC and paper citations. The ACDC dataset itself must not be redistributed. This project-specific permission does not change the dataset's underlying license, grant commercial rights, or authorize uses beyond those stated. The email is not included in this repository.

**Required citation:** O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al., “Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?”, *IEEE Transactions on Medical Imaging*, 37(11), 2514–2525, 2018. [https://doi.org/10.1109/TMI.2018.2837502](https://doi.org/10.1109/TMI.2018.2837502).

## Architecture and training

The model is a configurable 2D encoder-decoder U-Net. Each block has two 3×3 convolutions followed by GroupNorm and SiLU; max pooling downsamples, bilinear interpolation upsamples, skip connections join encoder and decoder features, and a 1×1 convolution returns four logits per pixel. The configured Phase 4 model has one input channel, four output classes, base width 8, and depth 3. Label IDs are background 0, RV 1, MYO 2, and LV 3.

Training used PyTorch on Apple MPS, float32, batch size 1, zero workers, and 384×384 inputs. The optimizer was AdamW (learning rate 3×10⁻⁴, weight decay 1×10⁻⁴); the objective summed cross-entropy and foreground soft Dice loss with unit weights. Training augmentation used ±10° rotations, scale 0.95–1.05, independent horizontal/vertical flips with probability 0.5, intensity scale 0.9–1.1, and intensity shift −0.05–0.05. The configured maximum was 20 epochs with patience 5. The run completed all 20 epochs without early stopping; epoch 20 was selected by validation macro foreground Dice.

Preprocessing reads annotated ED/ES image-mask pairs from the training cohort, canonicalizes using the NiBabel-selected affine, resamples the first two axes toward the configured 1.4 spacing value, uses linear interpolation for images and nearest-neighbor for labels, pads to a 384×384 canvas without cropping, and scales finite nonzero image intensities using p1–p99. The active sform scale conflicts with pixdim, qform is inactive, and the NIfTI spatial-unit code is unknown. Consequently, the pipeline's physical spacing interpretation—including the 1.4 mm description—is not independently verified. The model received the processed inputs made by the existing implementation; geometry validity is an unresolved limitation.

## Validation results

These are actual patient-mean validation results from the saved epoch-20 checkpoint on 20 patient-disjoint validation patients from the ACDC training cohort. Validation selected the checkpoint, so these results are selection-set performance rather than an independent estimate. No test scores are available.

| Structure | Dice | IoU | Sensitivity | Precision | ASSD value* | HD95 value* |
|---|---:|---:|---:|---:|---:|---:|
| RV | 0.8112 | 0.6965 | 0.8986 | 0.7562 | 1.4000 | 6.5425 |
| MYO | 0.8202 | 0.7076 | 0.8436 | 0.8004 | 0.8952 | 4.0326 |
| LV | 0.9147 | 0.8518 | 0.9321 | 0.9026 | 0.6021 | 3.4540 |
| Macro foreground | 0.8487 | 0.7520 | 0.8914 | 0.8197 | — | — |

Overlap scores are patient-level means; the macro foreground value averages the three structures. The stored ASSD/HD95 calculations were made on 40 ED/ES validation frames using the preprocessing cache's recorded spacing. The original artifact labels their units as millimeters, but this label is **not verified** because of the NIfTI geometry and unknown-unit conflict described above. Do not interpret these values as established physical distances.

## Limitations and known issues

- Official test evaluation is permitted under the reported written permission, but remains pending a technically defensible NIfTI geometry policy; no independent test result is claimed.
- NIfTI spatial units are unknown; qform is inactive; active sform scales differ from pixdim. The correct physical geometry has not been established with authoritative ACDC guidance.
- Since validation selected the checkpoint, validation performance may be optimistic.
- The model is a 2D baseline trained on annotated ED/ES frames from a single challenge dataset. Generalization across scanners, institutions, populations, sequences, and unannotated phases is unknown.
- The current Streamlit application is synthetic-demo-only: it has no MRI uploader and does not run model inference on real images.
- The NIfTI geometry issue is unresolved, so real-image inference and physical measurements remain disabled/unverified; the application is not clinically validated.
- Reproducibility of the code path is documented, but bitwise identical training across hardware/software versions is not guaranteed.

## Ethical use and licensing

Use is limited to non-commercial scientific research under the supplied ACDC terms and reported written permission. Cite Bernard et al. (2018). Do not redistribute the original dataset. Any model weights shared under the permission must be licensed CC BY-NC-SA 4.0 with attribution. Aggregate metrics and segmentation figures may be published with attribution; only a few illustrative raw ACDC image examples may be shown. Any write-up reporting official test evaluation must disclose use of the test cohort. Original project source code is All Rights Reserved under the root `LICENSE`; this does not claim ownership of ACDC or third-party components. Patient-level records and identifiers remain private.

## Reproducibility references

See [the reproducibility guide](REPRODUCIBILITY_GUIDE.md) for exact configuration, patient split procedure, environment, command sequence, artifact location, and caveats. The local checkpoint SHA-256 is recorded in that guide; the checkpoint itself is excluded from Git.
