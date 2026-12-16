# Local Streamlit application

## Launch

From the project root, activate the existing Python 3.11 environment and launch Streamlit:

```bash
source .venv/bin/activate
streamlit run app/streamlit_app.py
```

The app opens on localhost in a browser. It loads the existing Phase 4 best checkpoint automatically from `artifacts/runs/acdc_unet_phase4_20261214/checkpoints/best.pt`. The checkpoint is not recreated or modified; the app never starts training. It selects Apple MPS when available and otherwise uses CPU. Inference runs one 384×384 slice at a time to limit memory use on an 8 GB Mac.

## Input and controls

Upload one 3D NIfTI MRI file ending in `.nii` or `.nii.gz`. Spatial units must be declared as millimeters. The application rejects 2D and 4D inputs, invalid/singular geometry, non-finite intensities, very large volumes, and fields of view that exceed the existing 384×384 model canvas. Extract a single 3D frame from a cine sequence before upload; the app does not extract ED/ES frames itself. Labels are not accepted as a second input and are never treated as ground truth.

The MRI is reoriented to canonical RAS, resampled to 1.4 mm in-plane with linear interpolation while preserving through-plane geometry, centered on a zero-padded 384×384 canvas, and normalized using nonzero-voxel p1–p99 scaling. This follows the preprocessing used for training and is parity-tested against `preprocess_pair`. Predictions are nearest-neighbour resampled back to the uploaded MRI's canonical voxel grid.

The slice viewer provides axial-slice navigation, class visibility controls, overlay opacity, and side-by-side views of the original MRI, colored prediction overlay, and predicted label map. Colors are RV cyan, MYO gold, and LV coral. The measurements tab reports predicted pixel counts, selected-slice area in cm², and voxel-count volume estimates in mL from the NIfTI affine. These geometry summaries are not ground-truth overlap metrics or clinical chamber-volume measurements.

## Checkpoint validation context

The information panel reads validation scores directly from the saved best checkpoint. Phase 4 used 80 training and 20 patient-disjoint validation patients from the ACDC official training cohort. Best checkpoint selection used validation macro foreground Dice. Displayed scores are validation results, not independent test results. The official 50-patient testing cohort was not used for training, validation, checkpoint selection, app inference, or performance reporting. Earlier integrity and geometry audits inspected test-file presence and metadata only; no test predictions or performance metrics were generated.

The Phase 4 patient-mean validation Dice scores are RV 0.8112, MYO 0.8202, and LV 0.9147. Full validation metrics and per-patient values are stored in the local, Git-ignored Phase 4 run directory. Recorded surface-distance values are also local-only; their physical millimeter interpretation is unverified because of conflicting NIfTI geometry and unknown units. The project owner reports written permission from Professor Pierre-Marc Jodoin for non-commercial official test evaluation. No test inference has been performed because geometry remains unresolved; any future write-up must disclose test-cohort use.

## Data handling and limitations

The app runs locally by default. Upload bytes are held in the local Streamlit session, written to a temporary file only while NiBabel reads them, and removed when parsing completes. Predictions and the uploaded volume remain in local session memory until the session ends or another scan is analyzed. This is a 2D model trained on ACDC ED/ES frames. It has not been independently tested in this application, is not clinically validated, may fail on out-of-distribution acquisitions, and must not be used for diagnosis or treatment. Follow the ACDC non-commercial scientific research terms and citation requirements in `docs/methodology.md`.

## Verification

Run the automated tests and a synthetic upload-to-prediction smoke check with:

```bash
python -m pytest -q
python scripts/smoke_app.py
```

The smoke check uses the saved best checkpoint with a generated NIfTI volume, verifies prediction and restored-volume geometry, and calculates voxel-derived measurements. It has no ground-truth mask and reports no accuracy score.
