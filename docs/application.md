# Streamlit portfolio demo

## Scope and launch

The current application is deliberately **synthetic-demo-only**. It has no NIfTI uploader and does not apply the U-Net to MRI images. Its procedural grayscale scene and colored regions are illustrative shapes, not ACDC data, ground truth, or model predictions. The public model is fetched only to demonstrate anonymous artifact retrieval, SHA-256 verification, and strict architecture loading; it is not run on the synthetic scene.

Install the project dependencies in the supported Python 3.11 environment, then run from the repository root:

```bash
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Streamlit Community Cloud setup

When creating the Cloud app, select these values:

1. Repository: `palwisha-exe/Cardiac-MRI-Segmentation`
2. Branch: `main`
3. Main file path: `app/streamlit_app.py`
4. Python version: `3.11`
5. Dependency file: `app/requirements.txt`

Community Cloud installs dependencies from a recognized file beside the selected entrypoint before considering a root-level dependency file. `app/requirements.txt` is the lean app runtime; it omits research-only MONAI, SimpleITK, and pytest. No Hugging Face token or Streamlit secrets are required for anonymous access to the public model package. The app remains synthetic-demo-only, with real patient MRI upload and inference disabled. No deployment has been performed, and the Linux/Cloud dependency installation has not yet been validated.

The public model is retrieved without a Hugging Face token from `palwisha-exe/cardiac-mri-segmentation`. The app pins and checks both the reviewed model and manifest SHA-256 values before strict loading. Hugging Face Hub caches downloaded files and Streamlit caches the loaded model for the process. A network or artifact verification failure leaves the synthetic illustration available and displays a generic status; it does not enable inference.

For local, offline development, `CARDIAC_MRI_MODEL_DIR` may point to a directory containing the matching `model.safetensors` and `manifest.json`. The manifest SHA-256 is checked and tensors are loaded strictly. Do not use or configure the private `.pt` training checkpoint in this public app.

## Fail-closed mode configuration

Defaults are `CARDIAC_MRI_DEMO_MODE=true` and `CARDIAC_MRI_REAL_INFERENCE=false`. The application rejects settings that turn demo mode off or request real inference. No application flag can enable medical-image inference in this release. A future implementation requires a separate geometry policy, scientific review, security review, and explicit project approval.

## Shown research information

The page presents the verified Phase 4 validation scores only: patient means for 20 validation patients, used for checkpoint selection. No official test inference or test performance is claimed. It also describes the 2D U-Net, class mapping (background 0, RV 1, MYO 2, LV 3), dataset attribution, and known limitations.

## Privacy, licensing, and limitations

No file uploader is provided, and the synthetic example is generated in memory. Do not enter or share patient-identifiable information. This page does not collect, log, or retain personal medical data through an upload feature because no such feature exists. If a future upload flow is added, uploaded bytes would be transmitted to and processed on the application server, not solely in the visitor's browser; that change would require a new privacy/security review and disclosure.

The NIfTI geometry issue remains unresolved: active sform scaling conflicts with pixdim, qform is inactive, and spatial units are unknown. Physical millimeter interpretation is unverified. The app is a research/educational prototype, is not clinically validated, and must not be used for diagnosis or treatment. Dataset and model terms are described in `docs/DATASET_AND_LICENSE.md`; the ACDC dataset itself must not be redistributed.
