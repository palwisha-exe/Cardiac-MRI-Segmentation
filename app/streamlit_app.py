"""Local Streamlit viewer for the Phase 4 ACDC 2D U-Net checkpoint."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cardiac_mri_seg.inference import (  # noqa: E402
    CLASS_COLORS,
    CLASS_NAMES,
    DEFAULT_CHECKPOINT,
    load_best_model,
    predict_slices,
    prepare_uploaded_nifti,
    restore_prediction_to_canonical,
    segmentation_measurements,
)


st.set_page_config(
    page_title="Cardiac MRI Segmentation",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {max-width: 1480px; padding-top: 1.7rem; padding-bottom: 3rem;}
    [data-testid="stSidebar"] {background: #f3f7fa; border-right: 1px solid #dce6ec;}
    .hero {padding: 1.35rem 1.6rem; border-radius: 18px; background: linear-gradient(115deg,#123247,#176b87 72%,#2588a2); color: white; margin-bottom: 1.2rem;}
    .hero h1 {font-size: 2rem; margin: 0 0 .35rem 0; color: white;}
    .hero p {margin: 0; opacity: .88; font-size: 1.02rem;}
    .eyebrow {text-transform: uppercase; letter-spacing: .12em; font-size: .74rem; color: #a9d9e8; font-weight: 700;}
    .notice {padding: .85rem 1rem; border: 1px solid #d9e6ed; border-radius: 12px; background: #f7fafc; color: #344d5a;}
    .legend-dot {display:inline-block; width: .75rem; height:.75rem; border-radius:100%; margin-right:.4rem; vertical-align:middle;}
    .section-title {font-size: 1.08rem; font-weight: 650; color: #16384b; margin-bottom: .5rem;}
    div[data-testid="stMetric"] {background:white; border:1px solid #e2eaf0; padding:.65rem .85rem; border-radius:12px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the verified Phase 4 checkpoint…")
def get_model_bundle():
    return load_best_model(DEFAULT_CHECKPOINT)


def _display_window(image_slice: np.ndarray) -> np.ndarray:
    finite = image_slice[np.isfinite(image_slice)]
    if finite.size == 0:
        return np.zeros_like(image_slice, dtype=np.float32)
    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        return np.zeros_like(image_slice, dtype=np.float32)
    return np.clip((image_slice - low) / (high - low), 0, 1).astype(np.float32)


def _overlay(mask_slice: np.ndarray, visible: dict[int, bool], opacity: float) -> np.ndarray:
    rgba = np.zeros((*mask_slice.shape, 4), dtype=np.float32)
    for class_id, is_visible in visible.items():
        if is_visible:
            rgba[mask_slice == class_id] = (*to_rgba(CLASS_COLORS[class_id])[:3], opacity)
    return rgba


def _validation_metrics(checkpoint: dict) -> pd.DataFrame:
    values = checkpoint["validation"]["metrics"]["per_class_patient_mean"]
    rows = []
    for class_id in (1, 2, 3):
        name = ("RV", "MYO", "LV")[class_id - 1]
        rows.append({
            "Structure": name,
            "Dice": values[name]["dice"],
            "IoU": values[name]["iou"],
            "Sensitivity": values[name]["sensitivity"],
            "Precision": values[name]["precision"],
        })
    return pd.DataFrame(rows).set_index("Structure")


try:
    model, checkpoint, device = get_model_bundle()
except (FileNotFoundError, OSError, RuntimeError, ValueError, KeyError) as error:
    st.error(f"The Phase 4 best checkpoint could not be loaded: {error}")
    st.info("Restore the saved checkpoint at `artifacts/runs/acdc_unet_phase4_20261214/checkpoints/best.pt`. The app will not train a replacement model.")
    st.stop()

best_epoch = int(checkpoint["epoch"])
val_dice = checkpoint["validation"]["metrics"]["macro_foreground_patient_mean"]["dice"]

st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Biomedical imaging · Research prototype</div>
  <h1>Cardiac MRI Segmentation</h1>
  <p>Explore slice-wise RV, myocardium, and LV predictions from a trained 2D U-Net.</p>
</div>
""", unsafe_allow_html=True)

head_left, head_right = st.columns([3.2, 1])
with head_left:
    st.markdown("Upload a single 3D NIfTI MRI volume to create a prediction in its original voxel grid.")
with head_right:
    st.success(f"Checkpoint ready · epoch {best_epoch} · {device.type.upper()}")

st.markdown(
    '<div class="notice">Predictions are model outputs, not ground-truth labels. This research application is not clinically validated and must not be used for diagnosis or treatment.</div>',
    unsafe_allow_html=True,
)

with st.expander("About the model, Phase 4 validation, and limitations", expanded=False):
    st.write("This saved four-class 2D U-Net was trained on ACDC annotated end-diastolic and end-systolic frames. Gradient updates used 80 patients; the 20 disjoint validation patients from the official ACDC training cohort selected the checkpoint. The official testing cohort was not used for model development.")
    st.markdown("**Phase 4 validation results — patient-mean scores; not test results**")
    st.dataframe(_validation_metrics(checkpoint).style.format("{:.3f}"), width="stretch")
    st.caption(f"Selected checkpoint: epoch {best_epoch} · seed {checkpoint['training_config']['seed']} · validation macro foreground Dice {val_dice:.4f}.")
    st.warning("This 2D model has not been independently tested in this application and is not clinically validated. Predictions may be wrong, especially for different scanners, sequences, anatomy, or image geometry. Do not use for diagnosis or treatment.")
    st.caption("ACDC access terms restrict use to non-commercial scientific research and require citation. See docs/methodology.md before distributing data or derived artifacts.")

with st.sidebar:
    st.markdown("## Analysis controls")
    uploaded = st.file_uploader("Upload cardiac MRI", type=["nii", "nii.gz"], help="One 3D NIfTI MRI volume (.nii or .nii.gz), with spatial units in millimeters. 2D slices and 4D cine files are not supported.")
    st.caption("Local inference only. The uploaded volume is processed on this computer and is not sent to a remote service.")
    st.divider()
    st.markdown("### Overlay visibility")
    visible = {
        1: st.checkbox("Right Ventricle (RV)", value=True),
        2: st.checkbox("Myocardium (MYO)", value=True),
        3: st.checkbox("Left Ventricle (LV)", value=True),
    }
    opacity = st.slider("Overlay opacity", min_value=0.10, max_value=0.85, value=0.48, step=0.05)
    st.divider()
    st.markdown("### Loaded model")
    st.caption(f"2D U-Net · 4 classes · epoch {best_epoch} · seed {checkpoint['training_config']['seed']}")
    st.caption(f"Inference device: **{device.type.upper()}**")

if uploaded is None:
    st.markdown("### Start with a scan")
    intro_a, intro_b, intro_c = st.columns(3)
    intro_a.info("**Input**\n\nSingle 3D `.nii` or `.nii.gz`; declared mm units; field of view must fit the model canvas.")
    intro_b.info("**Output**\n\nFour-class prediction mapped back to the original canonical MRI grid.")
    intro_c.info("**Measurements**\n\nPer-slice predicted area and voxel-count volume estimates with NIfTI spacing.")
else:
    upload_name = Path(uploaded.name).name
    contents = uploaded.getvalue()
    digest = hashlib.sha256(contents).hexdigest()
    session_key = "cardiac_mri_analysis"
    existing = st.session_state.get(session_key)
    if not existing or existing["digest"] != digest:
        if existing:
            st.session_state.pop(session_key, None)
        st.markdown("### Ready to segment")
        st.caption(f"Selected file: `{upload_name}` · {len(contents) / (1024 * 1024):.1f} MiB")
        if st.button("Run segmentation", type="primary", width="content"):
            try:
                with st.spinner("Checking NIfTI geometry, preprocessing, and predicting each slice…"):
                    prepared = prepare_uploaded_nifti(contents, upload_name)
                    predicted_slices = predict_slices(model, prepared.model_slices, device)
                    mask = restore_prediction_to_canonical(predicted_slices, prepared.metadata)
                    st.session_state[session_key] = {
                        "digest": digest, "name": upload_name, "prepared": prepared, "mask": mask,
                    }
                st.rerun()
            except (ValueError, OSError, RuntimeError, MemoryError) as error:
                st.error(f"Could not segment this upload. {error}")
                st.caption("Try a 3D NIfTI MRI with millimeter spatial units, valid geometry, and a field of view that fits the 384×384 model canvas.")
    else:
        result = existing
        prepared, mask = result["prepared"], result["mask"]
        volume = prepared.canonical_volume
        if tuple(volume.shape) != tuple(mask.shape):
            st.error("Internal geometry check failed: the restored prediction does not match the MRI volume.")
            st.stop()

        with st.expander("Input geometry", expanded=False):
            st.write({
                "File": result["name"], "Canonical orientation": "RAS",
                "Original shape (x, y, z)": list(volume.shape),
                "Original spacing (mm)": [round(x, 3) for x in prepared.metadata["original_spacing_mm"]],
                "Model preprocessing": "1.4 mm in-plane · 384×384 · p1–p99 intensity scaling",
            })

        viewer_tab, measurements_tab = st.tabs(["Slice viewer", "Predicted measurements"])
        with viewer_tab:
            count = volume.shape[2]
            if count > 1:
                slice_index = st.slider("Axial slice", min_value=0, max_value=count - 1, value=count // 2,
                                        key=f"slice_{digest}", format="%d")
            else:
                slice_index = 0
                st.caption("Single-slice 3D volume")
            st.caption(f"Slice {slice_index + 1} of {count} · Original MRI intensity with prediction restored to the uploaded volume geometry")
            raw_slice = volume[:, :, slice_index].T
            view_slice = _display_window(raw_slice)
            mask_slice = mask[:, :, slice_index].T
            figure, axes = plt.subplots(1, 3, figsize=(15, 5.1), constrained_layout=True)
            axes[0].imshow(view_slice, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[0].set_title("Original MRI slice", fontsize=13, weight="semibold")
            axes[1].imshow(view_slice, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[1].imshow(_overlay(mask_slice, visible, opacity), interpolation="nearest")
            axes[1].set_title("Prediction overlay", fontsize=13, weight="semibold")
            axes[2].imshow(mask_slice, cmap=matplotlib.colors.ListedColormap(["#111820", CLASS_COLORS[1], CLASS_COLORS[2], CLASS_COLORS[3]]), vmin=0, vmax=3, interpolation="nearest")
            axes[2].set_title("Predicted label map", fontsize=13, weight="semibold")
            for ax in axes:
                ax.axis("off")
            st.pyplot(figure, width="stretch")
            plt.close(figure)
            legend = "　".join(
                f'<span class="legend-dot" style="background:{CLASS_COLORS[i]}"></span>{name}'
                for i, name in ((1, "RV"), (2, "MYO"), (3, "LV"))
            )
            st.markdown(legend, unsafe_allow_html=True)
            st.caption("Display contrast is windowed for readability. This is a predicted mask; no ground-truth annotation was uploaded or used.")

        with measurements_tab:
            measurements = segmentation_measurements(mask, prepared.canonical_affine, slice_index)
            rows = []
            for class_id, code in ((1, "RV"), (2, "MYO"), (3, "LV")):
                row = measurements[class_id]
                rows.append({
                    "Structure": f"{code} · {CLASS_NAMES[class_id]}",
                    "Pixels on selected slice": row["slice_pixels"],
                    "Selected-slice area (cm²)": row["slice_area_mm2"] / 100.0,
                    "Predicted voxels in volume": row["volume_voxels"],
                    "Voxel-count volume estimate (mL)": row["volume_ml"],
                })
            st.markdown("#### Predicted structure measurements")
            st.dataframe(pd.DataFrame(rows).set_index("Structure").style.format({
                "Selected-slice area (cm²)": "{:.2f}",
                "Voxel-count volume estimate (mL)": "{:.2f}",
            }), width="stretch")
            st.caption("Measurements come from predicted voxel counts and the uploaded NIfTI affine. They are geometric summaries, not ground-truth overlap metrics or clinical chamber-volume measurements.")
