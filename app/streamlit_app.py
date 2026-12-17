"""Synthetic-only public portfolio demo for Cardiac MRI Segmentation."""

from __future__ import annotations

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

from cardiac_mri_seg.app_config import get_app_mode  # noqa: E402
from cardiac_mri_seg.demo import make_synthetic_scene  # noqa: E402
from cardiac_mri_seg.inference import CLASS_COLORS, load_public_model  # noqa: E402

st.set_page_config(page_title="Cardiac MRI Segmentation", page_icon="🫀", layout="wide")
st.markdown("""
<style>
 .block-container {max-width: 1400px; padding-top: 1.7rem; padding-bottom: 3rem;}
 [data-testid="stSidebar"] {background:#f3f7fa;border-right:1px solid #dce6ec;}
 .hero {padding:1.35rem 1.6rem;border-radius:18px;background:linear-gradient(115deg,#123247,#176b87 72%,#2588a2);color:white;margin-bottom:1.2rem;}
 .hero h1 {font-size:2rem;margin:0 0 .35rem;color:white;}
 .hero p {margin:0;opacity:.9;font-size:1.02rem;}
 .notice {padding:.9rem 1rem;border:1px solid #d9e6ed;border-radius:12px;background:#f7fafc;color:#344d5a;}
 .legend-dot {display:inline-block;width:.75rem;height:.75rem;border-radius:100%;margin-right:.4rem;vertical-align:middle;}
</style>""", unsafe_allow_html=True)

try:
    mode = get_app_mode()
except ValueError:
    st.error("Unsafe application mode configuration. This release supports synthetic demo mode only.")
    st.stop()


@st.cache_resource(show_spinner="Downloading and verifying the public research model…")
def get_model_bundle():
    return load_public_model()


st.markdown("""
<div class="hero">
 <div style="text-transform:uppercase;letter-spacing:.12em;font-size:.74rem;color:#a9d9e8;font-weight:700">Biomedical imaging · Research portfolio</div>
 <h1>Cardiac MRI Segmentation</h1>
 <p>A four-class 2D U-Net research project for RV, myocardium, and LV segmentation.</p>
</div>""", unsafe_allow_html=True)

st.error("**Synthetic demo only.** The illustration below is generated and is not an ACDC image, ground-truth annotation, or model prediction. Real MRI upload and inference are disabled.")
st.warning("Research prototype only; not clinically validated and not for diagnosis or treatment. ACDC NIfTI geometry remains unresolved (active sform conflicts with pixdim; qform inactive; spatial units unknown), so public medical-image inference is not enabled.")
st.info("**Privacy:** This page has no file uploader and does not request patient information. Do not enter or share identifiable medical information. The synthetic illustration is generated in memory. A future upload feature would send files to and process them on the application server, not solely in your browser; no such feature is enabled here.")

with st.sidebar:
    st.markdown("### Synthetic illustration")
    slice_index = st.slider("Illustrative view", 0, 2, 1)
    show_overlay = st.checkbox("Show colored regions", value=True)
    opacity = st.slider("Region opacity", 0.1, 0.85, 0.5, 0.05)
    st.caption("These controls change only a deterministic synthetic illustration.")

image, labels = make_synthetic_scene(slice_index)
left, right = st.columns([1.5, 1])
with left:
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    if show_overlay:
        overlay = np.zeros((*labels.shape, 4), dtype=np.float32)
        for class_id, color in CLASS_COLORS.items():
            overlay[labels == class_id] = (*to_rgba(color)[:3], opacity)
        ax.imshow(overlay, interpolation="nearest")
    ax.set_title("Generated schematic · not MRI and not a prediction", fontweight="semibold")
    ax.axis("off")
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption("The image and regions are procedurally generated solely to demonstrate the interface colors.")
with right:
    st.subheader("Project overview")
    st.write("The research model is a 2D U-Net with one input channel, four output classes, base width 8, and depth 3. The sanitized public Safetensors package is downloaded anonymously, checked against its manifest SHA-256, and loaded with strict tensor matching. It is not run on the synthetic illustration.")
    st.markdown("**Label convention**")
    for class_id, name in ((1, "Right Ventricle (RV)"), (2, "Myocardium (MYO)"), (3, "Left Ventricle (LV)")):
        st.markdown(f'<span class="legend-dot" style="background:{CLASS_COLORS[class_id]}"></span>{name}', unsafe_allow_html=True)
    try:
        model, metadata, device = get_model_bundle()
        del model
        st.success(f"Public model package verified · {device.type.upper()}")
        metrics = metadata["validation"]["metrics"]["per_class_patient_mean"]
        st.markdown("**Phase 4 validation results (20 patients; patient means)**")
        table = pd.DataFrame([{"Structure": name, "Dice": metrics[name]["dice"], "IoU": metrics[name]["iou"], "Sensitivity": metrics[name]["sensitivity"], "Precision": metrics[name]["precision"]} for name in ("RV", "MYO", "LV")]).set_index("Structure")
        st.dataframe(table.style.format("{:.3f}"), width="stretch")
        st.caption("Validation only. The 20 validation patients selected the checkpoint. No official test inference or test performance is reported.")
    except Exception:
        st.warning("The public model could not be fetched or verified in this session. The synthetic illustration remains available; no model prediction was produced.")

with st.expander("Research methodology and limitations"):
    st.markdown("""
- **Dataset:** ACDC, used under non-commercial research terms with required attribution; the dataset is not redistributed.
- **Training/validation:** patient-level split of the 100 annotated training patients into 80 training and 20 validation patients. Checkpoint selection used validation performance.
- **Validation Dice:** RV 0.8112, MYO 0.8202, LV 0.9147; macro foreground Dice 0.8487. These are validation results, not test results.
- **Test cohort:** official test images and masks have written research-use permission, but test inference has not been performed.
- **Geometry:** NIfTI spatial units and affine/pixdim interpretation remain unresolved; physical millimeter measurements are unverified. Real-image inference is disabled.
- **Use:** research/educational prototype only; no clinical validation, external-dataset validation, or diagnostic use.
""")

st.markdown("### Project links")
st.markdown("[Source code on GitHub](https://github.com/palwisha-exe/Cardiac-MRI-Segmentation) · [Sanitized model package on Hugging Face](https://huggingface.co/palwisha-exe/cardiac-mri-segmentation)")
st.caption("Model weights are shared under CC BY-NC-SA 4.0 with ACDC attribution and permission conditions. Original project source code is All Rights Reserved. See the linked repositories for notices.")
