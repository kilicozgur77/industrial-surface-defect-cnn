"""Interactive Streamlit Optical Surface Inspection & Grad-CAM Inspector."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import streamlit as st
import torch

from generate_report import train_and_evaluate
from src.cnn_models import compute_gradcam, count_parameters_and_macs
from src.surface_dataset import CLASS_NAMES, build_surface_dataset, generate_surface_patch

st.set_page_config(page_title="Industrial Surface Defect CNN", page_icon="🔍", layout="wide")
st.title("🔍 Aluminum & PVD Surface Defect Inspection — Edge CNN + Grad-CAM")
st.caption("Dipl.-Ing. (TU) Özgür Kılıç | Depthwise Separable CNN vs. Standard CNN Explainable Optical Quality Control")


@st.cache_resource
def load_surface_models():
    x_all, y_all = build_surface_dataset(samples_per_class=120, size=64, seed=42)
    x_tr, x_te, y_tr, y_te = train_test_split(x_all, y_all, test_size=0.25, stratify=y_all, random_state=42)
    std_m, std_stats = train_and_evaluate(False, x_tr, y_tr, x_te, y_te, epochs=14, seed=42)
    dw_m, dw_stats = train_and_evaluate(True, x_tr, y_tr, x_te, y_te, epochs=14, seed=42)
    return std_m, std_stats, dw_m, dw_stats


std_model, std_stats, dw_model, dw_stats = load_surface_models()

with st.sidebar:
    st.header("Inspection Simulation")
    arch_choice = st.radio("CNN Architecture", ["Depthwise Separable Edge CNN", "Standard 3x3 CNN"])
    defect_name = st.selectbox("Injected Surface Condition", CLASS_NAMES, index=1)
    severity = st.slider("Defect Severity", min_value=0.4, max_value=1.2, value=0.85, step=0.05)
    seed_val = st.number_input("Sample Seed", min_value=1, max_value=999, value=42, step=1)

cls_id = CLASS_NAMES.index(defect_name)
patch = generate_surface_patch(cls_id, size=64, severity=severity, rng=np.random.default_rng(int(seed_val)))
model = dw_model if "Depthwise" in arch_choice else std_model
stats = dw_stats if "Depthwise" in arch_choice else std_stats
eff = count_parameters_and_macs(model)

tensor = torch.from_numpy(patch[None, None, :, :])
pred_cls, conf, cam = compute_gradcam(model, tensor)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted Class", CLASS_NAMES[pred_cls])
m2.metric("Confidence", f"{conf * 100:.1f}%")
m3.metric("Trainable Parameters", f"{eff['trainable_params']:,}")
m4.metric("Compute Cost", f"{eff['conv_mflops']:.3f} MFLOPs")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Raw Line-Scan Camera Patch (64x64)")
    fig1, ax1 = plt.subplots(figsize=(4.2, 4.2))
    ax1.imshow(patch, cmap="gray", vmin=0, vmax=1)
    ax1.axis("off")
    st.pyplot(fig1)

with c2:
    st.subheader("Grad-CAM Defect Saliency Heatmap")
    fig2, ax2 = plt.subplots(figsize=(4.2, 4.2))
    ax2.imshow(patch, cmap="gray", vmin=0, vmax=1)
    ax2.imshow(cam, cmap="jet", alpha=0.48, vmin=0, vmax=1)
    ax2.axis("off")
    st.pyplot(fig2)
