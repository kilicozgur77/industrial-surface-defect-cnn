# Aluminum & PVD Surface Defect Detection — Edge CNN & Grad-CAM

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Edge%20CNN-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Explainable AI](https://img.shields.io/badge/XAI-Grad--CAM%20Saliency-2563eb?style=flat-square)](#1-explainable-defect-localization-via-grad-cam)
[![Streamlit](https://img.shields.io/badge/Streamlit-Inspector%20UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-3%2F3%20Passing-16a34a?style=flat-square&logo=pytest&logoColor=white)](#quickstart--verification)

> **Author:** [Dipl.-Ing. (TU) Özgür Kılıç](https://github.com/kilicozgur77) — Senior Mechanical Engineer | Industrial AI & Predictive Maintenance  
> **Credentials Applied:** University of Freiburg (*Foundations of Deep Learning II: CNNs, Depthwise Separable Convs & Normalization*) · TU Dresden (*ML in der Produktion — Module 4: AI Quality Control*)

---

## Engineering Motivation & Business Value

In aluminum extrusion sourcing, high-pressure die casting, and PVD/CVD surface coating lines, **automated inline optical inspection** must satisfy two industrial constraints simultaneously:
1. **Edge Efficiency:** Vision models must stay tiny and compute-light to run cleanly on factory-floor industrial PCs without expensive datacenter GPUs.
2. **Explainability (XAI):** Quality engineers cannot trust "black-box" reject alarms unless the network visually proves *where* on the metal surface the scratch, pitting cluster, or coating delamination lies.

This PyTorch project benchmarks a **Standard 3x3 CNN** against a **Depthwise Separable Edge CNN** and adds **Grad-CAM spatial saliency heatmaps** for transparent inline defect localization.

---

## Architecture & Module Overview

```mermaid
flowchart LR
    A["64x64 Grayscale Metal Patch<br/>(Extrusion / Die-Cast / PVD)"] --> B["3x3 Depthwise + 1x1 Pointwise<br/>(3 Stages + BatchNorm2d + ReLU)"]
    B --> C["Global AdaptiveAvgPool2d<br/>+ Linear Classifier (4 Classes)"]
    B --> D["Grad-CAM Backward Hook<br/>(Spatial Saliency Overlay)"]
    C --> E["Defect Class & Confidence"]
    D --> F["Visual QA Defect Map"]
```

| Module | Responsibility |
| :--- | :--- |
| [`src/surface_dataset.py`](src/surface_dataset.py) | Generates brushed aluminum / anodized / PVD 64×64 surface patches across 4 classes: `Healthy Surface`, `Linear Scratch`, `Pitting / Corrosion`, `Coating Crack` |
| [`src/cnn_models.py`](src/cnn_models.py) | PyTorch `DepthwiseSeparableConv2d`, configurable `SurfaceDefectCNN`, exact Conv2d MACs/parameter profiler, and hook-based `compute_gradcam()` |
| [`generate_report.py`](generate_report.py) | Trains both Standard and Depthwise CNNs for 22 epochs (AdamW + CosineAnnealingLR), benchmarks CPU latency, exports `assets/metrics.json` & 3 charts |
| [`app.py`](app.py) | Interactive Streamlit Optical Inspector allowing live defect injection, architecture toggling, and Grad-CAM visualization |
| [`tests/test_cnn.py`](tests/test_cnn.py) | Automated unit tests verifying parameter/MAC compression ratios, normalized Grad-CAM map dimensions, and test accuracy |

---

## Visual Diagnostics & Verified Benchmark Results

### 1. Explainable Defect Localization via Grad-CAM
Without any pixel-level bounding-box annotations during training, the Depthwise CNN learns to localize **linear scratches**, **localized pitting clusters**, and **branching coating cracks** precisely:

![Surface Classes and Grad-CAM](assets/01_surface_classes_and_gradcam.png)

### 2. Edge AI Trade-off: Standard vs. Depthwise Separable CNN
Factorizing spatial and channel-wise filtering cuts **trainable parameters by 85.21%** (`23,668` $\rightarrow$ `3,501`) and **convolutional MACs by 86.32%** (`20.05` $\rightarrow$ `2.74 MFLOPs`) while preserving **99.38% test accuracy**:

![Architecture Efficiency Comparison](assets/02_architecture_efficiency_comparison.png)

### 3. Convergence & Held-Out Confusion Matrix (`n = 160`)
The 13.68 KB Depthwise Edge CNN achieves **159 / 160** correct classifications (`99.38%` accuracy, `0.9937` Macro-F1):

![Confusion Matrix and Training](assets/03_confusion_matrix_and_training.png)

### Summary Table (`assets/metrics.json`)

| Metric | Standard 3x3 CNN | Depthwise Separable CNN | Delta |
| :--- | :---: | :---: | :---: |
| **Trainable Parameters** | `23,668` | **`3,501`** | **-85.21%** |
| **Model Weights Size (fp32)** | `92.45 KB` | **`13.68 KB`** | **-85.20%** |
| **Conv Compute Cost** | `20.054 MFLOPs` | **`2.744 MFLOPs`** | **-86.32%** |
| **Test Accuracy (`n = 160`)** | `100.00%` | **`99.38%`** | `-0.62%` |
| **Macro F1 Score** | `1.0000` | **`0.9937`** | `-0.0063` |

---

## Quickstart & Verification

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run automated unit tests (3/3 tests)
pytest -v

# 3. Train models, export metrics, and regenerate Grad-CAM charts
python generate_report.py

# 4. Launch interactive Streamlit Optical Surface Inspector
streamlit run app.py
```
