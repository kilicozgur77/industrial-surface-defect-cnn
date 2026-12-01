"""Unit tests for SurfaceDefectCNN architectures, MACs/params, and Grad-CAM."""

import numpy as np
from sklearn.model_selection import train_test_split
import torch

from generate_report import train_and_evaluate
from src.cnn_models import (
    SurfaceDefectCNN,
    compute_gradcam,
    count_parameters_and_macs,
)
from src.surface_dataset import CLASS_NAMES, build_surface_dataset


def test_depthwise_separable_reduces_parameters_and_macs() -> None:
    std = SurfaceDefectCNN(num_classes=len(CLASS_NAMES), depthwise=False)
    dw = SurfaceDefectCNN(num_classes=len(CLASS_NAMES), depthwise=True)

    std_eff = count_parameters_and_macs(std, input_size=64)
    dw_eff = count_parameters_and_macs(dw, input_size=64)

    assert dw_eff["trainable_params"] < 0.30 * std_eff["trainable_params"]
    assert dw_eff["conv_macs"] < 0.25 * std_eff["conv_macs"]


def test_gradcam_returns_normalized_heatmap_of_input_shape() -> None:
    model = SurfaceDefectCNN(num_classes=4, depthwise=True)
    x = torch.rand(1, 1, 64, 64)
    pred, conf, cam = compute_gradcam(model, x)

    assert 0 <= pred < 4
    assert 0.0 <= conf <= 1.0
    assert cam.shape == (64, 64)
    assert float(np.min(cam)) >= 0.0
    assert float(np.max(cam)) <= 1.0 + 1e-6


def test_depthwise_cnn_trains_accurately_on_surface_defects() -> None:
    x_all, y_all = build_surface_dataset(samples_per_class=100, size=64, seed=11)
    x_tr, x_te, y_tr, y_te = train_test_split(x_all, y_all, test_size=0.25, stratify=y_all, random_state=11)
    _, metrics = train_and_evaluate(True, x_tr, y_tr, x_te, y_te, epochs=18, seed=11)
    assert metrics["test_accuracy"] >= 0.90
