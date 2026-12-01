"""Train Standard vs. Depthwise Separable CNNs, benchmark efficiency, and export Grad-CAM charts."""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.cnn_models import (
    SurfaceDefectCNN,
    compute_gradcam,
    count_parameters_and_macs,
)
from src.surface_dataset import CLASS_NAMES, build_surface_dataset

ASSETS_DIR = Path(__file__).parent / "assets"


def train_and_evaluate(
    depthwise: bool,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 22,
    seed: int = 42,
) -> tuple[SurfaceDefectCNN, dict]:
    """Train a SurfaceDefectCNN variant and return model + verified metrics."""
    torch.manual_seed(seed)
    model = SurfaceDefectCNN(num_classes=len(CLASS_NAMES), depthwise=depthwise)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5.0e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=32,
        shuffle=True,
    )
    x_test_t = torch.from_numpy(x_test)

    history = {"train_loss": [], "test_acc": []}
    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(x_test_t), dim=1).numpy()
        history["train_loss"].append(running_loss / len(x_train))
        history["test_acc"].append(float(accuracy_score(y_test, preds)))

    # Measure single-image CPU inference latency across 200 forward passes
    model.eval()
    sample = x_test_t[:1]
    with torch.no_grad():
        for _ in range(20):
            model(sample)
        t0 = time.perf_counter()
        for _ in range(200):
            model(sample)
        latency_ms = ((time.perf_counter() - t0) / 200.0) * 1000.0

        final_preds = torch.argmax(model(x_test_t), dim=1).numpy()

    eff = count_parameters_and_macs(model, input_size=x_train.shape[-1])
    metrics = {
        **eff,
        "test_accuracy": round(float(accuracy_score(y_test, final_preds)), 4),
        "macro_f1": round(float(f1_score(y_test, final_preds, average="macro")), 4),
        "cpu_latency_ms": round(float(latency_ms), 3),
        "history": history,
        "y_pred": final_preds,
    }
    return model, metrics


def _plot_gradcam_grid(model: SurfaceDefectCNN, x_test: np.ndarray, y_test: np.ndarray, out_path: Path) -> None:
    """Plot 1 sample per class (top) and its Grad-CAM defect localization overlay (bottom)."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), dpi=160)

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        idx = int(np.where(y_test == cls_id)[0][0])
        img = x_test[idx, 0]
        tensor = torch.from_numpy(x_test[idx : idx + 1])
        pred_cls, conf, cam = compute_gradcam(model, tensor, target_class=cls_id)

        axes[0, cls_id].imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, cls_id].set_title(f"{cls_name}\n(True Class)", fontweight="bold", fontsize=10)
        axes[0, cls_id].axis("off")

        axes[1, cls_id].imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, cls_id].imshow(cam, cmap="jet", alpha=0.48, vmin=0.0, vmax=1.0)
        axes[1, cls_id].set_title(
            f"Grad-CAM: {CLASS_NAMES[pred_cls]}\nConf: {conf * 100:.1f}%",
            fontweight="bold",
            fontsize=9.5,
            color="#15803d" if pred_cls == cls_id else "#dc2626",
        )
        axes[1, cls_id].axis("off")

    fig.suptitle(
        "Aluminum / PVD Surface Inspection: Depthwise CNN & Grad-CAM Defect Localization",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_efficiency_comparison(std_m: dict, dw_m: dict, out_path: Path) -> None:
    """Compare Standard 3x3 CNN vs. Depthwise Separable Edge CNN across 4 dimensions."""
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.0), dpi=160)
    labels = ["Standard\nCNN", "Depthwise\nSeparable"]
    colors = ["#475569", "#2563eb"]

    panels = [
        ("Trainable Parameters", [std_m["trainable_params"], dw_m["trainable_params"]], "Count"),
        ("Compute Cost (MFLOPs)", [std_m["conv_mflops"], dw_m["conv_mflops"]], "MFLOPs / img"),
        ("Model Size (KB, fp32)", [std_m["model_size_kb"], dw_m["model_size_kb"]], "KB"),
        ("Test Accuracy (%)", [std_m["test_accuracy"] * 100, dw_m["test_accuracy"] * 100], "%"),
    ]

    for ax, (title, vals, ylabel) in zip(axes, panels):
        bars = ax.bar(labels, vals, color=colors, width=0.52, edgecolor="#0f172a")
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_ylim(0, max(vals) * 1.22 if max(vals) > 0 else 1.0)
        ax.grid(axis="y", alpha=0.25)
        for bar, val in zip(bars, vals):
            fmt = f"{val:,.0f}" if isinstance(val, int) or val >= 100 else f"{val:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + max(vals) * 0.03,
                fmt,
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9,
            )

    fig.suptitle(
        "Edge AI Trade-off: Standard Convolution vs. Depthwise Separable Convolution",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_training_and_cm(std_m: dict, dw_m: dict, y_test: np.ndarray, out_path: Path) -> None:
    """Plot validation accuracy convergence and Depthwise CNN test confusion matrix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)

    epochs = np.arange(1, len(dw_m["history"]["test_acc"]) + 1)
    ax1.plot(epochs, np.array(std_m["history"]["test_acc"]) * 100, "--o", markersize=4, color="#475569", label="Standard CNN")
    ax1.plot(epochs, np.array(dw_m["history"]["test_acc"]) * 100, "-s", markersize=4, color="#2563eb", label="Depthwise Separable CNN")
    ax1.set_title("Test Accuracy Convergence Across Epochs", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_ylim(20, 105)
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.25)

    cm = confusion_matrix(y_test, dw_m["y_pred"])
    im = ax2.imshow(cm, cmap="Blues")
    short_names = ["Healthy", "Scratch", "Pitting", "Crack"]
    ax2.set_xticks(range(4), short_names)
    ax2.set_yticks(range(4), short_names)
    ax2.set_xlabel("Predicted Defect Class")
    ax2.set_ylabel("True Defect Class")
    ax2.set_title("Depthwise CNN — Confusion Matrix (n=160)", fontweight="bold")
    for r in range(4):
        for c in range(4):
            ax2.text(
                c,
                r,
                str(cm[r, c]),
                ha="center",
                va="center",
                color="white" if cm[r, c] > cm.max() * 0.5 else "#0f172a",
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    x_all, y_all = build_surface_dataset(samples_per_class=160, size=64, seed=42)
    x_train, x_test, y_train, y_test = train_test_split(
        x_all, y_all, test_size=0.25, stratify=y_all, random_state=42
    )

    std_model, std_m = train_and_evaluate(False, x_train, y_train, x_test, y_test, epochs=22, seed=42)
    dw_model, dw_m = train_and_evaluate(True, x_train, y_train, x_test, y_test, epochs=22, seed=42)

    _plot_gradcam_grid(dw_model, x_test, y_test, ASSETS_DIR / "01_surface_classes_and_gradcam.png")
    _plot_efficiency_comparison(std_m, dw_m, ASSETS_DIR / "02_architecture_efficiency_comparison.png")
    _plot_training_and_cm(std_m, dw_m, y_test, ASSETS_DIR / "03_confusion_matrix_and_training.png")

    param_reduction_pct = round(
        (1.0 - dw_m["trainable_params"] / std_m["trainable_params"]) * 100.0, 2
    )
    mac_reduction_pct = round(
        (1.0 - dw_m["conv_macs"] / std_m["conv_macs"]) * 100.0, 2
    )

    summary = {
        "dataset_train_samples": int(len(x_train)),
        "dataset_test_samples": int(len(x_test)),
        "standard_cnn": {k: v for k, v in std_m.items() if k not in ("history", "y_pred")},
        "depthwise_separable_cnn": {k: v for k, v in dw_m.items() if k not in ("history", "y_pred")},
        "parameter_reduction_pct": param_reduction_pct,
        "compute_reduction_pct": mac_reduction_pct,
    }
    (ASSETS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
