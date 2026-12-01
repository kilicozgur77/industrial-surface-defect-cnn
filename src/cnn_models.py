"""Standard CNN vs. Depthwise Separable Edge CNN and Grad-CAM explainability."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv2d(nn.Module):
    """Factorizes standard 3x3 spatial+channel conv into depthwise + 1x1 pointwise."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


def _make_conv_stage(in_ch: int, out_ch: int, depthwise: bool) -> nn.Sequential:
    """Create one Conv -> BatchNorm2d -> ReLU -> MaxPool2d block."""
    conv: nn.Module = (
        DepthwiseSeparableConv2d(in_ch, out_ch, kernel_size=3)
        if depthwise
        else nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
    )
    return nn.Sequential(
        conv,
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(kernel_size=2),
    )


class SurfaceDefectCNN(nn.Module):
    """Configurable 3-stage CNN supporting standard or depthwise-separable convolutions."""

    def __init__(self, num_classes: int = 4, depthwise: bool = False) -> None:
        super().__init__()
        self.depthwise = depthwise
        self.stage1 = _make_conv_stage(1, 16, depthwise=depthwise)
        self.stage2 = _make_conv_stage(16, 32, depthwise=depthwise)
        self.stage3 = _make_conv_stage(32, 64, depthwise=depthwise)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def count_parameters_and_macs(model: nn.Module, input_size: int = 64) -> dict[str, int | float]:
    """Compute exact trainable parameters, parameter bytes, and Conv2d MACs."""
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    macs = 0
    handles = []

    def _conv_hook(module: nn.Conv2d, _inp, out: torch.Tensor) -> None:
        nonlocal macs
        _, out_c, out_h, out_w = out.shape
        k_h, k_w = module.kernel_size
        in_c_per_group = module.in_channels // module.groups
        macs += out_c * out_h * out_w * in_c_per_group * k_h * k_w

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            handles.append(mod.register_forward_hook(_conv_hook))

    dummy = torch.zeros(1, 1, input_size, input_size)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(dummy)
    if was_training:
        model.train()

    for h in handles:
        h.remove()

    return {
        "trainable_params": int(n_params),
        "model_size_kb": round((n_params * 4) / 1024.0, 2),
        "conv_macs": int(macs),
        "conv_mflops": round((2.0 * macs) / 1e6, 3),
    }


def compute_gradcam(
    model: SurfaceDefectCNN,
    image_tensor: torch.Tensor,
    target_class: int | None = None,
) -> tuple[int, float, np.ndarray]:
    """Compute Grad-CAM spatial saliency heatmap upsampled to input image resolution."""
    import numpy as np

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_mod, _inp, out: torch.Tensor) -> None:
        activations.append(out)

    def _bwd_hook(_mod, _grad_in, grad_out) -> None:
        gradients.append(grad_out[0])

    # Target the ReLU output inside stage3 before final pooling for sharper 16x16 spatial map
    target_layer = model.stage3[2]
    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)

    model.eval()
    model.zero_grad(set_to_none=True)
    logits = model(image_tensor)
    probs = F.softmax(logits, dim=1)
    pred_class = int(torch.argmax(probs, dim=1).item())
    cls_idx = pred_class if target_class is None else int(target_class)
    confidence = float(probs[0, cls_idx].item())

    score = logits[0, cls_idx]
    score.backward()

    h_fwd.remove()
    h_bwd.remove()

    act = activations[0][0]        # (C, H, W)
    grad = gradients[0][0]         # (C, H, W)
    weights = torch.mean(grad, dim=(1, 2), keepdim=True)
    cam = torch.relu(torch.sum(weights * act, dim=0))

    cam_up = F.interpolate(
        cam[None, None, :, :],
        size=image_tensor.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    cam_np = cam_up.detach().cpu().numpy()
    cam_max = float(np.max(cam_np))
    if cam_max > 1e-8:
        cam_np = cam_np / cam_max
    return pred_class, confidence, cam_np.astype(np.float32)
