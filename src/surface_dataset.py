"""Synthetic metallic aluminum extrusion & PVD-coated surface defect dataset."""

from __future__ import annotations

import numpy as np

CLASS_NAMES = [
    "Healthy Surface",
    "Linear Scratch",
    "Pitting / Corrosion",
    "Coating Crack",
]


def _make_base_metal_texture(
    size: int, rng: np.random.Generator
) -> np.ndarray:
    """Create brushed aluminum / PVD surface baseline with subtle lighting gradient."""
    y_grid, x_grid = np.mgrid[0:size, 0:size]
    # Extrusion die-line brushing along x-axis + uneven illumination
    brush_lines = 0.035 * np.sin(0.9 * y_grid + rng.uniform(0, 6.28))
    illumination = 0.72 + 0.08 * np.sin(0.05 * x_grid + rng.uniform(0, 3.14))
    noise = rng.normal(0.0, 0.028, size=(size, size))
    img = illumination + brush_lines + noise
    return np.clip(img, 0.0, 1.0)


def generate_surface_patch(
    class_id: int,
    size: int = 64,
    severity: float = 0.85,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a single 64x64 grayscale metallic surface inspection patch."""
    if rng is None:
        rng = np.random.default_rng(42)

    img = _make_base_metal_texture(size, rng)
    yy, xx = np.mgrid[0:size, 0:size]
    sev = float(np.clip(severity, 0.3, 1.2))

    if class_id == 1:
        # Linear tool / handling scratch
        cx, cy = rng.uniform(16, size - 16), rng.uniform(16, size - 16)
        angle = rng.uniform(0.0, np.pi)
        length = rng.uniform(22.0, 42.0)
        dx, dy = np.cos(angle), np.sin(angle)
        proj = (xx - cx) * dx + (yy - cy) * dy
        perp = np.abs(-(xx - cx) * dy + (yy - cy) * dx)
        scratch_mask = (np.abs(proj) <= length / 2.0) & (perp <= 1.25)
        img[scratch_mask] -= 0.42 * sev

    elif class_id == 2:
        # Localized pitting / die-cast porosity / salt-spray corrosion cluster
        cluster_x = rng.uniform(14, size - 14)
        cluster_y = rng.uniform(14, size - 14)
        n_pits = int(rng.integers(5, 10))
        for _ in range(n_pits):
            px = cluster_x + rng.normal(0.0, 5.5)
            py = cluster_y + rng.normal(0.0, 5.5)
            radius = rng.uniform(1.8, 3.6)
            dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
            pit = np.exp(-(dist ** 2) / (2.0 * (radius * 0.6) ** 2))
            img -= 0.48 * sev * pit

    elif class_id == 3:
        # Jagged PVD coating delamination / branching micro-crack
        x_cur = float(rng.uniform(10, 22))
        y_cur = float(rng.uniform(14, size - 14))
        steps = int(rng.integers(26, 38))
        drift_y = float(rng.uniform(-0.45, 0.45))
        for _ in range(steps):
            x_cur += float(rng.uniform(0.8, 1.4))
            y_cur += drift_y + float(rng.normal(0.0, 1.15))
            if not (2 <= x_cur < size - 2 and 2 <= y_cur < size - 2):
                break
            dist = np.sqrt((xx - x_cur) ** 2 + (yy - y_cur) ** 2)
            img[dist <= 1.45] -= 0.38 * sev
            # Bright delamination halo next to dark crack core
            halo = (dist > 1.45) & (dist <= 2.4)
            img[halo] += 0.10 * sev

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def build_surface_dataset(
    samples_per_class: int = 160,
    size: int = 64,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Build balanced (N, 1, H, W) float32 image tensor and (N,) int64 labels."""
    rng = np.random.default_rng(seed)
    images: list[np.ndarray] = []
    labels: list[int] = []

    for cls in range(len(CLASS_NAMES)):
        for _ in range(samples_per_class):
            sev = float(rng.uniform(0.65, 1.1))
            patch = generate_surface_patch(cls, size=size, severity=sev, rng=rng)
            images.append(patch[None, :, :])
            labels.append(cls)

    x_arr = np.stack(images, axis=0)
    y_arr = np.array(labels, dtype=np.int64)
    perm = rng.permutation(len(y_arr))
    return x_arr[perm], y_arr[perm]
