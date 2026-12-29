"""PNG panels: input | ground truth | anomaly map | heat-map overlay | thresholded prediction."""

from __future__ import annotations

from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _to_01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = x.astype(np.float32)
    return (x - x.min()) / (x.max() - x.min() + eps)


def _heat_overlay(x01: np.ndarray, a01: np.ndarray, alpha_max: float = 0.75) -> np.ndarray:
    base = np.stack([x01] * 3, axis=-1)
    heat = matplotlib.colormaps["jet"](a01)[..., :3]
    alpha = (alpha_max * np.clip(a01, 0, 1))[..., None]
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)


def _prediction_overlay(x01: np.ndarray, pred: np.ndarray, gt: Optional[np.ndarray]) -> np.ndarray:
    """Yellow = predicted and in GT, red = predicted outside GT, green = GT contour."""
    import scipy.ndimage as ndi

    rgb = np.stack([x01] * 3, axis=-1).copy()
    pred = pred.astype(bool)
    if gt is not None:
        gt = gt.astype(bool)
        tp = pred & gt
        fp = pred & ~gt
        rgb[tp] = 0.5 * rgb[tp] + 0.5 * np.array([1.0, 1.0, 0.0])
        rgb[fp] = 0.5 * rgb[fp] + 0.5 * np.array([1.0, 0.0, 0.0])
        edge = gt & ~ndi.binary_erosion(gt)
        rgb[edge] = np.array([0.0, 1.0, 0.0])
    else:
        rgb[pred] = 0.5 * rgb[pred] + 0.5 * np.array([1.0, 1.0, 0.0])
    return rgb


def save_panel(
    path: str,
    image: np.ndarray,
    anom: np.ndarray,
    *,
    gt: Optional[np.ndarray] = None,
    pixel_threshold: Optional[float] = None,
    title: str = "",
    transpose: bool = True,
) -> None:
    """Save a panel figure. ``transpose=True`` shows NIfTI arrays (x, y) with x along columns."""
    tr = (lambda a: a.T) if transpose else (lambda a: a)
    img, amap = tr(image), tr(anom)
    gt_t = tr(gt) if gt is not None else None
    x01, a01 = _to_01(img), _to_01(amap)

    panels: List = [("Input", x01, "gray")]
    if gt_t is not None:
        panels.append(("Ground truth", (gt_t > 0).astype(np.float32), "gray"))
    panels.append(("Anomaly map", amap, "jet"))
    panels.append(("Overlay", _heat_overlay(x01, a01), None))
    if pixel_threshold is not None:
        panels.append((f"A >= {pixel_threshold:.4f}", _prediction_overlay(x01, amap >= pixel_threshold, gt_t), None))

    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.3))
    for ax, (name, arr, cmap) in zip(np.atleast_1d(axes), panels):
        ax.imshow(arr, cmap=cmap) if cmap else ax.imshow(arr)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
