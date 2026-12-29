"""Post-processing: body mask, frame-level scores and healthy-data calibration.

Frame-level score (paper, Eq. 3): fraction of pixels whose anomaly value exceeds
a pixel-level reference threshold ``tau_ref``::

    s(x) = mean( A(x) > tau_ref )

Both ``tau_ref`` (percentile of healthy pixel scores) and the frame decision
threshold ``tau_slice`` (percentile of ``s(x)`` over healthy slices) are
calibrated on healthy data only. A frame is flagged if ``s(x) >= tau_slice``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import scipy.ndimage as ndi


def compute_body_mask(slice_2d: np.ndarray, threshold_percentile: float = 5.0) -> np.ndarray:
    """Foreground = intensity above the given percentile, closed (2 iterations), largest component."""
    thr = np.percentile(slice_2d, threshold_percentile)
    mask = (slice_2d > thr).astype(np.uint8)
    mask = ndi.binary_closing(mask, iterations=2).astype(np.uint8)
    labels, n_labels = ndi.label(mask)
    if n_labels > 1:
        sizes = ndi.sum(mask, labels, range(1, n_labels + 1))
        mask = (labels == (int(np.argmax(sizes)) + 1)).astype(np.uint8)
    return mask


def apply_body_mask(anom: np.ndarray, slice_2d: np.ndarray, use_body_mask: bool, body_mask_percentile: float = 5.0) -> np.ndarray:
    if not use_body_mask:
        return anom
    return anom * compute_body_mask(slice_2d, body_mask_percentile).astype(anom.dtype)


def score_frac_above(anom: np.ndarray, tau_ref: float) -> float:
    """Fraction of pixels with anomaly value strictly above ``tau_ref``."""
    return float((anom > tau_ref).mean())


def score_max(anom: np.ndarray) -> float:
    return float(anom.max())


def score_topk_mean(anom: np.ndarray, k_pct: float = 5.0) -> float:
    flat = anom.ravel()
    k = max(1, int(np.ceil(len(flat) * k_pct / 100.0)))
    return float(np.partition(flat, -k)[-k:].mean())


def frame_scores(anom_masked: np.ndarray, tau_ref: Optional[float]) -> Dict[str, float]:
    """All frame-level scores reported by ``evaluate.py`` (computed on the body-masked map)."""
    out = {
        "score_max": score_max(anom_masked),
        "score_topk5_mean": score_topk_mean(anom_masked, 5.0),
    }
    if tau_ref is not None:
        out["score_frac_above"] = score_frac_above(anom_masked, tau_ref)
    return out


@dataclass
class Calibration:
    tau_ref: float
    tau_slice: float
    pixel_percentile: float
    slice_percentile: float
    use_body_mask: bool
    body_mask_percentile: float
    n_slices: int
    n_files: int

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Calibration":
        with open(path) as f:
            return cls(**json.load(f))


def calibrate_from_maps(
    healthy_maps: Iterable[np.ndarray],
    *,
    pixel_percentile: float = 90.0,
    slice_percentile: float = 90.0,
    use_body_mask: bool = True,
    body_mask_percentile: float = 5.0,
    n_files: int = 0,
) -> Calibration:
    """Derive ``tau_ref`` and ``tau_slice`` from (body-masked) anomaly maps of healthy slices.

    ``tau_ref`` is the ``pixel_percentile`` of all healthy pixel values;
    ``tau_slice`` is the ``slice_percentile`` of ``s(x)`` over the healthy slices.
    """
    maps = list(healthy_maps)
    if not maps:
        raise RuntimeError("No healthy slices for calibration.")
    all_px = np.concatenate([m.ravel() for m in maps]).astype(np.float32)
    tau_ref = float(np.percentile(all_px, pixel_percentile))
    s = np.asarray([score_frac_above(m, tau_ref) for m in maps], dtype=np.float32)
    tau_slice = float(np.percentile(s, slice_percentile))
    return Calibration(
        tau_ref=tau_ref,
        tau_slice=tau_slice,
        pixel_percentile=float(pixel_percentile),
        slice_percentile=float(slice_percentile),
        use_body_mask=bool(use_body_mask),
        body_mask_percentile=float(body_mask_percentile),
        n_slices=len(maps),
        n_files=int(n_files),
    )
