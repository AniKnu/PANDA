"""Model-side intensity and geometry preprocessing.

A grayscale slice ``[B, 1, H, W]`` is turned into DINOv3 ``pixel_values``
``[B, 3, S, S]``:

1. replicate the channel to RGB,
2. pad to square (no-op for square inputs),
3. bilinear resize to ``S x S`` (224 by default),
4. per-slice robust percentile scaling to [0, 1] (1st-99th percentile),
5. ImageNet mean/std normalisation (taken from the DINOv3 image processor).

The same preprocessing is used for training, calibration, evaluation and
prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantile_hw(x: torch.Tensor, q: float) -> torch.Tensor:
    """Per-sample, per-channel quantile over H x W. ``x: [B,C,H,W] -> [B,C,1,1]``."""
    if x.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
    b, c, h, w = x.shape
    flat = x.reshape(b, c, h * w)
    return torch.quantile(flat, q, dim=-1, keepdim=True).unsqueeze(-1)


@dataclass
class DinoPreprocessConfig:
    image_size: int = 224
    center_crop_square: bool = False
    pad_to_square: bool = True
    lo_q: float = 0.01
    hi_q: float = 0.99


class DinoTorchPreprocessor(nn.Module):
    """Torch-side preprocessing ``[B,1,H,W] -> [B,3,S,S]`` (see module docstring)."""

    def __init__(
        self,
        image_mean: Sequence[float],
        image_std: Sequence[float],
        cfg: Optional[DinoPreprocessConfig] = None,
    ):
        super().__init__()
        self.cfg = cfg or DinoPreprocessConfig()
        mean = torch.tensor(list(image_mean), dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(list(image_std), dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)
        self.S = int(self.cfg.image_size)

    @classmethod
    def from_processor(cls, processor, cfg: Optional[DinoPreprocessConfig] = None) -> "DinoTorchPreprocessor":
        return cls(processor.image_mean, processor.image_std, cfg)

    @staticmethod
    def _center_crop_square(x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        s = min(h, w)
        top = (h - s) // 2
        left = (w - s) // 2
        return x[:, :, top : top + s, left : left + s]

    @staticmethod
    def _pad_to_square(x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        s = max(h, w)
        pad_h = s - h
        pad_w = s - w
        return F.pad(
            x,
            (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2),
            mode="constant",
            value=0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected [B,1,H,W], got {tuple(x.shape)}")

        x = x.repeat(1, 3, 1, 1)

        if self.cfg.center_crop_square:
            x = self._center_crop_square(x)
        elif self.cfg.pad_to_square:
            x = self._pad_to_square(x)

        x = F.interpolate(x, size=(self.S, self.S), mode="bilinear", align_corners=False)

        lo = quantile_hw(x, float(self.cfg.lo_q))
        hi = quantile_hw(x, float(self.cfg.hi_q))
        x = (x - lo) / (hi - lo).clamp_min(1e-6)
        x = x.clamp(0.0, 1.0)

        return (x - self.mean) / self.std
