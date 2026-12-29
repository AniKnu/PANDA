"""Checkpoint I/O and single-slice inference."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .model import PandaConfig, PandaModel, tokens_to_anomaly_map
from .preprocessing import DinoPreprocessConfig, DinoTorchPreprocessor


def resolve_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU.")
        return torch.device("cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        print("[warn] MPS not available, falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device)


def save_checkpoint(
    path: str,
    model: PandaModel,
    preprocess_cfg: DinoPreprocessConfig,
    **extra,
) -> None:
    """Only the trainable parts (bottleneck, decoder) are stored; the encoder is re-downloaded."""
    ckpt = {
        "model_cfg": model.cfg.to_dict(),
        "preprocess_cfg": asdict(preprocess_cfg),
        "bottleneck": model.bottleneck.state_dict(),
        "decoder": model.decoder.state_dict(),
        **extra,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)


def load_model(ckpt_path: str, device: torch.device) -> Tuple[PandaModel, DinoTorchPreprocessor, Dict]:
    """Rebuild model + preprocessor from a checkpoint (eval mode)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_cfg" not in ckpt:
        raise RuntimeError(f"{ckpt_path} has no 'model_cfg' entry.")
    cfg = PandaConfig.from_dict(ckpt["model_cfg"])
    model = PandaModel(cfg)
    model.bottleneck.load_state_dict(ckpt["bottleneck"])
    model.decoder.load_state_dict(ckpt["decoder"])
    model.to(device).eval()

    pcfg = DinoPreprocessConfig(**ckpt.get("preprocess_cfg", {}))
    preproc = DinoTorchPreprocessor.from_processor(model.processor, pcfg).to(device).eval()
    return model, preproc, ckpt


@torch.no_grad()
def infer_slice(
    model: PandaModel,
    preproc: DinoTorchPreprocessor,
    slice_2d: np.ndarray,
    device: torch.device,
) -> Tuple[float, np.ndarray]:
    """Anomaly map of one 2D slice at its native resolution ``[H, W]`` (+ pooled token score)."""
    H, W = slice_2d.shape
    x = torch.from_numpy(np.ascontiguousarray(slice_2d, dtype=np.float32))[None, None].to(device)
    out = model(preproc(x))
    amap = tokens_to_anomaly_map(out["anomaly_tokens"], model.patch_size, model.cfg.token_smooth_kernel)
    amap = F.interpolate(amap, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return float(out["pooled_score"].item()), amap.float().cpu().numpy()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
