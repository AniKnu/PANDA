"""Data loading: NIfTI discovery, subject-level train/val split and a cached slice dataset."""

from __future__ import annotations

import math
import os
import random
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

T = TypeVar("T")

DEFAULT_SUBJECT_REGEX = r"^(sub-[A-Za-z0-9]+)"


# ----------------------------------------------------------------------------
# File handling
# ----------------------------------------------------------------------------
def list_nifti_files(root: str, recursive: bool = True) -> List[str]:
    """All ``*.nii`` / ``*.nii.gz`` files below ``root`` (sorted). Hidden files are skipped."""
    p = Path(root)
    if not p.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    pattern = "**/*.nii*" if recursive else "*.nii*"
    files = sorted(
        str(x)
        for x in p.glob(pattern)
        if x.is_file() and not x.name.startswith(".") and (x.name.endswith(".nii") or x.name.endswith(".nii.gz"))
    )
    if not files:
        raise RuntimeError(f"No NIfTI files found under: {root}")
    return files


def strip_nii_suffix(name: str) -> str:
    name = os.path.basename(name)
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return name


def load_slices(path: str) -> List[np.ndarray]:
    """Load a 2D image or a 3D volume and return its 2D slices along the last axis."""
    vol = np.asarray(nib.load(path).get_fdata(), dtype=np.float32)
    if vol.ndim == 2:
        return [vol]
    if vol.ndim == 4 and vol.shape[-1] == 1:
        vol = vol[..., 0]
    if vol.ndim != 3:
        raise ValueError(f"Expected a 2D image or 3D volume, got shape {vol.shape} from {path}")
    return [np.ascontiguousarray(vol[:, :, i]) for i in range(vol.shape[-1])]


def extract_subject_id(path: str, subject_regex: Optional[str] = DEFAULT_SUBJECT_REGEX) -> Optional[str]:
    """Subject ID from the file name via ``subject_regex`` (first capture group)."""
    if not subject_regex:
        return None
    m = re.search(subject_regex, os.path.basename(path))
    if not m:
        return None
    return m.group(1) if m.groups() else m.group(0)


# ----------------------------------------------------------------------------
# Augmentation (optional; the final model uses none)
# ----------------------------------------------------------------------------
class MRIAugmentation:
    """Mild MRI augmentation for ``[1, H, W]`` slices (only used if ``augmentations_per_slice > 0``).

    Horizontal flip; affine (rotation, translation, isotropic scale) applied on a
    reflect-padded canvas and cropped back, so no black corners appear; gamma;
    multiplicative contrast; additive Gaussian noise.
    """

    pad_frac = 0.15

    def __init__(
        self,
        p_flip: float = 0.5,
        p_affine: float = 0.5,
        p_gamma: float = 0.7,
        p_contrast: float = 0.5,
        p_noise: float = 0.3,
        max_rotate_deg: float = 10.0,
        gamma_range: Tuple[float, float] = (0.7, 1.5),
        contrast_range: Tuple[float, float] = (0.8, 1.2),
        noise_std_max: float = 0.05,
        translate_frac: float = 0.05,
        scale_range: Tuple[float, float] = (0.95, 1.05),
    ):
        self.p_flip = p_flip
        self.p_affine = p_affine
        self.p_gamma = p_gamma
        self.p_contrast = p_contrast
        self.p_noise = p_noise
        self.max_rotate_deg = max_rotate_deg
        self.gamma_range = gamma_range
        self.contrast_range = contrast_range
        self.noise_std_max = noise_std_max
        self.translate_frac = translate_frac
        self.scale_range = scale_range

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        h0, w0 = x.shape[-2], x.shape[-1]

        if random.random() < self.p_flip:
            x = x.flip(-1)

        if random.random() < self.p_affine:
            angle = random.uniform(-self.max_rotate_deg, self.max_rotate_deg)
            tx = random.uniform(-self.translate_frac, self.translate_frac)
            ty = random.uniform(-self.translate_frac, self.translate_frac)
            sc = random.uniform(*self.scale_range)
            theta = math.radians(angle)
            cos_a = math.cos(theta) * sc
            sin_a = math.sin(theta) * sc
            mat = torch.tensor([[cos_a, -sin_a, tx], [sin_a, cos_a, ty]], dtype=x.dtype)

            pad = int(math.ceil(min(h0, w0) * self.pad_frac))
            x_padded = F.pad(x.unsqueeze(0), [pad, pad, pad, pad], mode="reflect")
            ph, pw = x_padded.shape[-2], x_padded.shape[-1]
            grid = F.affine_grid(mat.unsqueeze(0), (1, 1, ph, pw), align_corners=True)
            x_rot = F.grid_sample(x_padded, grid, mode="bilinear", padding_mode="border", align_corners=True)
            ch = (ph - h0) // 2
            cw = (pw - w0) // 2
            x = x_rot[0, :, ch : ch + h0, cw : cw + w0]

        if random.random() < self.p_gamma:
            gamma = random.uniform(*self.gamma_range)
            x_min, x_max = x.amin(), x.amax()
            span = (x_max - x_min).clamp_min(1e-6)
            x01 = ((x - x_min) / span).clamp(0.0, 1.0).pow(gamma)
            x = x01 * span + x_min

        if random.random() < self.p_contrast:
            factor = random.uniform(*self.contrast_range)
            mean = x.mean()
            x = (x - mean) * factor + mean

        if random.random() < self.p_noise:
            std = random.uniform(0.0, self.noise_std_max)
            x = x + torch.randn_like(x) * std

        return x


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class CachedSliceDataset(Dataset):
    """Caches all 2D slices of the given NIfTI files in RAM.

    Each raw slice yields ``1 + augmentations_per_slice`` samples per epoch:
    view 0 is the raw slice, views > 0 are passed through ``transform``.
    Samples are float tensors ``[1, H, W]``.
    """

    def __init__(
        self,
        files: Sequence[str],
        transform: Optional[Callable] = None,
        augmentations_per_slice: int = 0,
        cache_in_fp16: bool = False,
    ) -> None:
        self.files = list(files)
        self.transform = transform
        self.augmentations_per_slice = int(max(0, augmentations_per_slice))
        self.views_per_slice = 1 + self.augmentations_per_slice
        self.cache: List[torch.Tensor] = []
        for f in self.files:
            for sl in load_slices(f):
                t = torch.as_tensor(sl, dtype=torch.float32).unsqueeze(0)
                self.cache.append(t.half() if cache_in_fp16 else t)

    def __len__(self) -> int:
        return len(self.cache) * self.views_per_slice

    def __getitem__(self, index: int) -> torch.Tensor:
        raw_i = index // self.views_per_slice
        view_id = index % self.views_per_slice
        x = self.cache[raw_i].clone().float().contiguous()
        if view_id > 0 and self.transform is not None:
            out = self.transform(x)
            if out is not None:
                x = torch.as_tensor(out, dtype=torch.float32)
                if x.ndim == 2:
                    x = x.unsqueeze(0)
        return x


# ----------------------------------------------------------------------------
# Subject-level split
# ----------------------------------------------------------------------------
def _subsample(items: Sequence[T], frac: Optional[float], seed: int) -> List[T]:
    """Deterministic subsample of ``items`` by fraction (``None`` keeps all)."""
    items = list(items)
    if frac is None:
        return items
    if not (0.0 < float(frac) <= 1.0):
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    n = max(1, min(int(round(len(items) * float(frac))), len(items)))
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(items)), k=n))
    return [items[i] for i in idx]


def group_by_subject(files: Sequence[str], subject_regex: Optional[str]) -> List[List[str]]:
    """Groups files of the same subject; files without a subject ID form their own group.

    Order: subjects sorted by ID, followed by the ungrouped files sorted by path.
    """
    by_subject: Dict[str, List[str]] = {}
    no_id: List[str] = []
    for f in files:
        sid = extract_subject_id(f, subject_regex)
        if sid is None:
            no_id.append(f)
        else:
            by_subject.setdefault(sid, []).append(f)
    groups = [by_subject[s] for s in sorted(by_subject)]
    groups += [[f] for f in sorted(no_id)]
    return groups


def split_train_val(
    files: Sequence[str],
    *,
    train_frac: float = 0.8,
    seed: int = 42,
    subject_regex: Optional[str] = DEFAULT_SUBJECT_REGEX,
    train_subset_frac: Optional[float] = None,
    synthetic_files: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Subject-level split of the real healthy volumes; synthetic data is added to training only.

    ``train_subset_frac`` (data-scaling experiments) subsamples the train and val
    subjects and the synthetic files by the same fraction.
    """
    groups = group_by_subject(files, subject_regex)
    random.Random(seed).shuffle(groups)

    n_train = int(round(len(groups) * train_frac))
    train_groups = _subsample(groups[:n_train], train_subset_frac, seed + 123)
    val_groups = _subsample(groups[n_train:], train_subset_frac, seed + 789)

    train_files = [p for g in train_groups for p in g]
    val_files = [p for g in val_groups for p in g]

    synth: List[str] = []
    if synthetic_files:
        synth = _subsample(list(synthetic_files), train_subset_frac, seed + 456)

    print("[data] subjects/groups: train={} val={}".format(len(train_groups), len(val_groups)))
    print("[data] volumes: real train={} val={} synthetic train={}".format(len(train_files), len(val_files), len(synth)))
    if not val_files:
        raise RuntimeError("Validation split is empty: provide more subjects or lower --train_frac.")

    return train_files + synth, val_files


def make_loaders(
    train_files: Sequence[str],
    val_files: Sequence[str],
    *,
    batch_size: int = 32,
    num_workers: int = 4,
    augmentations_per_slice: int = 0,
    cache_in_fp16: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    transform = MRIAugmentation() if augmentations_per_slice > 0 else None
    train_ds = CachedSliceDataset(train_files, transform, augmentations_per_slice, cache_in_fp16)
    val_ds = CachedSliceDataset(val_files, None, 0, cache_in_fp16)
    print(f"[data] slices: train={len(train_ds.cache)} (samples/epoch={len(train_ds)}) val={len(val_ds)}")

    if len(train_ds) < batch_size or len(val_ds) < batch_size:
        raise RuntimeError(
            f"Need at least batch_size={batch_size} slices in both splits "
            f"(train={len(train_ds)}, val={len(val_ds)}); last incomplete batches are dropped."
        )

    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return (
        DataLoader(train_ds, shuffle=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
    )
