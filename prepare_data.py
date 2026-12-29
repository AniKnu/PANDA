#!/usr/bin/env python3
"""Prepare raw MRI volumes for Panda (paper, Sec. 3.1 "Data Preparation").

Per volume:

1. move the slice axis to the last array axis (``--slice_axis``),
2. resample to ``--spacing`` mm (default 0.5 x 0.5 x 1.0),
3. resize to ``--size`` voxels (default 256 x 256 x 30),
4. min-max normalise intensities to [0, 1],
5. if an ROI mask (e.g. a uterus segmentation) is given: keep only the slices
   that contain ROI voxels and crop a ``--crop`` x ``--crop`` (default 96 x 96)
   in-plane window centred on the ROI bounding box.

Optional label masks (e.g. lesion annotations for test data) are transformed
with exactly the same resampling and crop (nearest neighbour). With
``--save_2d_slices`` every output slice is written as a separate 2D file
``<name>_slice<zz>.nii.gz`` instead of one volume (useful for test sets).

Steps 2-3 can be skipped with ``--spacing none`` / ``--size none``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from panda.data import list_nifti_files, strip_nii_suffix


def _parse_triplet(values: List[str], cast=float) -> Optional[Tuple]:
    if len(values) == 1 and values[0].lower() == "none":
        return None
    if len(values) != 3:
        raise ValueError(f"Expected 3 values or 'none', got {values}")
    return tuple(cast(v) for v in values)


def _index(dir_: Optional[str]) -> Dict[str, str]:
    return {strip_nii_suffix(p): p for p in list_nifti_files(dir_)} if dir_ else {}


def _zoom_to_shape(vol: np.ndarray, shape: Tuple[int, int, int], order: int) -> np.ndarray:
    factors = [t / s for t, s in zip(shape, vol.shape)]
    out = ndi.zoom(vol, factors, order=order)
    # zoom may be off by one voxel due to rounding: crop / pad to the exact shape
    res = np.zeros(shape, dtype=out.dtype)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(shape, out.shape))
    res[sl] = out[sl]
    return res


def spatial_normalise(vol: np.ndarray, spacing: Tuple[float, float, float], target_spacing, target_size, order: int):
    """Resample to ``target_spacing`` then resize to ``target_size``; returns (volume, effective spacing)."""
    sp = np.asarray(spacing, dtype=float)
    if target_spacing is not None:
        new_shape = tuple(max(1, int(round(n * s / t))) for n, s, t in zip(vol.shape, sp, target_spacing))
        vol = _zoom_to_shape(vol, new_shape, order)
        sp = np.asarray(target_spacing, dtype=float)
    if target_size is not None:
        sp = sp * np.asarray(vol.shape) / np.asarray(target_size)
        vol = _zoom_to_shape(vol, tuple(int(v) for v in target_size), order)
    return vol, tuple(float(s) for s in sp)


def crop_window(center: int, size: int, length: int) -> Tuple[int, int]:
    start = int(round(center - size / 2))
    start = max(0, min(start, length - size)) if length >= size else (length - size) // 2
    return start, start + size


def crop_pad(vol: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> np.ndarray:
    out = np.zeros((x1 - x0, y1 - y0) + vol.shape[2:], dtype=vol.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(vol.shape[0], x1), min(vol.shape[1], y1)
    out[sx0 - x0 : sx1 - x0, sy0 - y0 : sy1 - y0] = vol[sx0:sx1, sy0:sy1]
    return out


def save(vol: np.ndarray, spacing, path: Path) -> None:
    nib.save(nib.Nifti1Image(vol, np.diag(list(spacing)[:3] + [1.0])), str(path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images_dir", required=True, help="Raw volumes (NIfTI).")
    ap.add_argument("--output_dir", required=True, help="Output directory for prepared images.")
    ap.add_argument("--roi_masks_dir", default=None, help="ROI masks used for slice selection and cropping (same file names).")
    ap.add_argument("--roi_suffix", default="", help="ROI mask name = image name + suffix.")
    ap.add_argument("--label_masks_dir", default=None, help="Optional label masks transformed identically (e.g. lesions).")
    ap.add_argument("--label_suffix", default="", help="Label mask name = image name + suffix.")
    ap.add_argument("--label_output_dir", default=None, help="Where to write transformed label masks (default: <output_dir>_masks).")
    ap.add_argument("--slice_axis", type=int, default=2, help="Array axis of the (sagittal) slices in the raw volume.")
    ap.add_argument("--spacing", nargs="+", default=["0.5", "0.5", "1.0"], help="Target spacing in mm (after moving the slice axis last), or 'none'.")
    ap.add_argument("--size", nargs="+", default=["256", "256", "30"], help="Target size in voxels, or 'none'.")
    ap.add_argument("--crop", type=int, default=96, help="In-plane crop size around the ROI (0 = no crop).")
    ap.add_argument("--save_2d_slices", action="store_true", help="Write each output slice as its own 2D file instead of one volume.")
    args = ap.parse_args()

    target_spacing = _parse_triplet(args.spacing, float)
    target_size = _parse_triplet(args.size, int)
    roi_idx = _index(args.roi_masks_dir)
    lab_idx = _index(args.label_masks_dir)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lab_dir = Path(args.label_output_dir or f"{args.output_dir.rstrip('/')}_masks")
    if lab_idx:
        lab_dir.mkdir(parents=True, exist_ok=True)

    for path in list_nifti_files(args.images_dir):
        stem = strip_nii_suffix(path)
        nii = nib.load(path)
        vol = np.asarray(nii.get_fdata(), dtype=np.float32)
        if vol.ndim != 3:
            print(f"[skip] {stem}: expected a 3D volume, got {vol.shape}")
            continue
        zooms = list(nii.header.get_zooms()[:3])
        vol = np.moveaxis(vol, args.slice_axis, -1)
        zooms.append(zooms.pop(args.slice_axis))

        vol, sp = spatial_normalise(vol, zooms, target_spacing, target_size, order=1)
        lo, hi = float(vol.min()), float(vol.max())
        vol = ((vol - lo) / max(hi - lo, 1e-8)).astype(np.float32)

        def load_mask(idx: Dict[str, str], suffix: str) -> Optional[np.ndarray]:
            p = idx.get(stem + suffix)
            if p is None:
                return None
            m = np.moveaxis(np.asarray(nib.load(p).get_fdata()), args.slice_axis, -1)
            m, _ = spatial_normalise((m > 0).astype(np.float32), zooms, target_spacing, target_size, order=0)
            return (m > 0.5).astype(np.uint8)

        roi = load_mask(roi_idx, args.roi_suffix)
        lab = load_mask(lab_idx, args.label_suffix)
        if roi_idx and roi is None:
            print(f"[skip] {stem}: no ROI mask")
            continue
        if lab_idx and lab is None:
            print(f"[warn] {stem}: no label mask, writing an empty one")
            lab = np.zeros(vol.shape, dtype=np.uint8)

        if roi is not None:
            zs = np.where(roi.any(axis=(0, 1)))[0]
            if zs.size == 0:
                print(f"[skip] {stem}: empty ROI mask")
                continue
            vol, roi = vol[..., zs], roi[..., zs]
            lab = lab[..., zs] if lab is not None else None
            if args.crop > 0:
                xs, ys = np.where(roi.any(axis=2))
                cx, cy = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0
                x0, x1 = crop_window(cx, args.crop, vol.shape[0])
                y0, y1 = crop_window(cy, args.crop, vol.shape[1])
                vol = crop_pad(vol, x0, x1, y0, y1)
                lab = crop_pad(lab, x0, x1, y0, y1) if lab is not None else None

        if args.save_2d_slices:
            for z in range(vol.shape[-1]):
                save(vol[..., z], sp, out_dir / f"{stem}_slice{z:02d}.nii.gz")
                if lab is not None:
                    save(lab[..., z], sp, lab_dir / f"{stem}_slice{z:02d}{args.label_suffix}.nii.gz")
        else:
            save(vol, sp, out_dir / f"{stem}.nii.gz")
            if lab is not None:
                save(lab, sp, lab_dir / f"{stem}{args.label_suffix}.nii.gz")
        print(f"[ok] {stem}: {vol.shape}")


if __name__ == "__main__":
    main()
