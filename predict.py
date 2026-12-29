#!/usr/bin/env python3
"""Run Panda on new (unlabelled) images.

For every input file it writes

* ``<name>_anomaly.nii.gz`` - the pixel-level anomaly map (same shape and affine
  as the input; 3D inputs are processed slice by slice along the last axis),
* one row per slice in ``scores.csv`` with the frame score ``s(x)`` and, if a
  calibration file is given, the flag ``s(x) >= tau_slice``,
* optionally PNG panels (``--save_png``).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np

from panda.data import list_nifti_files, load_slices, strip_nii_suffix
from panda.inference import infer_slice, load_model, resolve_device
from panda.scoring import Calibration, apply_body_mask, score_frac_above, score_max


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="A NIfTI file or a directory of NIfTI files.")
    ap.add_argument("--calibration", default=None, help="calibration.json from calibrate.py.")
    ap.add_argument("--output_dir", default="results/predict")
    ap.add_argument("--save_png", action="store_true")
    ap.add_argument("--png_threshold", type=float, default=None, help="Pixel threshold drawn in the PNG panels (optional).")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, preproc, _ = load_model(args.ckpt, device)
    calib = Calibration.load(args.calibration) if args.calibration else None
    use_bm = calib.use_body_mask if calib else True
    bm_pct = calib.body_mask_percentile if calib else 5.0

    inp = Path(args.input)
    files = [str(inp)] if inp.is_file() else list_nifti_files(str(inp))

    rows = []
    for f in files:
        stem = strip_nii_suffix(f)
        img = nib.load(f)
        slices = load_slices(f)
        maps = []
        for z, sl in enumerate(slices):
            _, am = infer_slice(model, preproc, sl, device)
            maps.append(am)
            am_m = apply_body_mask(am, sl, use_bm, bm_pct)
            row = {"file": Path(f).name, "slice": z, "score_max": score_max(am_m)}
            if calib is not None:
                s = score_frac_above(am_m, calib.tau_ref)
                row.update({"score_frac_above": s, "flagged": int(s >= calib.tau_slice)})
            rows.append(row)
            if args.save_png:
                from panda.visualization import save_panel

                title = f"{stem} z={z}" + (f" | s={row['score_frac_above']:.3f} flagged={row['flagged']}" if calib else "")
                save_panel(str(out_dir / f"{stem}_z{z:03d}.png"), sl, am, pixel_threshold=args.png_threshold, title=title)

        vol = maps[0] if len(maps) == 1 and img.ndim == 2 else np.stack(maps, axis=-1)
        if img.ndim == 4:
            vol = vol[..., None]
        nib.save(nib.Nifti1Image(vol.astype(np.float32), img.affine), str(out_dir / f"{stem}_anomaly.nii.gz"))
        n_flag = sum(r.get("flagged", 0) for r in rows if r["file"] == Path(f).name)
        print(f"{Path(f).name}: {len(slices)} slice(s)" + (f", {n_flag} flagged" if calib else ""))

    keys = list(rows[0].keys())
    with open(out_dir / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
