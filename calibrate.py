#!/usr/bin/env python3
"""Calibrate the frame-level decision thresholds on healthy data only.

Runs the trained model on every slice of every healthy volume and writes
``calibration.json`` with

* ``tau_ref``   - ``--pixel_percentile`` of all healthy pixel anomaly values,
* ``tau_slice`` - ``--slice_percentile`` of the per-slice score
  ``s(x) = mean(A(x) > tau_ref)`` over all healthy slices.

No anomalous data or labels are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from panda.data import list_nifti_files, load_slices
from panda.inference import infer_slice, load_model, resolve_device
from panda.scoring import apply_body_mask, calibrate_from_maps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Checkpoint from train.py (best.pt).")
    ap.add_argument("--healthy_dir", required=True, help="Healthy volumes (e.g. the real training data directory).")
    ap.add_argument("--output", default=None, help="Output JSON (default: calibration.json next to the checkpoint).")
    ap.add_argument("--pixel_percentile", type=float, default=90.0, help="Percentile of healthy pixel scores -> tau_ref.")
    ap.add_argument("--slice_percentile", type=float, default=90.0, help="Percentile of healthy frame scores -> tau_slice.")
    ap.add_argument("--no_body_mask", action="store_true", help="Do not zero the anomaly map outside the body.")
    ap.add_argument("--body_mask_percentile", type=float, default=5.0, help="Intensity percentile separating body from background.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model, preproc, _ = load_model(args.ckpt, device)
    use_bm = not args.no_body_mask

    files = list_nifti_files(args.healthy_dir)
    print(f"[calib] {len(files)} healthy files")
    maps = []
    for i, f in enumerate(files, 1):
        for sl in load_slices(f):
            _, am = infer_slice(model, preproc, sl, device)
            maps.append(apply_body_mask(am, sl, use_bm, args.body_mask_percentile))
        if i % 25 == 0 or i == len(files):
            print(f"[calib] {i}/{len(files)} files, {len(maps)} slices", flush=True)

    calib = calibrate_from_maps(
        maps,
        pixel_percentile=args.pixel_percentile,
        slice_percentile=args.slice_percentile,
        use_body_mask=use_bm,
        body_mask_percentile=args.body_mask_percentile,
        n_files=len(files),
    )
    out = Path(args.output) if args.output else Path(args.ckpt).with_name("calibration.json")
    calib.save(str(out))

    s = np.asarray([float((m > calib.tau_ref).mean()) for m in maps])
    print(f"[calib] tau_ref (p{args.pixel_percentile:g} healthy pixels) = {calib.tau_ref:.6f}")
    print(f"[calib] healthy s(x): mean={s.mean():.4f}  p95={np.percentile(s, 95):.4f}  p99={np.percentile(s, 99):.4f}")
    print(f"[calib] tau_slice (p{args.slice_percentile:g} healthy s(x)) = {calib.tau_slice:.6f}")
    print(f"[calib] saved {out}")


if __name__ == "__main__":
    main()
