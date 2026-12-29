#!/usr/bin/env python3
"""Evaluate Panda on a labelled test set (pixel level and frame level).

Pixel level (all pixels of all test slices, no body mask):
  AUROC, AUPRC, and accuracy / precision / sensitivity / specificity / F1 / Dice
  at a pixel threshold. By default the threshold maximises Dice over the whole
  test set (oracle upper bound, as in the paper); pass ``--pixel_threshold`` to
  use a fixed value instead.

Frame level (one label per slice: anomalous if its mask has any foreground):
  AUROC / AUPRC of ``s(x) = mean(A(x) > tau_ref)`` and, with ``tau_slice`` from
  ``calibrate.py``, accuracy / precision / sensitivity / specificity of the flag
  ``s(x) >= tau_slice``.

Test images may be 2D slices or 3D volumes (every slice along the last axis is a
sample). Each image needs a mask with the same file name (plus an optional
``--mask_suffix``) in ``--masks_dir``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from panda.data import list_nifti_files, load_slices, strip_nii_suffix
from panda.inference import infer_slice, load_model, resolve_device, sync
from panda.metrics import best_dice_threshold, binary_metrics, safe_auprc, safe_auroc
from panda.scoring import Calibration, apply_body_mask, frame_scores


def index_masks(masks_dir: str) -> Dict[str, str]:
    return {strip_nii_suffix(m): m for m in list_nifti_files(masks_dir)}


def load_mask_slices(path: str) -> List[np.ndarray]:
    return [(m > 0).astype(np.uint8) for m in load_slices(path)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images_dir", required=True, help="Test images (anomalous and healthy).")
    ap.add_argument("--masks_dir", required=True, help="Binary anomaly masks (all-zero for healthy slices).")
    ap.add_argument("--calibration", default=None, help="calibration.json from calibrate.py (enables frame flagging).")
    ap.add_argument("--output_dir", default="results/eval")
    ap.add_argument("--mask_suffix", default="", help="Mask name = image name + suffix, e.g. '_seg'.")
    ap.add_argument("--missing_mask_is_healthy", action="store_true", help="Treat images without a mask as healthy instead of skipping them.")
    ap.add_argument("--pixel_threshold", type=float, default=None, help="Fixed pixel threshold (default: Dice-optimal on the test set).")
    ap.add_argument("--n_dice_thresholds", type=int, default=400)
    ap.add_argument("--save_visuals", type=int, default=0, help="Save PNG panels for this many slices (-1 = all).")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, preproc, _ = load_model(args.ckpt, device)
    calib: Optional[Calibration] = Calibration.load(args.calibration) if args.calibration else None
    use_bm = calib.use_body_mask if calib else True
    bm_pct = calib.body_mask_percentile if calib else 5.0
    tau_ref = calib.tau_ref if calib else None
    if calib is None:
        print("[warn] No --calibration given: frame-level flagging and s(x) are skipped.")

    mask_index = index_masks(args.masks_dir)
    images = list_nifti_files(args.images_dir)

    records, runtimes = [], []
    all_scores: List[np.ndarray] = []
    all_gt: List[np.ndarray] = []

    for img_path in images:
        stem = strip_nii_suffix(img_path)
        mpath = mask_index.get(stem + args.mask_suffix)
        slices = load_slices(img_path)
        if mpath is None:
            if not args.missing_mask_is_healthy:
                print(f"[warn] no mask for {os.path.basename(img_path)}, skipped")
                continue
            masks = [np.zeros_like(s, dtype=np.uint8) for s in slices]
        else:
            masks = load_mask_slices(mpath)
        if len(masks) != len(slices) or any(m.shape != s.shape for m, s in zip(masks, slices)):
            raise ValueError(f"Image/mask shape mismatch for {img_path} and {mpath}")

        for z, (sl, gt) in enumerate(zip(slices, masks)):
            sync(device)
            t0 = time.perf_counter()
            _, anom = infer_slice(model, preproc, sl, device)
            sync(device)
            runtimes.append(time.perf_counter() - t0)

            fs = frame_scores(apply_body_mask(anom, sl, use_bm, bm_pct), tau_ref)
            name = stem if len(slices) == 1 else f"{stem}__z{z:03d}"
            records.append({"case": name, "label": int(gt.sum() > 0), "image": sl, "gt": gt, "anom": anom, **fs})
            all_scores.append(anom.ravel().astype(np.float32))
            all_gt.append(gt.ravel())

    if not records:
        raise RuntimeError("No test slices evaluated (check file names / --mask_suffix).")

    # ---------------- pixel level ----------------
    s_all = np.concatenate(all_scores)
    g_all = np.concatenate(all_gt).astype(np.uint8)
    if args.pixel_threshold is not None:
        px_thr, px_method = float(args.pixel_threshold), "fixed"
    else:
        _, px_thr = best_dice_threshold(s_all, g_all, n_thresh=args.n_dice_thresholds)
        px_method = "dice_optimal_on_test (oracle)"
    pix = binary_metrics(g_all, s_all >= px_thr)
    pixel = {
        "n_slices": len(records),
        "n_pixels": int(g_all.size),
        "positive_pixel_fraction": float(g_all.mean()),
        "AUROC": safe_auroc(g_all, s_all),
        "AUPRC": safe_auprc(g_all, s_all),
        "threshold": px_thr,
        "threshold_method": px_method,
        **pix,
        "dice": pix["f1"],
    }

    # ---------------- frame level ----------------
    y = np.asarray([r["label"] for r in records])
    frame: Dict[str, object] = {"n_anomalous": int(y.sum()), "n_healthy": int((1 - y).sum())}
    score_keys = [k for k in records[0] if k.startswith("score_")]
    for k in score_keys:
        v = np.asarray([r[k] for r in records], dtype=np.float64)
        frame[f"AUROC_{k}"] = safe_auroc(y, v)
        frame[f"AUPRC_{k}"] = safe_auprc(y, v)
    if calib is not None:
        pred = np.asarray([r["score_frac_above"] >= calib.tau_slice for r in records], dtype=np.uint8)
        for r, p in zip(records, pred):
            r["flagged"] = int(p)
        fm = binary_metrics(y, pred)
        frame.update({"tau_ref": calib.tau_ref, "tau_slice": calib.tau_slice,
                      **{k: fm[k] for k in ["tp", "fp", "tn", "fn", "accuracy", "precision", "sensitivity", "specificity"]}})

    rt = np.asarray(runtimes)
    timing = {"mean_seconds_per_slice": float(rt.mean()), "slices_per_second": float(rt.size / rt.sum()), "device": str(device)}

    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"pixel": pixel, "frame": frame, "timing": timing}, f, indent=2)

    cols = ["case", "label"] + score_keys + (["flagged"] if calib else [])
    with open(out_dir / "per_case.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["pixel_AUROC", "best_dice"])
        for r in records:
            d, _ = best_dice_threshold(r["anom"].ravel(), r["gt"].ravel(), n_thresh=200)
            w.writerow([r[c] for c in cols] + [safe_auroc(r["gt"].ravel(), r["anom"].ravel()), d])

    if args.save_visuals:
        from panda.visualization import save_panel

        vis_dir = out_dir / "visuals"
        vis_dir.mkdir(exist_ok=True)
        n = len(records) if args.save_visuals < 0 else min(args.save_visuals, len(records))
        for r in records[:n]:
            title = f"{r['case']} | label={r['label']}" + (f" | flagged={r['flagged']}" if calib else "")
            save_panel(str(vis_dir / f"{r['case']}.png"), r["image"], r["anom"], gt=r["gt"], pixel_threshold=px_thr, title=title)

    print("\n================ Panda evaluation ================")
    print(f"slices: {len(records)} ({frame['n_anomalous']} anomalous, {frame['n_healthy']} healthy)")
    print(f"PIXEL  AUROC={pixel['AUROC']:.4f} AUPRC={pixel['AUPRC']:.4f} | thr={px_thr:.6f} ({px_method})")
    print(f"       Acc={pix['accuracy']:.4f} Prec={pix['precision']:.4f} Sens={pix['sensitivity']:.4f} "
          f"Spec={pix['specificity']:.4f} F1/Dice={pix['f1']:.4f}")
    for k in score_keys:
        print(f"FRAME  AUROC[{k}]={frame[f'AUROC_{k}']:.4f}")
    if calib is not None:
        print(f"FRAME  flag s(x) >= {calib.tau_slice:.6f}: Acc={frame['accuracy']:.4f} Prec={frame['precision']:.4f} "
              f"Sens={frame['sensitivity']:.4f} Spec={frame['specificity']:.4f}")
    print(f"TIME   {timing['mean_seconds_per_slice']:.4f} s/slice = {timing['slices_per_second']:.1f} slices/s on {device}")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
