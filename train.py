#!/usr/bin/env python3
"""Train Panda on healthy pelvic MRI slices.

Only the noisy bottleneck and the decoder are trained; the DINOv3 encoder stays
frozen. The checkpoint with the lowest validation loss is kept as ``best.pt``.
Defaults reproduce the final model of the paper.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from panda.data import DEFAULT_SUBJECT_REGEX, list_nifti_files, make_loaders, split_train_val
from panda.inference import resolve_device, save_checkpoint
from panda.model import PandaConfig, PandaModel
from panda.preprocessing import DinoPreprocessConfig, DinoTorchPreprocessor


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    d = PandaConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = ap.add_argument_group("data")
    g.add_argument("--data_dir", required=True, help="Healthy training volumes (NIfTI, searched recursively).")
    g.add_argument("--synthetic_dir", default=None, help="Optional synthetic healthy images, added to the training split only.")
    g.add_argument("--subject_regex", default=DEFAULT_SUBJECT_REGEX,
                   help="Regex on the file name whose first group is the subject ID (for the subject-level split). "
                        "Files without a match are treated as separate subjects. Use '' to disable grouping.")
    g.add_argument("--train_frac", type=float, default=0.8, help="Fraction of subjects used for training.")
    g.add_argument("--train_subset_frac", type=float, default=None, help="Use only this fraction of the data (data-scaling experiments).")
    g.add_argument("--augmentations_per_slice", type=int, default=0, help="Extra augmented copies per slice and epoch.")
    g.add_argument("--cache_in_fp16", action="store_true", help="Store cached slices in float16 to save RAM.")
    g.add_argument("--batch_size", type=int, default=32)
    g.add_argument("--num_workers", type=int, default=4)

    g = ap.add_argument_group("model")
    g.add_argument("--dino_name", default=d.dino_model_name, help="Hugging Face ID of the DINOv3 backbone.")
    g.add_argument("--n_decoder_layers", type=int, default=d.n_decoder_layers)
    g.add_argument("--decoder_nhead", type=int, default=d.decoder_nhead)
    g.add_argument("--decoder_mlp_ratio", type=float, default=d.decoder_mlp_ratio)
    g.add_argument("--dropout_bottleneck", type=float, default=d.dropout_bottleneck)
    g.add_argument("--hard_mining_k_percent", type=float, default=d.hard_mining_k_percent)
    g.add_argument("--hard_mining_shrink", type=float, default=d.hard_mining_shrink)
    g.add_argument("--token_smooth_kernel", type=int, default=d.token_smooth_kernel, help="Inference-time token-grid smoothing (stored in the checkpoint).")
    g.add_argument("--image_size", type=int, default=224, help="Encoder input size.")

    g = ap.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=120)
    g.add_argument("--lr", type=float, default=4.24e-4)
    g.add_argument("--weight_decay", type=float, default=1e-4)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--device", default="cuda")

    g = ap.add_argument_group("output")
    g.add_argument("--output_dir", default="runs/panda", help="Checkpoint, split and log directory.")
    g.add_argument("--wandb_project", default=None, help="Also log scalars to Weights & Biases (optional).")
    g.add_argument("--wandb_run_name", default=None)
    return ap.parse_args()


def run_epoch(model, preproc, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, hard_fracs = [], []
    for x in loader:
        x = x.to(device, non_blocking=True).float()
        with torch.set_grad_enabled(training):
            out = model(preproc(x))
            loss, hard_frac = model.training_loss(out["anomaly_tokens"])
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        losses.append(float(loss.item()))
        hard_fracs.append(float(hard_frac.item()))
    return float(np.mean(losses)), float(np.mean(hard_fracs))


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    files = list_nifti_files(args.data_dir)
    synth = list_nifti_files(args.synthetic_dir) if args.synthetic_dir else None
    print(f"[data] {len(files)} healthy volumes" + (f", {len(synth)} synthetic images" if synth else ""))

    train_files, val_files = split_train_val(
        files,
        train_frac=args.train_frac,
        seed=args.seed,
        subject_regex=args.subject_regex or None,
        train_subset_frac=args.train_subset_frac,
        synthetic_files=synth,
    )
    with open(out_dir / "split.json", "w") as f:
        json.dump({"train": train_files, "val": val_files}, f, indent=2)

    train_loader, val_loader = make_loaders(
        train_files,
        val_files,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augmentations_per_slice=args.augmentations_per_slice,
        cache_in_fp16=args.cache_in_fp16,
    )

    cfg = PandaConfig(
        dino_model_name=args.dino_name,
        n_decoder_layers=args.n_decoder_layers,
        decoder_nhead=args.decoder_nhead,
        decoder_mlp_ratio=args.decoder_mlp_ratio,
        dropout_bottleneck=args.dropout_bottleneck,
        hard_mining_k_percent=args.hard_mining_k_percent,
        hard_mining_shrink=args.hard_mining_shrink,
        token_smooth_kernel=args.token_smooth_kernel,
    )
    model = PandaModel(cfg).to(device)
    pcfg = DinoPreprocessConfig(image_size=args.image_size)
    preproc = DinoTorchPreprocessor.from_processor(model.processor, pcfg).to(device)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_train = sum(p.numel() for p in model.trainable_parameters())
    print(f"[model] {cfg.dino_model_name} | groups={model.layer_groups()} | trainable params={n_train:,}")

    wb = None
    if args.wandb_project:
        import wandb

        wb = wandb.init(project=args.wandb_project, name=args.wandb_run_name, config={**vars(args), **asdict(cfg)})

    log_path = out_dir / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "train_hard_frac", "val_hard_frac", "seconds"])

    best_val = float("inf")
    for epoch in range(args.epochs):
        t0 = time.time()
        tr_loss, tr_hard = run_epoch(model, preproc, train_loader, device, optimizer)
        va_loss, va_hard = run_epoch(model, preproc, val_loader, device)
        dt = time.time() - t0

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, tr_loss, va_loss, tr_hard, va_hard, round(dt, 1)])
        if wb is not None:
            wb.log({"epoch": epoch, "train/loss": tr_loss, "val/loss": va_loss,
                    "train/hard_token_frac": tr_hard, "val/hard_token_frac": va_hard})

        msg = f"epoch {epoch + 1:3d}/{args.epochs}  train={tr_loss:.6f}  val={va_loss:.6f}  ({dt:.0f}s)"
        if va_loss < best_val:
            best_val = va_loss
            save_checkpoint(str(out_dir / "best.pt"), model, pcfg,
                            best_val=best_val, epoch=epoch, train_args=vars(args))
            msg += "  -> best.pt"
        print(msg, flush=True)

    print(f"[done] best val loss {best_val:.6f}; checkpoint: {out_dir / 'best.pt'}")
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
