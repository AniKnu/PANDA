# Panda: Unsupervised Pelvic Anomaly Detection for Real-Time MR Imaging

[![Paper](https://img.shields.io/badge/Paper-DOI%20to%20follow-lightgrey)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2607.24703-b31b1b)](https://arxiv.org/abs/2607.24703)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Paper:** *Panda: Unsupervised Pelvic Anomaly Detection for Real-Time MR Imaging.* MICCAI 2026 Satellite Events, Women's Health (Breast and Pelvic Image Analysis). DOI: *to be added once the proceedings are published.*
**Preprint:** [arXiv:2607.24703](https://arxiv.org/abs/2607.24703)

This repository is the official implementation of Panda. It covers data preparation, training, healthy-data calibration, evaluation and prediction.

---

## What it does

Panda is an **unsupervised anomaly detection** framework for 2D sagittal T2-weighted pelvic MRI slices. It is trained **only on healthy data** and needs no anomaly labels. At inference it returns:

* a **pixel-level anomaly map** that shows *where* a slice deviates from normal anatomy, and
* a **frame-level flag** that says *whether* a slice should be looked at. The flag is calibrated on healthy data only.

The method is fast enough for **real time** (about 40 slices/s with a ViT-L/16 encoder). It is meant as decision support at the scanner, for example during MR-guided pelvic procedures, where anomalies are rare, varied and hard to annotate.

### Method

Panda adapts [Dinomaly](https://github.com/guojiajeremy/Dinomaly) (Guo et al., CVPR 2025) to pelvic MRI:

1. **Frozen foundation encoder.** A DINOv3 ViT-L/16 pretrained on LVD-1689M is never fine-tuned. Patch features from its 8 middle blocks are summed into two groups: lower blocks (texture) and upper blocks (semantics).
2. **Noisy bottleneck.** An MLP with dropout corrupts the encoder features, so the decoder cannot simply copy its input.
3. **Transformer decoder.** A lightweight decoder, shared between the two groups, reconstructs each feature group.
4. **Loss.** Per-token cosine distance between decoder output and encoder features, with hard-token mining. The best-reconstructed tokens are down-weighted, so training concentrates on hard tokens.
5. **Anomaly map.** The mean cosine distance of the two groups, computed on the 14×14 patch grid, smoothed with a 3×3 mean filter and bilinearly upsampled to the input resolution.
6. **Frame score.** `s(x) = fraction of pixels with A(x) > τ_ref`. A frame is flagged if `s(x) ≥ τ_slice`. Both thresholds are percentiles computed on healthy training slices, so no test labels are used.

---

## Main results (from the paper)

Training used 207 healthy sagittal T2w volumes from a clinical and a low-field (0.55 T) research dataset, plus 800 publicly available synthetic uterus images. Testing used the public Uterine Myoma Dataset (UMD; different site and vendor, i.e. out-of-distribution) and held-out healthy low-field slices.

| Method | Level | AUROC | Accuracy | Precision | Sensitivity | Specificity | F1 |
|---|---|---|---|---|---|---|---|
| **Panda (ours)** | Frame | 68.41 | 53.53 | 71.88 | 11.61 | **95.45** | – |
| **Panda (ours)** | Pixel | **88.06** | **93.62** | **17.31** | 38.49 | **95.10** | **23.87** |
| ResVAE baseline | Pixel | 69.65 | 64.63 | 6.95 | **79.91** | 64.43 | 11.21 |

Binary pixel metrics use the Dice-optimal threshold on the test set (an upper bound). The frame-level flag uses only the healthy-calibrated threshold.

Key points:

* **Strong localisation.** Pixel-level AUROC is 88.06% with 95.10% specificity, and the anomaly maps line up with expert annotations of the dominant lesions.
* **Conservative frame flagging.** The healthy-calibrated threshold gives 95.45% specificity and 71.88% precision. Sensitivity (11.61%) is traded for few false alarms on purpose.
* **Real time.** Per-slice latency is 0.0247 s, i.e. 40.5 slices/s.
* **Complementary to reconstruction VAEs.** ResVAE is more sensitive to subtle low-contrast lesions. Panda localises dominant anomalous structures much more precisely.
* **Robust in a low-data setting.** Ablations show small differences between architectural choices. ViT-S/16 instead of ViT-L/16 costs about 4.3 AUROC points but runs at 76.8 slices/s. Halving the training data clearly hurts (83.76 AUROC).
* **Main limitation.** The coarse patch grid limits sensitivity to small lesions.

Pixel-level ablations (from the paper):

| Configuration | AUROC | Accuracy | Precision | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Full model | 88.06 | 93.62 | 17.31 | 38.49 | 95.10 |
| ViT-S/16 backbone | 83.77 | 90.67 | 16.63 | 42.70 | 92.38 |
| 12 decoder layers | 87.75 | 93.00 | 16.34 | 41.17 | 94.38 |
| Different number of attention heads | 87.02 | 92.27 | 19.72 | 40.58 | 94.11 |
| Decoder MLP ratio 0 | 88.04 | 93.88 | 17.60 | 36.86 | 95.40 |
| 2 augmentations / slice | 87.23 | 92.97 | 15.98 | 40.04 | 94.11 |
| No synthetic data | 87.81 | 93.36 | 16.77 | 39.27 | 94.80 |
| No bottleneck dropout | 88.12 | 93.70 | 17.47 | 38.27 | 95.18 |
| 50% of training data | 83.76 | 92.01 | 13.16 | 37.08 | 93.47 |

---

## Installation

Python ≥ 3.9 and a CUDA GPU are recommended. CPU and Apple MPS also work, but more slowly.

```bash
git clone https://github.com/AniKnu/PANDA.git
cd PANDA
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch                  # pick the build for your CUDA version from pytorch.org
pip install -r requirements.txt
```

**DINOv3 weights.** The DINOv3 checkpoints on the Hugging Face Hub are gated:

1. Open [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) and accept the licence.
2. Log in once: `hf auth login` (or `huggingface-cli login`), or export a token with `export HF_TOKEN=<your token>`.

The encoder is downloaded on first use and cached. Checkpoints written by this code contain only the trained bottleneck and decoder, not the encoder.

All commands below are run from the repository root.

---

## Data

### File format

* **NIfTI** (`.nii.gz` or `.nii`), single-channel **sagittal T2-weighted** MRI.
* **Volumes** are `H × W × n` arrays with the **slices along the last (third) array axis**. A 2D `H × W` image is treated as a single slice.
* **Intensities** are normalised to [0, 1] per volume (`prepare_data.py` does this). The model also rescales every slice to its 1st–99th percentile internally.
* **Field of view:** the paper uses **96 × 96 crops around the uterus** (in-plane resolution about 0.5 mm). Square inputs are recommended; non-square slices are zero-padded to a square.
* **Masks** are binary NIfTI files (`> 0` = anomalous) with exactly the same shape as their image. Healthy test slices need an all-zero mask, or use `--missing_mask_is_healthy`.

### Folder layout

```
data/
├── raw/                          # optional: input for prepare_data.py
│   ├── images/   sub-001_ses-01_T2w.nii.gz, case_001.nii.gz, ...
│   ├── roi/      same file names: organ / uterus segmentation (ROI for cropping)
│   └── lesions/  same file names: anomaly annotations (test data only)
├── train/                        # healthy training volumes (96 × 96 × n)
│   ├── sub-001_ses-01_T2w.nii.gz
│   ├── sub-001_ses-02_T2w.nii.gz
│   ├── sub-002_ses-01_T2w.nii.gz
│   └── ...
├── synthetic/                    # optional: extra healthy images, training split only
│   ├── synth_0001.nii.gz
│   └── ...
└── test/
    ├── images/                   # anomalous and healthy test slices (2D) or volumes (3D)
    │   ├── case_001_slice12.nii.gz
    │   └── ...
    └── masks/                    # binary anomaly masks, same file names (all-zero = healthy)
        ├── case_001_slice12.nii.gz
        └── ...
```

### Naming

* **Training data are split into train and validation by subject.** The subject ID is read from the file name with `--subject_regex`. The default `^(sub-[A-Za-z0-9]+)` matches BIDS-style names such as `sub-001_ses-01_T2w.nii.gz`. All files of one subject go to the same split. Files without a match (e.g. `case_001.nii.gz`) count as separate subjects. Change the regex to your own scheme, e.g. `--subject_regex '^(patient[0-9]+)_'`.
* **Test images and masks are matched by file name.** The mask name is the image name plus an optional `--mask_suffix`, e.g. `case_001.nii.gz` ↔ `case_001_seg.nii.gz` with `--mask_suffix _seg`.
* Folders are searched recursively. Hidden files (`.*`) are ignored.

---

## Workflow

### 1. Prepare the training data

This resamples to 0.5 × 0.5 × 1 mm, resizes to 256 × 256 × 30, normalises to [0, 1], keeps the slices containing the ROI (e.g. the uterus) and crops 96 × 96 around it:

```bash
python prepare_data.py \
  --images_dir data/raw/images \
  --roi_masks_dir data/raw/roi \
  --output_dir data/train
```

Use `--slice_axis` if your sagittal slices are not along the third array axis. Use `--spacing none` / `--size none` to skip resampling or resizing, and `--crop 0` to keep the full field of view. Synthetic 2D images that are already cropped need no preparation.

### 2. Prepare the test data

The same transform is applied to the lesion masks, and every slice is written as its own 2D file:

```bash
python prepare_data.py \
  --images_dir data/raw/test_images \
  --roi_masks_dir data/raw/test_roi \
  --label_masks_dir data/raw/lesions \
  --output_dir data/test/images \
  --label_output_dir data/test/masks \
  --save_2d_slices
```

Then keep the test slices you want to evaluate, with matching masks. In the paper, one slice per anomalous examination was used (showing both lesion and uterus), plus healthy slices at least 2 slices away from any lesion.

### 3. Train

```bash
python train.py \
  --data_dir data/train \
  --synthetic_dir data/synthetic \
  --output_dir runs/panda
```

This writes `runs/panda/best.pt` (lowest validation loss), `split.json` (train/validation files) and `train_log.csv`. Add `--wandb_project <name>` to also log to Weights & Biases (`pip install wandb`).

### 4. Calibrate the thresholds on healthy data

```bash
python calibrate.py \
  --ckpt runs/panda/best.pt \
  --healthy_dir data/train
```

This writes `runs/panda/calibration.json` with `τ_ref` (90th percentile of healthy pixel scores) and `τ_slice` (90th percentile of healthy frame scores). No anomalous data are used.

### 5. Evaluate on a labelled test set

```bash
python evaluate.py \
  --ckpt runs/panda/best.pt \
  --calibration runs/panda/calibration.json \
  --images_dir data/test/images \
  --masks_dir data/test/masks \
  --output_dir results/eval \
  --save_visuals 20
```

Pixel- and frame-level metrics are printed and saved to `results/eval/metrics.json`. Per-slice scores go to `per_case.csv`, and PNG panels (input | GT | map | overlay | thresholded prediction) to `visuals/`.

### 6. Predict on new images

```bash
python predict.py \
  --ckpt runs/panda/best.pt \
  --calibration runs/panda/calibration.json \
  --input data/new_images \
  --output_dir results/predict \
  --save_png
```

For each input this writes `<name>_anomaly.nii.gz` (anomaly map, same shape and affine as the input). `scores.csv` gets one row per slice with `score_frac_above` = `s(x)` and `flagged` = `s(x) ≥ τ_slice`.

Every script lists all its options with `--help`.

---

## Configuration overview

### `train.py` (defaults = final model)

| Argument | Default | Meaning |
|---|---|---|
| `--data_dir` | required | Healthy training volumes |
| `--synthetic_dir` | none | Extra healthy images, training split only |
| `--subject_regex` | `^(sub-[A-Za-z0-9]+)` | Subject ID from the file name (subject-level split) |
| `--train_frac` | 0.8 | Fraction of subjects for training (rest = validation) |
| `--train_subset_frac` | none | Use only this fraction of the data (data-scaling experiments) |
| `--augmentations_per_slice` | 0 | Extra augmented copies per slice (flip, affine, gamma, contrast, noise) |
| `--batch_size` | 32 | Batch size (the last incomplete batch is dropped) |
| `--epochs` | 120 | Training epochs |
| `--lr` | 4.24e-4 | AdamW learning rate (constant) |
| `--weight_decay` | 1e-4 | AdamW weight decay |
| `--dino_name` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | Frozen encoder (e.g. `facebook/dinov3-vits16-pretrain-lvd1689m`) |
| `--n_decoder_layers` | 4 | Decoder Transformer layers |
| `--decoder_nhead` | 8 | Decoder attention heads (must divide the encoder width) |
| `--decoder_mlp_ratio` | 2.096974 | Decoder feed-forward expansion |
| `--dropout_bottleneck` | 0.136378 | Bottleneck dropout |
| `--hard_mining_k_percent` | 33.329209 | % of best-reconstructed tokens treated as "easy" |
| `--hard_mining_shrink` | 0.1 | Weight of easy tokens in the loss value |
| `--token_smooth_kernel` | 3 | Mean filter on the token grid at inference (0 = off) |
| `--image_size` | 224 | Encoder input size |
| `--seed` | 42 | Seed (split, initialisation, shuffling) |
| `--num_workers` | 4 | DataLoader workers |
| `--cache_in_fp16` | off | Keep cached slices in float16 (saves RAM) |
| `--device` | cuda | `cuda`, `cpu` or `mps` |

### `calibrate.py`

| Argument | Default | Meaning |
|---|---|---|
| `--pixel_percentile` | 90 | Percentile of healthy pixel scores → `τ_ref` |
| `--slice_percentile` | 90 | Percentile of healthy frame scores → `τ_slice` |
| `--no_body_mask` | off | By default the map is zeroed outside the body before scoring |
| `--body_mask_percentile` | 5 | Intensity percentile separating body from background |

### `evaluate.py` / `predict.py`

| Argument | Default | Meaning |
|---|---|---|
| `--calibration` | none | Enables frame-level flagging (`τ_ref`, `τ_slice`, body-mask settings) |
| `--pixel_threshold` | Dice-optimal | Fixed pixel threshold for binary pixel metrics |
| `--mask_suffix` | "" | Mask name = image name + suffix |
| `--missing_mask_is_healthy` | off | Treat images without a mask as healthy |
| `--save_visuals` / `--save_png` | off | Write PNG panels |

---

## Notes for using Panda on your own data

* **Healthy means healthy.** Training data should contain no pathologies, major artefacts or devices. Anything present during training is learned as "normal".
* **Keep preprocessing identical.** Use the same crop, resolution and normalisation for training, calibration, test and deployment. Panda operates on features, so it tolerates intensity differences between scanners. Geometry (field of view, crop size, slice orientation) matters much more.
* **Calibrate on healthy data from the target setting.** `τ_ref` and `τ_slice` define the operating point. Recalibrate when the scanner, protocol or population changes. A held-out healthy set is the cleanest choice; the paper used the healthy training volumes. Higher percentiles give fewer false alarms and lower sensitivity.
* **The validation loss is not a good model-selection criterion.** In the paper it hardly correlated with detection performance (Spearman ρ = 0.094). If you tune hyperparameters on labelled data, report it.
* **Small lesions.** A ViT/16 encoder at 224 × 224 gives a 14 × 14 token grid. Lesions much smaller than one patch (about 7 × 7 px on a 96 × 96 crop) may be missed. Tighter crops around the organ of interest help.
* **Backbone trade-off.** ViT-S/16 (`--dino_name facebook/dinov3-vits16-pretrain-lvd1689m`) is about twice as fast with somewhat lower AUROC.
* **Small datasets.** Each split needs at least `--batch_size` slices. Lower `--batch_size` for very small datasets.
* **Memory.** All training slices are cached in RAM. Use `--cache_in_fp16` for large datasets.
* **Display orientation.** The PNG panels show the transposed NIfTI array (x along columns). Your viewer may show the slices flipped or rotated.

---

## Repository structure

```
PANDA/
├── prepare_data.py        # resampling, resizing, normalisation, ROI slice selection and cropping
├── train.py               # training (defaults = final model)
├── calibrate.py           # healthy-data calibration of τ_ref and τ_slice
├── evaluate.py            # pixel- and frame-level evaluation on a labelled test set
├── predict.py             # anomaly maps + frame flags for new images
├── panda/
│   ├── model.py           # frozen DINOv3 encoder, noisy bottleneck, decoder, loss, anomaly map
│   ├── preprocessing.py   # slice → DINOv3 input (resize, percentile scaling, ImageNet normalisation)
│   ├── data.py            # NIfTI I/O, subject-level split, slice dataset, augmentation
│   ├── inference.py       # checkpoint I/O, single-slice inference
│   ├── scoring.py         # body mask, frame scores, calibration
│   ├── metrics.py         # AUROC/AUPRC, Dice-optimal threshold, confusion metrics
│   └── visualization.py   # PNG panels
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Training details of the final model

| | |
|---|---|
| Encoder | DINOv3 ViT-L/16 (`facebook/dinov3-vitl16-pretrain-lvd1689m`), frozen, width d = 1024, 24 blocks |
| Feature groups | Sum of patch tokens of blocks 9–12 and of blocks 13–16 (the middle 8 blocks, 1-based) |
| Input | 96 × 96 slice → RGB copy → bilinear resize to 224 × 224 → 1st–99th percentile scaling to [0, 1] → ImageNet mean/std |
| Token grid | 14 × 14 patch tokens (CLS and register tokens removed) |
| Bottleneck | LayerNorm → Linear(1024, 1024) → GELU → Dropout(p = 0.136378) → Linear(1024, 1024), shared by both groups |
| Decoder | 4 pre-norm Transformer layers, 8 heads, FFN width 2147 (MLP ratio 2.096974), GELU, no dropout, shared by both groups |
| Trainable parameters | 36.5 M (bottleneck 2.1 M, decoder 34.4 M) |
| Loss | Mean of the two groups' per-token cosine distances. Per sample, the 33.33% best-reconstructed tokens are "easy": they enter the loss scaled by 0.1 and detached (no gradient). The sum is normalised by the number of hard tokens. Hard mining is active from the first epoch. |
| Optimiser | AdamW, lr 4.24 × 10⁻⁴ (constant), weight decay 10⁻⁴, no gradient clipping |
| Batch size / epochs | 32 / 120 |
| Augmentation | none |
| Data split | 80/20 subject-level split of the real healthy volumes (seed 42). Synthetic images are used in training only. |
| Model selection | Checkpoint with the lowest validation loss |
| Hyperparameter search | Bayesian optimisation over 40 configurations, maximising pixel-level AUROC on the test data (no gradient updates from test data) |
| Anomaly map | Token distances → 3 × 3 mean filter → bilinear upsampling to 224 × 224 → bilinear resizing to the 96 × 96 input |
| Calibration | Body-masked maps of all healthy training slices: `τ_ref` = 90th percentile of pixel values, `τ_slice` = 90th percentile of `s(x)` |
| Pixel threshold (evaluation) | Dice-optimal over 400 evenly spaced thresholds on the test set (upper bound) |
| Reported latency | 0.0247 s per slice (40.5 slices/s), including preprocessing and map upsampling |

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{panda2026,
  title     = {Panda: Unsupervised Pelvic Anomaly Detection for Real-Time MR Imaging},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Satellite Events},
  year      = {2026},
  note      = {Official BibTeX entry will be added once the proceedings are published}
}
```

## Acknowledgements

Panda builds on [Dinomaly](https://github.com/guojiajeremy/Dinomaly) and [DINOv3](https://github.com/facebookresearch/dinov3). DINOv3 weights are loaded through [Hugging Face Transformers](https://github.com/huggingface/transformers) and are subject to their own licence.

## License

The code is released under the [MIT License](LICENSE). The DINOv3 weights are not part of this repository and are covered by Meta's DINOv3 licence.

## Questions

Please [open an issue](https://github.com/AniKnu/PANDA/issues) for questions, bug reports or suggestions.
