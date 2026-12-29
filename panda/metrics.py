"""Pixel- and frame-level evaluation metrics."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if np.asarray(y_true).sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def best_dice_threshold(scores: np.ndarray, gt: np.ndarray, n_thresh: int = 400) -> Tuple[float, float]:
    """Threshold (from ``n_thresh`` evenly spaced values in [min, max]) maximising Dice of ``scores >= t``.

    Returns ``(best_dice, best_threshold)``. Uses the ground truth, i.e. an
    upper bound (oracle) operating point.
    """
    scores = np.asarray(scores).ravel()
    gt = np.asarray(gt).ravel().astype(np.uint8)
    eps = 1e-8
    smin, smax = float(scores.min()), float(scores.max())
    if smax <= smin:
        pred = (scores > smin).astype(np.uint8)
        inter = int((pred & gt).sum())
        return float((2.0 * inter) / (float(pred.sum() + gt.sum()) + eps)), smin
    gt_sum = int(gt.sum())
    best_d, best_t = -1.0, smin
    for t in np.linspace(smin, smax, n_thresh):
        pred = (scores >= t).astype(np.uint8)
        inter = int((pred & gt).sum())
        d = (2.0 * inter) / (float(int(pred.sum()) + gt_sum) + eps)
        if d > best_d:
            best_d, best_t = float(d), float(t)
    return best_d, best_t


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(
        np.asarray(y_true).astype(np.uint8).ravel(), np.asarray(y_pred).astype(np.uint8).ravel(), labels=[0, 1]
    ).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    eps = 1e-12
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    spec = tn / (tn + fp + eps)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / max(1, tp + tn + fp + fn),
        "precision": prec,
        "sensitivity": rec,
        "specificity": spec,
        "f1": (2.0 * prec * rec) / (prec + rec + eps),
        "balanced_accuracy": 0.5 * (rec + spec),
    }
