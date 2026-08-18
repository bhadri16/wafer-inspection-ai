"""
src/utils/metrics.py
====================
Image quality and matching accuracy metrics.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ─────────────────────────────────────────────────────────────────────────────
# Image quality metrics (restoration)
# ─────────────────────────────────────────────────────────────────────────────

def compute_psnr(pred: np.ndarray, gt: np.ndarray, data_range: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio (higher is better)."""
    return float(peak_signal_noise_ratio(gt, pred, data_range=data_range))


def compute_ssim(pred: np.ndarray, gt: np.ndarray, data_range: float = 1.0) -> float:
    """Structural Similarity Index (higher is better, max=1)."""
    return float(
        structural_similarity(gt, pred, data_range=data_range, channel_axis=None)
    )


def compute_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(pred.astype(np.float32) - gt.astype(np.float32))))


def batch_restoration_metrics(
    preds: torch.Tensor, gts: torch.Tensor
) -> Dict[str, float]:
    """
    Compute PSNR, SSIM, MAE for a batch of (N, C, H, W) tensors in [0, 1].

    Returns averaged metrics over the batch.
    """
    psnr_vals, ssim_vals, mae_vals = [], [], []
    for pred, gt in zip(preds, gts):
        p = pred.squeeze().cpu().numpy().clip(0, 1)
        g = gt.squeeze().cpu().numpy().clip(0, 1)
        psnr_vals.append(compute_psnr(p, g))
        ssim_vals.append(compute_ssim(p, g))
        mae_vals.append(compute_mae(p, g))
    return {
        "psnr": float(np.mean(psnr_vals)),
        "ssim": float(np.mean(ssim_vals)),
        "mae":  float(np.mean(mae_vals)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Matching metrics
# ─────────────────────────────────────────────────────────────────────────────

def localization_error(pred_xy: np.ndarray, gt_xy: np.ndarray) -> float:
    """Euclidean distance between predicted and ground-truth (cx, cy)."""
    return float(np.linalg.norm(pred_xy - gt_xy))


def success_rate(
    errors: Sequence[float], threshold: float = 2.0
) -> float:
    """Fraction of samples with error ≤ threshold pixels."""
    return float(np.mean(np.array(errors) <= threshold))


def mean_localization_error(errors: Sequence[float]) -> float:
    return float(np.mean(errors))


def batch_matching_metrics(
    pred_xys: np.ndarray,   # shape (N, 2)
    gt_xys: np.ndarray,     # shape (N, 2)
    threshold: float = 2.0,
) -> Dict[str, float]:
    errors = [localization_error(p, g) for p, g in zip(pred_xys, gt_xys)]
    return {
        "mean_error": mean_localization_error(errors),
        "median_error": float(np.median(errors)),
        "max_error": float(np.max(errors)),
        "success_rate": success_rate(errors, threshold),
        "success_rate_1px": success_rate(errors, 1.0),
    }
