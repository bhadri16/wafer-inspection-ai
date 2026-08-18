"""
src/utils/visualise.py
=======================
Visualisation utilities for training diagnostics and result presentation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch


def save_restoration_grid(
    lr_imgs: torch.Tensor,     # (N, 1, H, W)
    pred_imgs: torch.Tensor,   # (N, 1, H', W')
    hr_imgs: torch.Tensor,     # (N, 1, H', W')
    out_path: str | Path,
    n_show: int = 4,
    epoch: int = 0,
) -> None:
    """Save a side-by-side comparison grid: LR | Pred | HR."""
    n = min(n_show, lr_imgs.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(10, 3 * n))
    if n == 1:
        axes = axes[None, :]

    titles = ["LR Input", "SwinIR Output", "Ground Truth HR"]
    tensors = [lr_imgs, pred_imgs, hr_imgs]

    for row in range(n):
        for col, (title, t) in enumerate(zip(titles, tensors)):
            img = t[row].squeeze().cpu().numpy().clip(0, 1)
            axes[row, col].imshow(img, cmap="gray", vmin=0, vmax=1)
            if row == 0:
                axes[row, col].set_title(title, fontsize=10)
            axes[row, col].axis("off")

    plt.suptitle(f"Restoration Results – Epoch {epoch}", fontsize=12)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    metrics_history: Dict[str, List[float]],
    out_path: str | Path,
    title: str = "Training Metrics",
) -> None:
    """Plot loss and metric curves over epochs."""
    fig, axes = plt.subplots(1, len(metrics_history), figsize=(5 * len(metrics_history), 4))
    if len(metrics_history) == 1:
        axes = [axes]

    for ax, (name, values) in zip(axes, metrics_history.items()):
        ax.plot(values, linewidth=2)
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_match_result(
    template: np.ndarray,    # (H_t, W_t) float [0,1]
    search: np.ndarray,      # (H_s, W_s) float [0,1]
    corr_map: np.ndarray,    # (H_map, W_map)
    pred_xy: Tuple[float, float],
    gt_xy: Optional[Tuple[float, float]] = None,
    uncertainty_std: float = 0.0,
    mc_positions: Optional[List[Tuple[float, float]]] = None,
    out_path: Optional[str | Path] = None,
    title: str = "Match Result",
) -> plt.Figure:
    """
    Rich visualisation of a single matching result.
    Shows template, annotated search image, correlation heat-map, and
    optional MC-Dropout position scatter.
    """
    n_cols = 4 if mc_positions else 3
    fig = plt.figure(figsize=(5 * n_cols, 5))
    gs = gridspec.GridSpec(1, n_cols, figure=fig)

    # Template
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(template, cmap="gray", vmin=0, vmax=1)
    ax0.set_title("Template (1×)")
    ax0.axis("off")

    # Search with prediction
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(search, cmap="gray", vmin=0, vmax=1)
    ax1.plot(*pred_xy, "r+", markersize=16, markeredgewidth=2.5, label="Predicted")
    if gt_xy:
        ax1.plot(*gt_xy, "g*", markersize=12, label="Ground Truth")
        err = np.linalg.norm(np.array(pred_xy) - np.array(gt_xy))
        ax1.set_title(f"Search (10×)\nError = {err:.2f}px  σ={uncertainty_std:.2f}px")
    else:
        ax1.set_title("Search (10×)")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.axis("off")

    # Correlation map
    ax2 = fig.add_subplot(gs[0, 2])
    im = ax2.imshow(corr_map, cmap="hot", aspect="auto")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    ax2.set_title("Feature NCC Map")
    ax2.axis("off")

    # MC-Dropout scatter
    if mc_positions:
        ax3 = fig.add_subplot(gs[0, 3])
        xs = [p[0] for p in mc_positions]
        ys = [p[1] for p in mc_positions]
        ax3.scatter(xs, ys, alpha=0.5, s=20, label="MC samples")
        ax3.plot(*pred_xy, "r+", markersize=14, markeredgewidth=2)
        if gt_xy:
            ax3.plot(*gt_xy, "g*", markersize=10)
        ax3.set_aspect("equal")
        ax3.set_title(f"Uncertainty (σ={uncertainty_std:.2f}px)")
        ax3.legend(fontsize=8)
        ax3.grid(alpha=0.3)

    plt.suptitle(title, fontsize=12)
    plt.tight_layout()

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(out_path), dpi=120, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_frequency_response(
    clean_img: np.ndarray,       # (H, W) float [0,1]
    restored_img: np.ndarray,    # (H, W) float [0,1]
    out_path: Optional[str | Path] = None,
) -> None:
    """
    Compare 2-D FFT magnitude spectra of clean vs restored images.
    Useful for verifying that the restoration model recovers high-frequency detail.
    """
    def fft_spectrum(img: np.ndarray) -> np.ndarray:
        f = np.fft.fftshift(np.fft.fft2(img))
        mag = np.log1p(np.abs(f))
        return (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(fft_spectrum(clean_img), cmap="viridis")
    axes[0].set_title("Clean – FFT Magnitude")
    axes[0].axis("off")
    axes[1].imshow(fft_spectrum(restored_img), cmap="viridis")
    axes[1].set_title("Restored – FFT Magnitude")
    axes[1].axis("off")
    plt.suptitle("Frequency Domain Comparison")
    plt.tight_layout()

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(out_path), dpi=120, bbox_inches="tight")
        plt.close(fig)
