"""
src/restoration/losses.py
==========================
Loss functions for image restoration training.

Includes:
- PixelLoss (L1 / Charbonnier)
- PerceptualLoss  (VGG-16 feature-space loss)
- SSIMLoss        (differentiable SSIM)
- CombinedLoss    (weighted sum)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


# ─────────────────────────────────────────────────────────────────────────────
# Pixel loss
# ─────────────────────────────────────────────────────────────────────────────

class CharbonnierLoss(nn.Module):
    """
    Charbonnier loss  ℒ = √(||x||² + ε²).
    Smoother than L1 near zero; less outlier-sensitive than L2.
    """

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps ** 2))


# ─────────────────────────────────────────────────────────────────────────────
# SSIM loss
# ─────────────────────────────────────────────────────────────────────────────

def _gaussian_kernel(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    k = torch.outer(g, g)
    return k / k.sum()


class SSIMLoss(nn.Module):
    """
    Differentiable SSIM loss.  ℒ = 1 − SSIM(pred, target).
    """

    def __init__(self, window_size: int = 11, sigma: float = 1.5, C1: float = 0.01 ** 2, C2: float = 0.03 ** 2) -> None:
        super().__init__()
        self.window_size = window_size
        self.C1 = C1
        self.C2 = C2
        kernel = _gaussian_kernel(window_size, sigma)
        # Shape: (1, 1, window_size, window_size) – reused for any #channels
        self.register_buffer("kernel", kernel.unsqueeze(0).unsqueeze(0))

    def _ssim(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        C = x.shape[1]
        k = self.kernel.expand(C, 1, -1, -1)  # type: ignore[attr-defined]
        pad = self.window_size // 2

        mu_x = F.conv2d(x, k, padding=pad, groups=C)
        mu_y = F.conv2d(y, k, padding=pad, groups=C)
        mu_x2 = mu_x ** 2
        mu_y2 = mu_y ** 2
        mu_xy = mu_x * mu_y

        sigma_x2 = F.conv2d(x * x, k, padding=pad, groups=C) - mu_x2
        sigma_y2 = F.conv2d(y * y, k, padding=pad, groups=C) - mu_y2
        sigma_xy = F.conv2d(x * y, k, padding=pad, groups=C) - mu_xy

        num = (2 * mu_xy + self.C1) * (2 * sigma_xy + self.C2)
        den = (mu_x2 + mu_y2 + self.C1) * (sigma_x2 + sigma_y2 + self.C2)
        return (num / den).mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - self._ssim(pred, target)


# ─────────────────────────────────────────────────────────────────────────────
# Perceptual loss (VGG-16 feature matching)
# ─────────────────────────────────────────────────────────────────────────────

class PerceptualLoss(nn.Module):
    """
    Feature-matching loss using intermediate VGG-16 activations.
    Grayscale inputs are repeated to 3 channels internally.
    """

    LAYER_MAP = {
        "relu1_2": 4,
        "relu2_2": 9,
        "relu3_3": 16,
        "relu4_3": 23,
    }

    def __init__(
        self,
        layers: List[str] | None = None,
        weights: List[float] | None = None,
    ) -> None:
        super().__init__()
        layers = layers or ["relu2_2", "relu3_3"]
        self.layer_indices = [self.LAYER_MAP[l] for l in layers]
        self.weights = weights or [1.0] * len(layers)

        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.DEFAULT)
        features = list(vgg.features.children())
        self.slices: nn.ModuleList = nn.ModuleList()
        prev = 0
        for idx in self.layer_indices:
            self.slices.append(nn.Sequential(*features[prev : idx + 1]))
            prev = idx + 1
        for p in self.parameters():
            p.requires_grad = False

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std  # type: ignore[attr-defined]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = self._preprocess(pred)
        target = self._preprocess(target)
        loss = torch.tensor(0.0, device=pred.device)
        x, y = pred, target
        for i, (sl, w) in enumerate(zip(self.slices, self.weights)):
            x = sl(x)
            y = sl(y)
            loss = loss + w * F.l1_loss(x, y.detach())
        return loss


# ─────────────────────────────────────────────────────────────────────────────
# Combined loss
# ─────────────────────────────────────────────────────────────────────────────

class RestorationLoss(nn.Module):
    """
    Weighted combination: λ_pixel · L_pixel + λ_perc · L_perc + λ_ssim · L_ssim
    """

    def __init__(
        self,
        pixel_weight: float = 1.0,
        perceptual_weight: float = 0.1,
        ssim_weight: float = 0.5,
        use_perceptual: bool = True,
    ) -> None:
        super().__init__()
        self.pixel_w = pixel_weight
        self.perc_w = perceptual_weight
        self.ssim_w = ssim_weight

        self.pixel_loss = CharbonnierLoss()
        self.ssim_loss = SSIMLoss()
        self.perc_loss = PerceptualLoss() if use_perceptual else None

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        losses: Dict[str, torch.Tensor] = {}

        losses["pixel"] = self.pixel_w * self.pixel_loss(pred, target)
        losses["ssim"]  = self.ssim_w  * self.ssim_loss(pred, target)

        if self.perc_loss is not None:
            losses["perceptual"] = self.perc_w * self.perc_loss(pred, target)

        losses["total"] = sum(losses.values())  # type: ignore[arg-type]
        return losses
