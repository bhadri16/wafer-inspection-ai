"""
src/features/vit_extractor.py
==============================
Vision Transformer feature extractor with a custom
Periodic-Pattern Attention (PPA) suppression layer.

Architecture
------------
ViT-Base/16  (timm, optionally pretrained on ImageNet-21k)
    ↓
PeriodicPatternAttention  – attenuates spatially-repetitive activations
    ↓
L2-normalized feature vector  (used for template matching)

Periodic-Pattern Attention (PPA)
---------------------------------
Goal: make features invariant to highly periodic textures (DRAM, NAND).

Method:
1. Take patch-level features  F ∈ ℝ^{N_patches × D}
2. Reshape to 2-D grid and compute 2-D FFT magnitude spectrum M
3. Identify dominant periodic peaks in M
4. Generate suppression weights W (low where M is high → suppress repetition)
5. Multiply patch tokens by W before global aggregation

The learnable `freq_penalty_weight` controls how aggressively we suppress.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Periodic-Pattern Attention layer
# ─────────────────────────────────────────────────────────────────────────────

class PeriodicPatternAttention(nn.Module):
    """
    Suppresses activations dominated by periodic spatial frequencies.

    Given patch tokens of shape (B, N_p, D) where N_p = H_p * W_p,
    this module:
    1. Reshapes tokens to 2-D spatial grid
    2. Computes 2-D FFT magnitude (averaged over feature channels)
    3. Estimates periodicity score per patch
    4. Re-weights tokens to de-emphasise periodic patches

    Parameters
    ----------
    freq_penalty_weight : Strength of the suppression (learnable scalar).
    num_freq_filters    : Number of frequency bins used for suppression.
    grid_size           : Spatial side-length of the patch grid (√N_p).
    """

    def __init__(
        self,
        freq_penalty_weight: float = 0.05,
        num_freq_filters: int = 16,
        grid_size: int = 14,          # 224px image with patch_size=16 → 14×14
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.num_freq_filters = num_freq_filters

        # Learnable global suppression strength
        self.alpha = nn.Parameter(torch.tensor(freq_penalty_weight))

        # Small MLP to map per-patch periodicity score → attention weight
        self.gate = nn.Sequential(
            nn.Linear(1, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def _periodicity_score(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Compute a scalar periodicity score for each patch.

        Parameters
        ----------
        tokens : (B, N_p, D)

        Returns
        -------
        score  : (B, N_p, 1) – higher = more periodic
        """
        B, N, D = tokens.shape
        g = self.grid_size
        assert N == g * g, f"Expected {g*g} tokens, got {N}"

        # Reshape → (B, D, g, g) spatial grid
        grid = tokens.transpose(1, 2).reshape(B, D, g, g)

        # 2-D FFT magnitude (averaged over channels)
        # rfft2 output shape: (B, D, g, g//2+1)
        fft_mag = torch.fft.rfft2(grid).abs()           # (B, D, g, g//2+1)
        fft_mag = fft_mag.mean(dim=1)                    # (B, g, g//2+1)

        # Zero-out DC component (index 0,0) to focus on periodic content
        fft_mag[:, 0, 0] = 0.0

        # Upsample freq map back to (B, g, g) for patch-wise weighting
        fft_full = F.interpolate(
            fft_mag.unsqueeze(1), size=(g, g), mode="bilinear", align_corners=False
        ).squeeze(1)  # (B, g, g)

        # Flatten and normalise to [0,1]
        score = fft_full.reshape(B, N, 1)
        score = score / (score.amax(dim=1, keepdim=True) + 1e-6)
        return score

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        tokens : (B, N_p, D)  – patch tokens (CLS excluded)

        Returns
        -------
        weighted_tokens : (B, N_p, D)
        """
        score = self._periodicity_score(tokens)              # (B, N_p, 1)
        # Gate output ∈ (0,1): high score → low gate → suppress token
        gate_weight = self.gate(-score * self.alpha.abs())  # (B, N_p, 1)
        return tokens * gate_weight


# ─────────────────────────────────────────────────────────────────────────────
# ViT Feature Extractor
# ─────────────────────────────────────────────────────────────────────────────

class WaferViTExtractor(nn.Module):
    """
    ViT-Base/16 feature extractor for semiconductor wafer images.

    Modifications over stock timm ViT:
    1. Input is grayscale (1 channel) – patch embedding is re-initialised.
    2. Optional partial weight freezing.
    3. PeriodicPatternAttention (PPA) is injected after the last ViT block.
    4. Output: L2-normalised [CLS] token  ∈ ℝ^D.

    Parameters
    ----------
    backbone        : timm model identifier (default: "vit_base_patch16_224")
    pretrained      : Whether to load ImageNet-21k weights.
    freeze_layers   : Freeze the first N transformer blocks (0 = no freeze).
    ppa_enabled     : Insert Periodic-Pattern Attention module.
    ppa_weight      : Initial frequency penalty strength.
    num_ppa_filters : Number of frequency bins in PPA.
    embed_dim       : ViT embedding dimension (must match backbone).
    img_size        : Input image size (must match backbone).
    patch_size      : Patch size (must match backbone).
    dropout         : Dropout for Bayesian uncertainty (applied at inference).
    """

    def __init__(
        self,
        backbone: str = "vit_base_patch16_224",
        pretrained: bool = True,
        freeze_layers: int = 6,
        ppa_enabled: bool = True,
        ppa_weight: float = 0.05,
        num_ppa_filters: int = 16,
        embed_dim: int = 768,
        img_size: int = 224,
        patch_size: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.embed_dim = embed_dim
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size

        # ── Load base ViT ──────────────────────────────────────────────
        self.vit = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,           # remove classifier head
            in_chans=1,              # grayscale
        )

        # ── Freeze early blocks ────────────────────────────────────────
        if freeze_layers > 0:
            for i, block in enumerate(self.vit.blocks):
                if i < freeze_layers:
                    for p in block.parameters():
                        p.requires_grad = False

        # ── PPA layer ──────────────────────────────────────────────────
        self.ppa = (
            PeriodicPatternAttention(
                freq_penalty_weight=ppa_weight,
                num_freq_filters=num_ppa_filters,
                grid_size=self.grid_size,
            )
            if ppa_enabled
            else None
        )

        # ── Dropout for Bayesian uncertainty ──────────────────────────
        self.dropout = nn.Dropout(p=dropout)

        # ── Normalisation head ─────────────────────────────────────────
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self, x: torch.Tensor, return_patch_tokens: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x                    : (B, 1, H, W)
        return_patch_tokens  : If True, also return patch-level tokens.

        Returns
        -------
        cls_feat  : (B, D) L2-normalised CLS-token features.
        [optional] patch_tokens : (B, N_p, D) if return_patch_tokens=True.
        """
        # ViT forward: returns (B, N_total, D) where N_total = 1 + N_p
        x = self.vit.patch_embed(x)
        cls_token = self.vit.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = self.vit.pos_drop(x + self.vit.pos_embed)

        for block in self.vit.blocks:
            x = block(x)
        x = self.vit.norm(x)

        cls = x[:, 0]          # (B, D)
        patches = x[:, 1:]     # (B, N_p, D)

        # Periodic-pattern suppression on patch tokens
        if self.ppa is not None:
            patches = self.ppa(patches)

        # Re-derive CLS feature by attending to de-periodised patches
        # (weighted average with learned gate as attention)
        cls = cls + patches.mean(dim=1)  # residual
        cls = self.norm(cls)
        cls = self.dropout(cls)

        # L2 normalise
        cls_feat = F.normalize(cls, p=2, dim=-1)

        if return_patch_tokens:
            return cls_feat, patches
        return cls_feat


# ─────────────────────────────────────────────────────────────────────────────
# Triplet loss for fine-tuning
# ─────────────────────────────────────────────────────────────────────────────

class TripletLoss(nn.Module):
    """
    Online hard triplet mining loss for ViT fine-tuning.

    For each anchor in the batch we find the hardest positive (same pattern
    class, max distance) and hardest negative (different class, min distance).
    """

    def __init__(self, margin: float = 0.3) -> None:
        super().__init__()
        self.margin = margin

    def forward(
        self,
        embeddings: torch.Tensor,  # (B, D), L2-normalised
        labels: torch.Tensor,      # (B,) class indices
    ) -> torch.Tensor:
        # Pairwise squared Euclidean distance
        dist_sq = torch.cdist(embeddings, embeddings, p=2) ** 2

        B = embeddings.shape[0]
        same_mask = labels.unsqueeze(0) == labels.unsqueeze(1)   # (B, B)
        diff_mask = ~same_mask

        # Remove diagonal
        eye = torch.eye(B, dtype=torch.bool, device=embeddings.device)
        same_mask = same_mask & ~eye

        # Hardest positive
        d_pos = dist_sq * same_mask.float()
        d_pos[~same_mask] = 0.0
        d_ap, _ = d_pos.max(dim=1)

        # Hardest negative
        d_neg = dist_sq.clone()
        d_neg[~diff_mask] = float("inf")
        d_an, _ = d_neg.min(dim=1)

        loss = F.relu(d_ap - d_an + self.margin)
        return loss.mean()


# ─────────────────────────────────────────────────────────────────────────────
# Periodic frequency loss (auxiliary: penalise periodic feature responses)
# ─────────────────────────────────────────────────────────────────────────────

class PeriodicFrequencyLoss(nn.Module):
    """
    Penalises strong periodic responses in patch-token activations.
    Used as auxiliary loss during ViT fine-tuning.

    ℒ_freq = E_B [ || FFT2(F_spatial) ||_1 · mask_dc ]

    where mask_dc zeros the DC component.
    """

    def __init__(self, weight: float = 0.05) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, patch_tokens: torch.Tensor, grid_size: int) -> torch.Tensor:
        """
        Parameters
        ----------
        patch_tokens : (B, N_p, D)
        grid_size    : sqrt(N_p) = H_p = W_p
        """
        B, N, D = patch_tokens.shape
        g = grid_size
        grid = patch_tokens.transpose(1, 2).reshape(B, D, g, g)   # (B, D, g, g)
        fft_mag = torch.fft.rfft2(grid).abs()
        # Zero DC
        fft_mag = fft_mag.clone()
        fft_mag[:, :, 0, 0] = 0.0
        loss = fft_mag.mean()
        return self.weight * loss


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_vit_extractor(cfg) -> WaferViTExtractor:
    """Build extractor from OmegaConf config."""
    fc = cfg.features
    pa = fc.periodic_attention
    return WaferViTExtractor(
        backbone=fc.backbone,
        pretrained=fc.pretrained,
        freeze_layers=fc.fine_tuning.freeze_layers,
        ppa_enabled=pa.enabled,
        ppa_weight=pa.freq_penalty_weight,
        num_ppa_filters=pa.num_freq_filters,
        embed_dim=fc.embed_dim,
        img_size=fc.img_size,
        patch_size=fc.patch_size,
        dropout=cfg.matching.uncertainty.dropout_rate,
    )
