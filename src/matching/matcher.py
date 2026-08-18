"""
src/matching/matcher.py
========================
Feature-space robust template matcher for semiconductor wafer navigation.

Algorithm
---------
1. Extract ViT features from template patch  →  F_t ∈ ℝ^{D}
2. Extract ViT features from all sliding-window crops of search image  →  F_s ∈ ℝ^{K×D}
3. Compute normalised cross-correlation (NCC) in feature space
4. Find peak location in correlation map
5. Optional sub-pixel refinement via parabolic interpolation
6. Optional Bayesian uncertainty via MC-Dropout

Key innovation: Matching in ViT feature space (with PPA suppression) makes
the correlation map unimodal even on highly periodic DRAM / FinFET layouts,
where pixel-space NCC would produce many false peaks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.features.vit_extractor import WaferViTExtractor


# ─────────────────────────────────────────────────────────────────────────────
# Match result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MatchResult:
    """Structured output from the feature-space matcher."""
    cx: float                          # x-coordinate in search image (pixels)
    cy: float                          # y-coordinate in search image (pixels)
    score: float                       # peak NCC score ∈ [-1, 1]
    corr_map: np.ndarray              # full 2-D correlation map
    uncertainty_std: float = 0.0      # std of MC-Dropout samples (0 if disabled)
    mc_positions: List[Tuple[float, float]] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Sub-pixel peak refinement
# ─────────────────────────────────────────────────────────────────────────────

def _parabolic_subpixel(corr_map: np.ndarray, iy: int, ix: int) -> Tuple[float, float]:
    """
    Parabolic interpolation around the integer peak (iy, ix) for sub-pixel
    localisation.

    Returns
    -------
    (dx, dy) sub-pixel offsets to add to (ix, iy).
    """
    H, W = corr_map.shape
    dx, dy = 0.0, 0.0

    if 0 < ix < W - 1:
        denom_x = 2 * corr_map[iy, ix] - corr_map[iy, ix - 1] - corr_map[iy, ix + 1]
        if abs(denom_x) > 1e-6:
            dx = 0.5 * (corr_map[iy, ix - 1] - corr_map[iy, ix + 1]) / denom_x

    if 0 < iy < H - 1:
        denom_y = 2 * corr_map[iy, ix] - corr_map[iy - 1, ix] - corr_map[iy + 1, ix]
        if abs(denom_y) > 1e-6:
            dy = 0.5 * (corr_map[iy - 1, ix] - corr_map[iy + 1, ix]) / denom_y

    return dx, dy


# ─────────────────────────────────────────────────────────────────────────────
# Feature-space NCC matcher
# ─────────────────────────────────────────────────────────────────────────────

class FeatureSpaceMatcher:
    """
    Matches a template to a search image using ViT features + NCC.

    Parameters
    ----------
    extractor     : Pre-loaded WaferViTExtractor (in eval mode).
    stride        : Sliding-window stride (pixels) for dense feature extraction.
    subpixel      : Use parabolic sub-pixel refinement on the peak.
    mc_dropout    : Enable Bayesian MC-Dropout uncertainty estimation.
    mc_passes     : Number of forward passes for MC-Dropout.
    device        : Torch device string.
    """

    def __init__(
        self,
        extractor: WaferViTExtractor,
        stride: int = 8,
        subpixel: bool = True,
        mc_dropout: bool = False,
        mc_passes: int = 20,
        device: str = "cuda",
    ) -> None:
        self.extractor = extractor
        self.stride = stride
        self.subpixel = subpixel
        self.mc_dropout = mc_dropout
        self.mc_passes = mc_passes
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.extractor = self.extractor.to(self.device)
        self.img_size = extractor.img_size

    # ------------------------------------------------------------------
    def _extract_feature(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """
        Run extractor on a single image tensor and return L2-normalised CLS feat.

        img_tensor : (1, H, W) float32 ∈ [0,1]
        Returns    : (D,)
        """
        x = img_tensor.unsqueeze(0).to(self.device)  # (1, 1, H, W)
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        with torch.no_grad():
            feat = self.extractor(x)  # (1, D)
        return feat.squeeze(0)         # (D,)

    # ------------------------------------------------------------------
    def _dense_features(
        self, search: torch.Tensor, crop_size: int
    ) -> Tuple[torch.Tensor, int, int]:
        """
        Slide a crop_size×crop_size window over the search image and
        extract ViT features at each position.

        Returns
        -------
        dense_feats : (H_map, W_map, D)
        H_map, W_map : dimensions of the correlation map
        """
        _, H, W = search.shape
        positions_y = range(0, H - crop_size + 1, self.stride)
        positions_x = range(0, W - crop_size + 1, self.stride)

        H_map = len(list(positions_y))
        W_map = len(list(positions_x))

        # Build batch of crops
        crops: List[torch.Tensor] = []
        for y in range(0, H - crop_size + 1, self.stride):
            for x in range(0, W - crop_size + 1, self.stride):
                crop = search[:, y : y + crop_size, x : x + crop_size]
                crop_up = F.interpolate(
                    crop.unsqueeze(0),
                    size=(self.img_size, self.img_size),
                    mode="bilinear",
                    align_corners=False,
                )
                crops.append(crop_up)

        if not crops:
            return torch.zeros(1, 1, self.extractor.embed_dim), 1, 1

        batch = torch.cat(crops, dim=0).to(self.device)  # (N_crops, 1, H_vit, W_vit)
        with torch.no_grad():
            feats = self.extractor(batch)                 # (N_crops, D)

        dense = feats.view(H_map, W_map, -1)             # (H_map, W_map, D)
        return dense, H_map, W_map

    # ------------------------------------------------------------------
    def _ncc(
        self, dense: torch.Tensor, template_feat: torch.Tensor
    ) -> np.ndarray:
        """
        Normalised cross-correlation between template feature and dense map.

        dense         : (H_map, W_map, D)
        template_feat : (D,)

        Returns NCC map : (H_map, W_map) ∈ [-1, 1]
        """
        # dense is already L2-normalised per extractor output
        # template_feat is already L2-normalised
        corr = (dense * template_feat.unsqueeze(0).unsqueeze(0)).sum(dim=-1)  # (H_map, W_map)
        return corr.cpu().numpy()

    # ------------------------------------------------------------------
    def _peak_to_coords(
        self,
        corr_map: np.ndarray,
        search: torch.Tensor,
        crop_size: int,
    ) -> Tuple[float, float, float]:
        """
        Convert peak location in corr_map to (cx, cy) in search image pixels.
        Applies optional sub-pixel refinement.
        """
        H_map, W_map = corr_map.shape
        iy, ix = np.unravel_index(np.argmax(corr_map), corr_map.shape)
        score = float(corr_map[iy, ix])

        # Sub-pixel offset
        dx, dy = 0.0, 0.0
        if self.subpixel:
            dx, dy = _parabolic_subpixel(corr_map, int(iy), int(ix))

        # Map back to search image coordinates
        # Each map cell corresponds to `stride` pixels; centre of crop
        cx = (ix + dx) * self.stride + crop_size / 2
        cy = (iy + dy) * self.stride + crop_size / 2
        return cx, cy, score

    # ------------------------------------------------------------------
    def match(
        self,
        template: torch.Tensor,   # (1, H_t, W_t) float32 ∈ [0,1]
        search: torch.Tensor,     # (1, H_s, W_s) float32 ∈ [0,1]
        crop_size: int | None = None,
    ) -> MatchResult:
        """
        Main entry-point: match template to search image.

        Parameters
        ----------
        template  : Tensor (1, H_t, W_t) – reference patch at 1×.
        search    : Tensor (1, H_s, W_s) – degraded search image (10× shrunk).
        crop_size : Sliding-window size in search image pixels.
                    Defaults to min(H_s, W_s) // 3.

        Returns
        -------
        MatchResult with predicted (cx, cy) in search image coordinates.
        """
        _, H_s, W_s = search.shape
        crop_size = crop_size or max(8, min(H_s, W_s) // 3)

        self.extractor.eval()

        # ── Single deterministic pass ─────────────────────────────────
        template_feat = self._extract_feature(template)
        dense, H_map, W_map = self._dense_features(search, crop_size)
        corr = self._ncc(dense, template_feat)
        cx, cy, score = self._peak_to_coords(corr, search, crop_size)

        if not self.mc_dropout:
            return MatchResult(cx=cx, cy=cy, score=score, corr_map=corr)

        # ── MC-Dropout uncertainty ─────────────────────────────────────
        self.extractor.train()  # enable dropout
        mc_cx, mc_cy = [], []
        for _ in range(self.mc_passes):
            t_feat = self._extract_feature(template)
            d, _, _ = self._dense_features(search, crop_size)
            c = self._ncc(d, t_feat)
            x_, y_, _ = self._peak_to_coords(c, search, crop_size)
            mc_cx.append(x_)
            mc_cy.append(y_)
        self.extractor.eval()

        positions = list(zip(mc_cx, mc_cy))
        std_x = float(np.std(mc_cx))
        std_y = float(np.std(mc_cy))
        uncertainty = math.sqrt(std_x ** 2 + std_y ** 2)

        return MatchResult(
            cx=cx,
            cy=cy,
            score=score,
            corr_map=corr,
            uncertainty_std=uncertainty,
            mc_positions=positions,
        )

    # ------------------------------------------------------------------
    def batch_match(
        self,
        templates: List[torch.Tensor],
        searches: List[torch.Tensor],
        crop_sizes: List[int] | None = None,
    ) -> List[MatchResult]:
        """Process a list of template/search pairs."""
        results = []
        for i, (tmpl, srch) in enumerate(zip(templates, searches)):
            cs = crop_sizes[i] if crop_sizes else None
            results.append(self.match(tmpl, srch, cs))
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Pixel-space NCC baseline (for ablation)
# ─────────────────────────────────────────────────────────────────────────────

class PixelSpaceMatcher:
    """
    Classic normalised cross-correlation in pixel space.
    Used as ablation baseline to demonstrate the superiority of feature-space
    matching on periodic patterns.
    """

    def match(
        self,
        template: torch.Tensor,  # (1, H_t, W_t)
        search: torch.Tensor,    # (1, H_s, W_s)
    ) -> MatchResult:
        import cv2

        tmpl_np = template.squeeze().numpy()
        srch_np = search.squeeze().numpy()

        # Resize template to match search dimensions relative to a common scale
        t_h = max(4, srch_np.shape[0] // 4)
        t_w = max(4, srch_np.shape[1] // 4)
        tmpl_rs = cv2.resize(tmpl_np, (t_w, t_h), interpolation=cv2.INTER_AREA)

        result = cv2.matchTemplate(
            srch_np.astype(np.float32),
            tmpl_rs.astype(np.float32),
            cv2.TM_CCOEFF_NORMED,
        )
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        ix, iy = max_loc
        cx = ix + t_w / 2
        cy = iy + t_h / 2

        return MatchResult(
            cx=float(cx),
            cy=float(cy),
            score=float(max_val),
            corr_map=result,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_matcher(extractor: WaferViTExtractor, cfg) -> FeatureSpaceMatcher:
    mcfg = cfg.matching
    ucfg = mcfg.uncertainty
    stride = getattr(mcfg, "stride", 16)
    return FeatureSpaceMatcher(
        extractor=extractor,
        stride=stride,
        subpixel=mcfg.subpixel,
        mc_dropout=ucfg.enabled,
        mc_passes=ucfg.num_passes,
        device=cfg.pipeline.device,
    )
