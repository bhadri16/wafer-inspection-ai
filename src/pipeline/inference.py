"""
src/pipeline/inference.py
==========================
End-to-end inference pipeline:

    degraded_search_image → (SwinIR restore) → (ViT extract) → (NCC match) → (cx, cy)

Features
--------
- TorchScript export support
- FP16 (half-precision) inference
- Batch processing
- Timing breakdown per stage
- Uncertainty estimation (MC-Dropout)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import cv2

from src.restoration.swinir_model import SwinIR, build_swinir
from src.features.vit_extractor import WaferViTExtractor, build_vit_extractor
from src.matching.matcher import FeatureSpaceMatcher, MatchResult, build_matcher


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    cx: float                        # predicted x-coordinate
    cy: float                        # predicted y-coordinate
    score: float                     # NCC match score
    uncertainty_std: float = 0.0    # Bayesian std (0 if not used)
    timing: Dict[str, float] = field(default_factory=dict)  # ms per stage
    restored_image: Optional[np.ndarray] = None


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class WaferInspectionPipeline(nn.Module):
    """
    Full end-to-end inference pipeline.

    Parameters
    ----------
    restoration_model : Loaded SwinIR (can be None to skip restoration).
    feature_extractor : Loaded WaferViTExtractor.
    matcher           : Loaded FeatureSpaceMatcher.
    half_precision    : Run in FP16.
    device            : Torch device.
    """

    def __init__(
        self,
        restoration_model: Optional[SwinIR],
        feature_extractor: WaferViTExtractor,
        matcher: FeatureSpaceMatcher,
        half_precision: bool = False,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.half = half_precision and (self.device.type == "cuda")

        self.restoration = restoration_model
        self.extractor = feature_extractor
        self.matcher = matcher

        if self.restoration is not None:
            self.restoration = self.restoration.to(self.device)
            if self.half:
                self.restoration = self.restoration.half()
            self.restoration.eval()

        self.extractor = self.extractor.to(self.device)
        if self.half:
            self.extractor = self.extractor.half()
        self.extractor.eval()

    # ------------------------------------------------------------------
    def _to_tensor(self, img: np.ndarray | Image.Image | torch.Tensor) -> torch.Tensor:
        """Normalise various input types to float32 tensor (1, H, W) in [0,1]."""
        if isinstance(img, torch.Tensor):
            t = img.float()
        elif isinstance(img, Image.Image):
            t = torch.from_numpy(np.array(img.convert("L"))).float() / 255.0
        elif isinstance(img, np.ndarray):
            if img.dtype == np.uint8:
                t = torch.from_numpy(img.astype(np.float32)) / 255.0
            else:
                t = torch.from_numpy(img.astype(np.float32))
        else:
            raise TypeError(f"Unsupported image type: {type(img)}")

        if t.dim() == 2:
            t = t.unsqueeze(0)  # H,W → 1,H,W
        return t

    # ------------------------------------------------------------------
    @torch.no_grad()
    def restore(self, lr_img: torch.Tensor) -> torch.Tensor:
        """
        Apply SwinIR restoration.

        lr_img : (1, H, W) float32 ∈ [0,1]
        Returns  (1, H*scale, W*scale)
        """
        if self.restoration is None:
            return lr_img

        x = lr_img.unsqueeze(0).to(self.device)   # (1, 1, H, W)
        if self.half:
            x = x.half()
        out = self.restoration(x)
        out = out.float().clamp(0, 1).squeeze(0)   # (1, H', W')
        return out

    # ------------------------------------------------------------------
    def run(
        self,
        template: "np.ndarray | Image.Image | torch.Tensor",
        degraded_search: "np.ndarray | Image.Image | torch.Tensor",
        crop_size: Optional[int] = None,
        return_restored: bool = False,
    ) -> PipelineResult:
        """
        Full pipeline: template × degraded_search → (cx, cy).

        Parameters
        ----------
        template        : Reference patch (1×).
        degraded_search : Degraded, 10× shrunk navigation image.
        crop_size       : Matcher sliding window size (None = auto).
        return_restored : Whether to include the restored image in the result.

        Returns
        -------
        PipelineResult with coordinates, score, uncertainty, and timing.
        """
        timing: Dict[str, float] = {}

        # ── Preprocessing ─────────────────────────────────────────────
        tmpl_t  = self._to_tensor(template)
        srch_t  = self._to_tensor(degraded_search)

        # ── Stage 1: Restoration ──────────────────────────────────────
        t0 = time.perf_counter()
        restored = self.restore(srch_t)
        timing["restore_ms"] = (time.perf_counter() - t0) * 1000
        restored_np = None
        if return_restored:
            restored_np = (restored.squeeze().cpu().numpy() * 255).astype(np.uint8)

        # ── Stage 2 + 3: Feature extraction + NCC ─────────────────────
        t0 = time.perf_counter()
        match_result: MatchResult = self.matcher.match(tmpl_t, restored, crop_size)
        timing["match_ms"] = (time.perf_counter() - t0) * 1000
        timing["total_ms"] = timing["restore_ms"] + timing["match_ms"]

        return PipelineResult(
            cx=match_result.cx,
            cy=match_result.cy,
            score=match_result.score,
            uncertainty_std=match_result.uncertainty_std,
            timing=timing,
            restored_image=restored_np,
        )

    # ------------------------------------------------------------------
    def run_batch(
        self,
        templates: list,
        searches: list,
    ) -> List[PipelineResult]:
        """Process multiple pairs sequentially (future: parallel)."""
        return [self.run(t, s) for t, s in zip(templates, searches)]

    # ------------------------------------------------------------------
    def export_torchscript(self, out_path: str | Path) -> None:
        """
        Export the restoration model to TorchScript.
        (Feature extractor with custom ops is exported separately via ONNX.)
        """
        if self.restoration is None:
            print("[Pipeline] No restoration model to export.")
            return
        scripted = torch.jit.script(self.restoration)
        torch.jit.save(scripted, str(out_path))
        print(f"[Pipeline] TorchScript saved -> {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_pipeline(
    cfg,
    restoration_ckpt: Optional[str | Path] = None,
    feature_ckpt: Optional[str | Path] = None,
) -> WaferInspectionPipeline:
    """
    Construct the full pipeline from config + optional checkpoint paths.

    Parameters
    ----------
    cfg              : OmegaConf DictConfig (from configs/default.yaml).
    restoration_ckpt : Path to SwinIR checkpoint (.pt).
    feature_ckpt     : Path to ViT extractor checkpoint (.pt).
    """
    device = cfg.pipeline.device

    # ── Restoration model ─────────────────────────────────────────────
    restoration = build_swinir(cfg)
    if restoration_ckpt and Path(restoration_ckpt).exists():
        ckpt = torch.load(str(restoration_ckpt), map_location="cpu")
        state = ckpt.get("model_state", ckpt)
        restoration.load_state_dict(state)
        print(f"[Pipeline] Loaded SwinIR weights from {restoration_ckpt}")
    else:
        print("[Pipeline] WARNING: No SwinIR checkpoint – using random weights.")

    # ── Feature extractor ─────────────────────────────────────────────
    extractor = build_vit_extractor(cfg)
    if feature_ckpt and Path(feature_ckpt).exists():
        extractor.load_state_dict(
            torch.load(str(feature_ckpt), map_location="cpu")
        )
        print(f"[Pipeline] Loaded ViT weights from {feature_ckpt}")
    else:
        print("[Pipeline] WARNING: No ViT checkpoint – using pretrained ImageNet weights.")

    # ── Matcher ───────────────────────────────────────────────────────
    matcher = build_matcher(extractor, cfg)

    return WaferInspectionPipeline(
        restoration_model=restoration,
        feature_extractor=extractor,
        matcher=matcher,
        half_precision=cfg.pipeline.half_precision,
        device=device,
    )
