"""
src/matching/evaluator.py
==========================
Evaluation harness for the robust template matcher.

Runs both the feature-space matcher and the pixel-space baseline,
computes localization error metrics, and produces visualisation figures.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.dataset.dataloader import make_matching_loader
from src.features.vit_extractor import WaferViTExtractor
from src.matching.matcher import (
    FeatureSpaceMatcher,
    PixelSpaceMatcher,
    MatchResult,
    build_matcher,
)
from src.utils.metrics import batch_matching_metrics


class MatchingEvaluator:
    """
    Evaluates the matching pipeline on the generated matching-pair dataset.
    Computes localization error, success rate, and timing.
    Generates visualisation figures.
    """

    def __init__(
        self,
        extractor: WaferViTExtractor,
        cfg,
        output_dir: str | Path = "outputs",
    ) -> None:
        self.extractor = extractor
        self.cfg = cfg
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)

        self.matcher = build_matcher(extractor, cfg)
        self.baseline = PixelSpaceMatcher()
        self.threshold = cfg.matching.eval.max_error_px

    # ------------------------------------------------------------------
    def _load_pair_tensors(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        template = batch["template"].squeeze(0)  # (1, H, W)
        search   = batch["search"].squeeze(0)    # (1, H, W)
        gt_loc   = batch["gt_loc"].squeeze(0).numpy()  # (2,)
        return template, search, gt_loc

    # ------------------------------------------------------------------
    def evaluate(
        self,
        pairs_root: str | Path,
        run_baseline: bool = True,
        save_visuals: int = 16,  # how many sample visualisations to save
    ) -> Dict[str, Dict]:
        loader = make_matching_loader(
            pairs_root=pairs_root,
            batch_size=1,
            img_size=self.extractor.img_size,
        )

        feat_preds, base_preds, gts = [], [], []
        feat_times, base_times = [], []

        print(f"[Eval] Running evaluation on {len(loader)} pairs …")
        for i, batch in enumerate(tqdm(loader, ncols=80)):
            tmpl, srch, gt = self._load_pair_tensors(batch)

            # Feature-space match
            t0 = time.perf_counter()
            res = self.matcher.match(tmpl, srch)
            feat_times.append((time.perf_counter() - t0) * 1000)
            feat_preds.append([res.cx, res.cy])
            gts.append(gt.tolist())

            # Pixel baseline
            if run_baseline:
                t0 = time.perf_counter()
                b_res = self.baseline.match(tmpl, srch)
                base_times.append((time.perf_counter() - t0) * 1000)
                base_preds.append([b_res.cx, b_res.cy])

            # Save sample visualisations
            if i < save_visuals:
                self._save_visual(tmpl, srch, res, gt, i)

        feat_preds_np = np.array(feat_preds)
        gts_np = np.array(gts)

        results: Dict[str, Dict] = {}
        results["feature_space"] = {
            **batch_matching_metrics(feat_preds_np, gts_np, self.threshold),
            "mean_time_ms": float(np.mean(feat_times)),
        }

        if run_baseline:
            base_preds_np = np.array(base_preds)
            results["pixel_baseline"] = {
                **batch_matching_metrics(base_preds_np, gts_np, self.threshold),
                "mean_time_ms": float(np.mean(base_times)),
            }

        # Save metrics JSON
        metrics_path = self.out / "metrics" / "matching_eval.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[Eval] Metrics saved -> {metrics_path}")

        # Print summary
        self._print_summary(results)

        # Generate comparison chart
        self._plot_error_cdf(feat_preds_np, gts_np, base_preds_np if run_baseline else None)

        return results

    # ------------------------------------------------------------------
    def _print_summary(self, results: Dict) -> None:
        print("\n" + "=" * 60)
        print("  MATCHING EVALUATION SUMMARY")
        print("=" * 60)
        for name, m in results.items():
            print(f"\n  [{name}]")
            for k, v in m.items():
                print(f"    {k:25s}: {v:.4f}")
        print("=" * 60)
        # Check success criteria
        fs = results.get("feature_space", {})
        sr = fs.get("success_rate", 0)
        me = fs.get("mean_error", 999)
        target_sr = self.cfg.matching.eval.success_rate_target
        target_me = self.cfg.matching.eval.max_error_px
        status = "✅ PASS" if (sr >= target_sr and me <= target_me) else "❌ FAIL"
        print(f"\n  Criteria: success_rate ≥ {target_sr:.0%}, mean_error ≤ {target_me}px")
        print(f"  Result  : SR={sr:.1%}, ME={me:.3f}px  ->  {status}\n")

    # ------------------------------------------------------------------
    def _save_visual(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
        result: MatchResult,
        gt: np.ndarray,
        idx: int,
    ) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(template.squeeze().numpy(), cmap="gray")
        axes[0].set_title("Template (1×)")
        axes[0].axis("off")

        srch_np = search.squeeze().numpy()
        axes[1].imshow(srch_np, cmap="gray")
        axes[1].plot(result.cx, result.cy, "r+", markersize=14, markeredgewidth=2, label="Predicted")
        axes[1].plot(gt[0], gt[1], "g*", markersize=10, label="GT")
        axes[1].legend(fontsize=8)
        axes[1].set_title(f"Search (10× shrunk)\nError={np.linalg.norm([result.cx - gt[0], result.cy - gt[1]]):.2f}px")
        axes[1].axis("off")

        cmap = axes[2].imshow(result.corr_map, cmap="hot")
        plt.colorbar(cmap, ax=axes[2], fraction=0.046)
        axes[2].set_title(f"Correlation Map\nScore={result.score:.3f}")
        axes[2].axis("off")

        plt.tight_layout()
        fig_path = self.out / "images" / f"match_{idx:04d}.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(fig_path), dpi=100, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    def _plot_error_cdf(
        self,
        feat_preds: np.ndarray,
        gts: np.ndarray,
        base_preds: Optional[np.ndarray] = None,
    ) -> None:
        def errors(preds: np.ndarray) -> np.ndarray:
            return np.linalg.norm(preds - gts, axis=1)

        fig, ax = plt.subplots(figsize=(8, 5))
        feat_err = np.sort(errors(feat_preds))
        cdf = np.arange(1, len(feat_err) + 1) / len(feat_err)
        ax.plot(feat_err, cdf, label="Feature-space (ours)", linewidth=2)

        if base_preds is not None:
            base_err = np.sort(errors(base_preds))
            ax.plot(base_err, cdf, label="Pixel-space (baseline)", linestyle="--")

        ax.axvline(x=2.0, color="red", linestyle=":", label="2px threshold")
        ax.set_xlabel("Localisation Error (pixels)")
        ax.set_ylabel("CDF")
        ax.set_title("Localisation Error CDF – Feature vs Pixel Matching")
        ax.legend()
        ax.grid(alpha=0.3)

        fig_path = self.out / "reports" / "error_cdf.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(fig_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Eval] CDF plot saved -> {fig_path}")
