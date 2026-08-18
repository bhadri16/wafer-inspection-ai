"""
scripts/infer.py
=================
Single-image inference: given a template and a degraded search image,
output the predicted (cx, cy) location.

Usage
-----
python scripts/infer.py \
    --template   data/matching_pairs/templates/00001_dram_grid.png \
    --search     data/matching_pairs/searches/00001_dram_grid.png  \
    --restoration_ckpt checkpoints/restoration/swinir_best.pt \
    --feature_ckpt     checkpoints/features/vit_best.pt \
    --output     outputs/infer_result.png
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.inference import build_pipeline
from src.utils.config import load_config
from src.utils.visualise import plot_match_result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-image inference")
    p.add_argument("--template",          required=True)
    p.add_argument("--search",            required=True)
    p.add_argument("--config",            default="configs/default.yaml")
    p.add_argument("--restoration_ckpt",  default=None)
    p.add_argument("--feature_ckpt",      default=None)
    p.add_argument("--output",            default="outputs/images/infer_result.png")
    p.add_argument("--gt_x",             type=float, default=None)
    p.add_argument("--gt_y",             type=float, default=None)
    p.add_argument("--device",            default=None)
    p.add_argument("overrides",           nargs="*")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    device = args.device or cfg.pipeline.device

    # Build pipeline
    pipeline = build_pipeline(
        cfg,
        restoration_ckpt=args.restoration_ckpt,
        feature_ckpt=args.feature_ckpt,
    )

    # Load images
    template = Image.open(args.template).convert("L")
    search   = Image.open(args.search).convert("L")

    # Run
    t0 = time.perf_counter()
    result = pipeline.run(template, search, return_restored=True)
    total_ms = (time.perf_counter() - t0) * 1000

    print(f"\n{'='*50}")
    print("  INFERENCE RESULT")
    print(f"{'='*50}")
    print(f"  Predicted location : ({result.cx:.2f}, {result.cy:.2f})")
    print(f"  Match score        : {result.score:.4f}")
    print(f"  Uncertainty sigma  : {result.uncertainty_std:.3f} px")
    print(f"  Restoration time   : {result.timing.get('restore_ms', 0):.1f}ms")
    print(f"  Matching time      : {result.timing.get('match_ms', 0):.1f}ms")
    print(f"  Total time         : {total_ms:.1f}ms")
    if total_ms <= cfg.pipeline.max_inference_ms:
        print(f"  Latency target     : PASS (<= {cfg.pipeline.max_inference_ms}ms)")
    else:
        print(f"  Latency target     : FAIL (> {cfg.pipeline.max_inference_ms}ms)")

    if args.gt_x is not None and args.gt_y is not None:
        import math
        err = math.sqrt((result.cx - args.gt_x) ** 2 + (result.cy - args.gt_y) ** 2)
        print(f"  GT location        : ({args.gt_x:.2f}, {args.gt_y:.2f})")
        print(f"  Localisation error : {err:.3f} px")

    print(f"{'='*50}\n")

    # Save visualisation
    tmpl_np = np.array(template, dtype=np.float32) / 255.0
    srch_np = np.array(search,   dtype=np.float32) / 255.0
    gt_xy = (args.gt_x, args.gt_y) if args.gt_x is not None else None

    plot_match_result(
        template=tmpl_np,
        search=srch_np,
        corr_map=result.score * np.ones((10, 10)),  # placeholder if no map exposed
        pred_xy=(result.cx, result.cy),
        gt_xy=gt_xy,
        uncertainty_std=result.uncertainty_std,
        out_path=args.output,
        title="WaferInspectionAI – Inference Result",
    )
    print(f"[Saved] Visualisation -> {args.output}")


if __name__ == "__main__":
    main()
