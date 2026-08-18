"""
scripts/evaluate.py
====================
Evaluate the full pipeline: restoration metrics + matching accuracy.

Usage
-----
python scripts/evaluate.py --config configs/default.yaml
python scripts/evaluate.py \
    --restoration_ckpt checkpoints/restoration/swinir_best.pt \
    --feature_ckpt checkpoints/features/vit_best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset.dataloader import make_restoration_loaders
from src.features.vit_extractor import build_vit_extractor
from src.matching.evaluator import MatchingEvaluator
from src.pipeline.inference import build_pipeline
from src.restoration.swinir_model import build_swinir
from src.utils.config import load_config
from src.utils.metrics import batch_restoration_metrics

import numpy as np
from tqdm import tqdm
from torch.cuda.amp import autocast


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate wafer inspection pipeline")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--restoration_ckpt", type=str, default=None)
    p.add_argument("--feature_ckpt", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("overrides", nargs="*")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Restoration evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def eval_restoration(cfg, ckpt_path: str | None, device: str) -> dict:
    model = build_swinir(cfg).to(device)
    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt.get("model_state", ckpt))
    model.eval()

    loaders = make_restoration_loaders(
        data_root=cfg.dataset.root_dir,
        batch_size=cfg.restoration.training.batch_size,
        hr_size=cfg.dataset.image_size,
    )
    test_loader = loaders["test"]
    all_preds, all_gts = [], []

    dev = torch.device(device)
    for batch in tqdm(test_loader, desc="Restoration eval", ncols=80):
        lr = batch["lr"].to(dev)
        hr = batch["hr"].to(dev)
        with autocast(enabled=(dev.type == "cuda")):
            pred = model(lr)
            if pred.shape != hr.shape:
                pred = pred[:, :, : hr.shape[2], : hr.shape[3]]
        all_preds.append(pred.cpu())
        all_gts.append(hr.cpu())

    preds = torch.cat(all_preds)
    gts   = torch.cat(all_gts)
    metrics = batch_restoration_metrics(preds, gts)

    targets = cfg.restoration.metrics
    ok_psnr = metrics["psnr"] >= targets.psnr_target
    ok_ssim = metrics["ssim"] >= targets.ssim_target
    status = "✅ PASS" if (ok_psnr and ok_ssim) else "❌ FAIL"

    print("\n[Restoration Metrics]")
    for k, v in metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    print(f"  Targets   : PSNR≥{targets.psnr_target}dB, SSIM≥{targets.ssim_target}")
    print(f"  Status    : {status}")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Matching evaluation
# ─────────────────────────────────────────────────────────────────────────────

def eval_matching(cfg, feature_ckpt: str | None, device: str) -> dict:
    extractor = build_vit_extractor(cfg)
    if feature_ckpt and Path(feature_ckpt).exists():
        extractor.load_state_dict(
            torch.load(feature_ckpt, map_location="cpu")
        )

    evaluator = MatchingEvaluator(
        extractor=extractor,
        cfg=cfg,
        output_dir=cfg.paths.outputs,
    )
    pairs_root = Path(cfg.dataset.root_dir) / "matching_pairs"
    results = evaluator.evaluate(pairs_root=pairs_root)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    cfg  = load_config(args.config, args.overrides)
    device = args.device or cfg.pipeline.device

    all_results = {}

    # Restoration
    all_results["restoration"] = eval_restoration(cfg, args.restoration_ckpt, device)

    # Matching
    all_results["matching"] = eval_matching(cfg, args.feature_ckpt, device)

    # Save combined results
    out = Path(cfg.paths.outputs) / "metrics" / "full_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Done] Full evaluation results -> {out}")


if __name__ == "__main__":
    main()
