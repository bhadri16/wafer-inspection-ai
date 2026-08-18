"""
scripts/train_features.py
==========================
Fine-tune the ViT feature extractor (with PPA) on semiconductor images.

Usage
-----
python scripts/train_features.py --config configs/default.yaml
python scripts/train_features.py --config configs/default.yaml features.fine_tuning.epochs=5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.trainer import ViTFineTuner
from src.utils.config import load_config, save_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune ViT feature extractor")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("overrides", nargs="*")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    device = args.device or cfg.pipeline.device

    tuner = ViTFineTuner(cfg, device=device)
    if args.resume:
        tuner.load_checkpoint(args.resume)

    save_config(cfg, Path(cfg.paths.checkpoints) / "features" / "config.yaml")
    tuner.train()


if __name__ == "__main__":
    main()
