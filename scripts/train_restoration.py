"""
scripts/train_restoration.py
=============================
Train the SwinIR image restoration model.

Usage
-----
python scripts/train_restoration.py --config configs/default.yaml
python scripts/train_restoration.py --config configs/default.yaml restoration.training.epochs=5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.restoration.trainer import RestorationTrainer
from src.utils.config import load_config, save_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SwinIR restoration model")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("overrides", nargs="*")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)

    device = args.device or cfg.pipeline.device
    trainer = RestorationTrainer(cfg, device=device)

    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Save config snapshot alongside checkpoints
    save_config(cfg, Path(cfg.paths.checkpoints) / "restoration" / "config.yaml")

    trainer.train()


if __name__ == "__main__":
    main()
