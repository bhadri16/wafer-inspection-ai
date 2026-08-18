"""
scripts/generate_dataset.py
============================
CLI script to generate the synthetic wafer dataset.

Usage
-----
python scripts/generate_dataset.py --config configs/default.yaml
python scripts/generate_dataset.py --config configs/default.yaml dataset.num_images=200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make src importable when running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset.generator import SyntheticWaferDatasetGenerator
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic wafer dataset")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf-style overrides, e.g. dataset.num_images=500",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)

    gen = SyntheticWaferDatasetGenerator(
        root_dir=cfg.dataset.root_dir,
        num_images=cfg.dataset.num_images,
        image_size=cfg.dataset.image_size,
        lr_scale=cfg.dataset.lr_scale,
        patterns=list(cfg.dataset.patterns),
        noise_cfg=dict(cfg.dataset.noise),
        splits=dict(cfg.dataset.splits),
        seed=cfg.dataset.seed,
    )

    gen.generate()
    gen.generate_matching_pairs(
        output_dir=str(Path(cfg.dataset.root_dir) / "matching_pairs"),
        num_pairs=500,
        template_size=64,
        search_scale=cfg.matching.search_scale,
    )

    print("\n[Done] Dataset generation complete.")
    print(f"  Data root  : {cfg.dataset.root_dir}")
    print(f"  Total imgs : {cfg.dataset.num_images}")
    print(f"  Splits     : {dict(cfg.dataset.splits)}")


if __name__ == "__main__":
    main()
