"""
src/dataset/dataloader.py
=========================
PyTorch Dataset classes for restoration and matching tasks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


# ─────────────────────────────────────────────────────────────────────────────
# Restoration dataset
# ─────────────────────────────────────────────────────────────────────────────

class WaferRestorationDataset(Dataset):
    """
    Pairs of (LR, HR) images for super-resolution / denoising training.

    Parameters
    ----------
    root   : Path to split dir, e.g.  data/train
    augment: Whether to apply random flips and rotations.
    hr_size: Expected HR spatial size (used for deterministic crop if needed).
    """

    def __init__(
        self,
        root: str | Path,
        augment: bool = True,
        hr_size: int = 512,
        lr_size: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.augment = augment
        self.hr_size = hr_size
        self.lr_size = lr_size or hr_size // 2

        self.hr_dir = self.root / "hr"
        self.lr_dir = self.root / "lr"

        self.stems: List[str] = sorted(
            p.stem for p in self.hr_dir.glob("*.png")
        )
        if not self.stems:
            raise FileNotFoundError(
                f"No HR images found in {self.hr_dir}. "
                "Run src/dataset/generator.py first."
            )

        # Common transforms
        self._to_tensor = T.ToTensor()

    def __len__(self) -> int:
        return len(self.stems)

    def _load_gray(self, path: Path) -> torch.Tensor:
        """Load a grayscale PNG as float32 tensor [1, H, W] in [0, 1]."""
        img = Image.open(path).convert("L")
        return self._to_tensor(img)  # type: ignore[return-value]

    def _augment(
        self, hr: torch.Tensor, lr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Random horizontal flip
        if torch.rand(1) > 0.5:
            hr = torch.flip(hr, [-1])
            lr = torch.flip(lr, [-1])
        # Random vertical flip
        if torch.rand(1) > 0.5:
            hr = torch.flip(hr, [-2])
            lr = torch.flip(lr, [-2])
        # Random 90° rotation (0 / 90 / 180 / 270)
        k = int(torch.randint(0, 4, (1,)))
        if k > 0:
            hr = torch.rot90(hr, k, [-2, -1])
            lr = torch.rot90(lr, k, [-2, -1])
        return hr, lr

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        stem = self.stems[idx]
        hr = self._load_gray(self.hr_dir / f"{stem}.png")
        lr = self._load_gray(self.lr_dir / f"{stem}.png")

        if self.augment:
            hr, lr = self._augment(hr, lr)

        return {"hr": hr, "lr": lr, "stem": stem}


# ─────────────────────────────────────────────────────────────────────────────
# Matching dataset
# ─────────────────────────────────────────────────────────────────────────────

class WaferMatchingDataset(Dataset):
    """
    Dataset for template-matching evaluation.

    Each sample:
        template : [1, H_t, W_t]  – reference patch (1×)
        search   : [1, H_s, W_s]  – degraded, shrunk search image (10×)
        gt_loc   : [2]             – ground-truth (cx, cy) in search coords
    """

    def __init__(
        self,
        root: str | Path,
        img_size: int = 224,  # resize for ViT backbone
    ) -> None:
        self.root = Path(root)
        self.template_dir = self.root / "templates"
        self.search_dir = self.root / "searches"
        self.gt_dir = self.root / "gt"

        self.stems: List[str] = sorted(
            p.stem for p in self.template_dir.glob("*.png")
        )
        self.img_size = img_size
        self._to_tensor = T.ToTensor()

    def __len__(self) -> int:
        return len(self.stems)

    def _load_resize(self, path: Path, size: int) -> torch.Tensor:
        img = Image.open(path).convert("L").resize(
            (size, size), Image.BICUBIC
        )
        return self._to_tensor(img)  # type: ignore

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        stem = self.stems[idx]
        template = self._load_resize(
            self.template_dir / f"{stem}.png", self.img_size
        )
        search = self._load_resize(
            self.search_dir / f"{stem}.png", self.img_size
        )
        gt_loc = torch.from_numpy(
            np.load(self.gt_dir / f"{stem}.npy")
        )

        return {"template": template, "search": search, "gt_loc": gt_loc}


# ─────────────────────────────────────────────────────────────────────────────
# Factory helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_restoration_loaders(
    data_root: str | Path,
    batch_size: int = 8,
    num_workers: int = 4,
    hr_size: int = 512,
) -> Dict[str, DataLoader]:
    """Return train / val / test DataLoaders for restoration."""
    loaders: Dict[str, DataLoader] = {}
    for split, augment in [("train", True), ("val", False), ("test", False)]:
        ds = WaferRestorationDataset(
            root=Path(data_root) / split,
            augment=augment,
            hr_size=hr_size,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train"),
        )
    return loaders


def make_matching_loader(
    pairs_root: str | Path,
    batch_size: int = 1,
    num_workers: int = 2,
    img_size: int = 224,
) -> DataLoader:
    """Return a DataLoader for the matching-pair evaluation set."""
    ds = WaferMatchingDataset(root=pairs_root, img_size=img_size)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
