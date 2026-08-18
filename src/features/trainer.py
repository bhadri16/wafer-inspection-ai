"""
src/features/trainer.py
========================
Fine-tuning loop for the WaferViTExtractor.

Training strategy
-----------------
- Triplet loss for discriminative feature learning
- Auxiliary periodic-frequency penalty loss
- Only the non-frozen layers (PPA + last N ViT blocks) are updated
- AdamW + cosine LR
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms as T
from tqdm import tqdm
from PIL import Image
import numpy as np

from src.features.vit_extractor import (
    WaferViTExtractor,
    TripletLoss,
    PeriodicFrequencyLoss,
    build_vit_extractor,
)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset for ViT fine-tuning (patch crops with pattern-type labels)
# ─────────────────────────────────────────────────────────────────────────────

PATTERN_LABELS = {
    "dram_grid": 0,
    "finfet_array": 1,
    "nand_flash": 2,
    "logic_cell": 3,
}


class WaferPatchDataset(Dataset):
    """
    Returns random 224×224 crops from HR wafer images together with
    pattern-type labels (inferred from filename stem).
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        img_size: int = 224,
        augment: bool = True,
    ) -> None:
        self.hr_dir = Path(root) / split / "hr"
        self.stems = sorted(p.stem for p in self.hr_dir.glob("*.png"))
        self.img_size = img_size
        self.augment = augment
        self._to_tensor = T.ToTensor()

    def __len__(self) -> int:
        return len(self.stems)

    def _label_from_stem(self, stem: str) -> int:
        for name, lbl in PATTERN_LABELS.items():
            if name in stem:
                return lbl
        return 0  # fallback

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        stem = self.stems[idx]
        img = Image.open(self.hr_dir / f"{stem}.png").convert("L")

        # Random crop to img_size
        w, h = img.size
        if w > self.img_size and h > self.img_size:
            x0 = torch.randint(0, w - self.img_size, (1,)).item()
            y0 = torch.randint(0, h - self.img_size, (1,)).item()
            img = img.crop((x0, y0, x0 + self.img_size, y0 + self.img_size))
        else:
            img = img.resize((self.img_size, self.img_size), Image.BICUBIC)

        tensor = self._to_tensor(img)  # (1, H, W)

        if self.augment:
            if torch.rand(1) > 0.5:
                tensor = torch.flip(tensor, [-1])
            if torch.rand(1) > 0.5:
                tensor = torch.flip(tensor, [-2])

        label = self._label_from_stem(stem)
        return {"image": tensor, "label": torch.tensor(label, dtype=torch.long)}


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class ViTFineTuner:
    """Fine-tunes WaferViTExtractor with triplet + frequency penalty losses."""

    def __init__(self, cfg, device: str = "cuda") -> None:
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Model
        self.model = build_vit_extractor(cfg).to(self.device)
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad) / 1e6
        print(f"[ViT Fine-tuner] Trainable params: {n_params:.1f}M")

        # Losses
        fcfg = cfg.features.fine_tuning
        pa   = cfg.features.periodic_attention
        self.triplet_loss  = TripletLoss(margin=fcfg.margin)
        self.freq_loss     = PeriodicFrequencyLoss(weight=pa.freq_penalty_weight)

        # Optimiser (only trainable params)
        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=fcfg.lr,
            weight_decay=1e-4,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=fcfg.epochs, eta_min=fcfg.lr * 0.01
        )

        # AMP
        self.scaler = GradScaler(enabled=(self.device.type == "cuda"))

        # Data
        dc = cfg.dataset
        fc = cfg.features
        train_ds = WaferPatchDataset(dc.root_dir, "train", fc.img_size)
        val_ds   = WaferPatchDataset(dc.root_dir, "val",   fc.img_size, augment=False)
        self.train_loader = DataLoader(
            train_ds, batch_size=fcfg.batch_size, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True,
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=fcfg.batch_size, shuffle=False,
            num_workers=2, pin_memory=True,
        )

        # Logging
        log_dir = Path(cfg.paths.logs) / "features"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))
        self.ckpt_dir = Path(cfg.paths.checkpoints) / "features"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.epochs = fcfg.epochs
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.grid_size = fc.img_size // fc.patch_size

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        losses = []
        for batch in tqdm(self.train_loader, desc=f"ViT Epoch {epoch}", ncols=80, leave=False):
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(self.device.type == "cuda")):
                cls_feat, patches = self.model(images, return_patch_tokens=True)
                loss = self.triplet_loss(cls_feat, labels)
                loss = loss + self.freq_loss(patches, self.grid_size)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            losses.append(loss.item())
            self.writer.add_scalar("vit/train_loss", loss.item(), self.global_step)
            self.global_step += 1

        return float(np.mean(losses))

    @torch.no_grad()
    def _val_epoch(self) -> float:
        self.model.eval()
        losses = []
        for batch in self.val_loader:
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)
            with autocast(enabled=(self.device.type == "cuda")):
                cls_feat, patches = self.model(images, return_patch_tokens=True)
                loss = self.triplet_loss(cls_feat, labels)
                loss = loss + self.freq_loss(patches, self.grid_size)
            losses.append(loss.item())
        return float(np.mean(losses))

    def train(self) -> None:
        print(f"[ViT] Fine-tuning for {self.epochs} epochs …")
        for epoch in range(1, self.epochs + 1):
            tr_loss = self._train_epoch(epoch)
            val_loss = self._val_epoch()
            self.scheduler.step()
            self.writer.add_scalar("vit/val_loss", val_loss, epoch)
            print(f"  Epoch {epoch:3d}/{self.epochs} | train {tr_loss:.4f} | val {val_loss:.4f}")

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                path = self.ckpt_dir / "vit_best.pt"
                torch.save(self.model.state_dict(), path)
                print(f"  [Best] saved -> {path}")

        self.writer.close()

    def load_checkpoint(self, path: str | Path) -> None:
        self.model.load_state_dict(
            torch.load(str(path), map_location=self.device)
        )
        print(f"[ViT] Loaded from {path}")
