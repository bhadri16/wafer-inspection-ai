"""
src/restoration/trainer.py
===========================
Training loop for the SwinIR restoration model.

Features
--------
- Mixed-precision (AMP) training
- Cosine annealing LR with linear warmup
- Gradient clipping
- TensorBoard logging
- Checkpoint saving/resuming
- PSNR / SSIM evaluation on val set
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.dataset.dataloader import make_restoration_loaders
from src.restoration.losses import RestorationLoss
from src.restoration.swinir_model import SwinIR, build_swinir
from src.utils.metrics import batch_restoration_metrics


class RestorationTrainer:
    """
    Orchestrates SwinIR training with:
    - AMP (automatic mixed precision)
    - warmup + cosine LR
    - grad clipping
    - periodic checkpoint saves
    - TensorBoard logging
    """

    def __init__(self, cfg, device: str = "cuda") -> None:
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"[Trainer] Using device: {self.device}")

        # ── Model ────────────────────────────────────────────────────────
        self.model: SwinIR = build_swinir(cfg).to(self.device)
        num_params = sum(p.numel() for p in self.model.parameters()) / 1e6
        print(f"[Trainer] SwinIR parameters: {num_params:.1f}M")

        # ── Loss ─────────────────────────────────────────────────────────
        lw = cfg.restoration.training.loss_weights
        self.criterion = RestorationLoss(
            pixel_weight=lw.pixel,
            perceptual_weight=lw.perceptual,
            ssim_weight=lw.ssim,
            use_perceptual=(lw.perceptual > 0),
        ).to(self.device)

        # ── Optimiser ───────────────────────────────────────────────────
        tcfg = cfg.restoration.training
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=tcfg.lr,
            weight_decay=1e-4,
        )

        # ── Schedulers: warmup + cosine ──────────────────────────────────
        warmup_sched = LinearLR(
            self.optimizer,
            start_factor=0.01,
            total_iters=tcfg.warmup_epochs,
        )
        cosine_sched = CosineAnnealingLR(
            self.optimizer,
            T_max=tcfg.epochs - tcfg.warmup_epochs,
            eta_min=tcfg.lr_min,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[tcfg.warmup_epochs],
        )

        # ── AMP ──────────────────────────────────────────────────────────
        self.scaler = GradScaler(enabled=(self.device.type == "cuda"))
        self.grad_clip = tcfg.grad_clip

        # ── Data ─────────────────────────────────────────────────────────
        self.loaders = make_restoration_loaders(
            data_root=cfg.dataset.root_dir,
            batch_size=tcfg.batch_size,
            hr_size=cfg.dataset.image_size,
        )

        # ── Logging ──────────────────────────────────────────────────────
        log_dir = Path(cfg.paths.logs) / "restoration"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))
        self.ckpt_dir = Path(cfg.paths.checkpoints) / "restoration"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.epochs = tcfg.epochs
        self.save_every = tcfg.save_every
        self.log_every = tcfg.log_every
        self.global_step = 0
        self.best_psnr = 0.0

    # ------------------------------------------------------------------
    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        loader = self.loaders["train"]
        epoch_losses: Dict[str, list] = {"total": [], "pixel": [], "ssim": []}

        pbar = tqdm(loader, desc=f"Epoch {epoch}", ncols=90, leave=False)
        for batch in pbar:
            lr = batch["lr"].to(self.device, non_blocking=True)
            hr = batch["hr"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=(self.device.type == "cuda")):
                pred = self.model(lr)
                # Pad/crop pred to match hr if spatial dims differ
                if pred.shape != hr.shape:
                    pred = pred[:, :, : hr.shape[2], : hr.shape[3]]
                loss_dict = self.criterion(pred, hr)

            self.scaler.scale(loss_dict["total"]).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            for k in epoch_losses:
                if k in loss_dict:
                    epoch_losses[k].append(loss_dict[k].item())

            if self.global_step % self.log_every == 0:
                self.writer.add_scalar(
                    "train/loss_total", loss_dict["total"].item(), self.global_step
                )
                self.writer.add_scalar(
                    "train/lr",
                    self.optimizer.param_groups[0]["lr"],
                    self.global_step,
                )
            self.global_step += 1
            pbar.set_postfix(loss=f"{loss_dict['total'].item():.4f}")

        return {k: sum(v) / max(len(v), 1) for k, v in epoch_losses.items()}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _val_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        loader = self.loaders["val"]
        all_preds, all_gts = [], []

        for batch in tqdm(loader, desc="  Val", ncols=80, leave=False):
            lr = batch["lr"].to(self.device, non_blocking=True)
            hr = batch["hr"].to(self.device, non_blocking=True)

            with autocast(enabled=(self.device.type == "cuda")):
                pred = self.model(lr)
                if pred.shape != hr.shape:
                    pred = pred[:, :, : hr.shape[2], : hr.shape[3]]

            all_preds.append(pred.cpu())
            all_gts.append(hr.cpu())

        preds = torch.cat(all_preds, dim=0)
        gts = torch.cat(all_gts, dim=0)
        metrics = batch_restoration_metrics(preds, gts)

        for k, v in metrics.items():
            self.writer.add_scalar(f"val/{k}", v, epoch)

        return metrics

    # ------------------------------------------------------------------
    def _save_checkpoint(self, epoch: int, metrics: Dict[str, float]) -> None:
        ckpt = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "metrics": metrics,
        }
        path = self.ckpt_dir / f"swinir_epoch{epoch:03d}.pt"
        torch.save(ckpt, path)
        print(f"  [Saved] {path}")

        if metrics.get("psnr", 0) > self.best_psnr:
            self.best_psnr = metrics["psnr"]
            best_path = self.ckpt_dir / "swinir_best.pt"
            torch.save(ckpt, best_path)
            print(f"  [Best!] PSNR={self.best_psnr:.2f}dB -> {best_path}")

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(str(path), map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.global_step = ckpt["global_step"]
        print(f"[Trainer] Resumed from {path} (epoch {ckpt['epoch']})")

    # ------------------------------------------------------------------
    def train(self) -> None:
        """Full training loop."""
        print(f"[Trainer] Starting training for {self.epochs} epochs …")
        t0 = time.time()

        for epoch in range(1, self.epochs + 1):
            train_losses = self._train_epoch(epoch)
            self.scheduler.step()

            val_metrics = self._val_epoch(epoch)
            psnr = val_metrics.get("psnr", 0)
            ssim = val_metrics.get("ssim", 0)

            elapsed = (time.time() - t0) / 60
            print(
                f"Epoch {epoch:3d}/{self.epochs} | "
                f"Loss {train_losses['total']:.4f} | "
                f"PSNR {psnr:.2f}dB | SSIM {ssim:.4f} | "
                f"Elapsed {elapsed:.1f}min"
            )

            if epoch % self.save_every == 0 or epoch == self.epochs:
                self._save_checkpoint(epoch, val_metrics)

        self.writer.close()
        print(f"[Trainer] Training complete. Best PSNR = {self.best_psnr:.2f}dB")
