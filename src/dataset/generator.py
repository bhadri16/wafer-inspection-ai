"""
src/dataset/generator.py
========================
Synthetic semiconductor pattern generator for wafer inspection training data.

Patterns supported
------------------
* DRAM grid   – highly periodic 2-D grid of square cells
* FinFET array – parallel fin lines with gate crossing
* NAND flash   – wordline / bitline crossbar geometry
* Logic cell   – irregular metal routing + via arrays

Degradation pipeline
--------------------
1. Speckle noise (multiplicative Gaussian)
2. Additive Gaussian noise
3. Salt-and-pepper noise
4. Bicubic downsampling  (2× by default: 512→256)
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Literal, Tuple, Dict, Any

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────────────────────────────────────

PatternType = Literal["dram_grid", "finfet_array", "nand_flash", "logic_cell"]


def _clamp(img: np.ndarray) -> np.ndarray:
    """Clip float image to [0, 1]."""
    return np.clip(img, 0.0, 1.0)


def _float2uint8(img: np.ndarray) -> np.ndarray:
    return (img * 255.0).astype(np.uint8)


def _uint82float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


# ─────────────────────────────────────────────────────────────────────────────
# Pattern generators  (return float32 arrays in [0, 1], shape HxW)
# ─────────────────────────────────────────────────────────────────────────────

def _gen_dram_grid(
    size: int = 512,
    cell_size: int | None = None,
    line_width: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Generates a DRAM-style 2-D periodic grid.
    Each period = cell_size pixels; lines of width line_width separate cells.
    """
    rng = rng or np.random.default_rng()
    cell_size = cell_size or int(rng.integers(16, 48))
    line_width = line_width or max(2, cell_size // 8)

    img = np.ones((size, size), dtype=np.float32) * 0.85  # background

    # Horizontal & vertical word/bit lines
    for start in range(0, size, cell_size):
        img[start : start + line_width, :] = 0.15
        img[:, start : start + line_width] = 0.15

    # Cell fill (capacitor region) with slight intensity variation
    y_coords = np.arange(size)
    x_coords = np.arange(size)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
    in_cell = (yy % cell_size > line_width) & (xx % cell_size > line_width)
    noise_map = rng.uniform(-0.05, 0.05, (size, size)).astype(np.float32)
    img = np.where(in_cell, img + noise_map, img)

    # Defect spots (0–5 random dark/bright spots)
    num_defects = int(rng.integers(0, 6))
    for _ in range(num_defects):
        cy, cx = int(rng.integers(0, size)), int(rng.integers(0, size))
        r = int(rng.integers(2, 8))
        val = float(rng.choice([0.0, 1.0]))
        cv2.circle(img, (cx, cy), r, val, -1)

    return _clamp(img)


def _gen_finfet_array(
    size: int = 512,
    pitch: int | None = None,
    fin_width: int | None = None,
    gate_pitch: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    FinFET array: parallel horizontal fins crossed by vertical gate lines.
    """
    rng = rng or np.random.default_rng()
    pitch = pitch or int(rng.integers(12, 32))
    fin_width = fin_width or max(2, pitch // 4)
    gate_pitch = gate_pitch or int(rng.integers(24, 64))
    gate_width = max(3, gate_pitch // 6)

    img = np.zeros((size, size), dtype=np.float32)

    # Fins (horizontal stripes)
    for y in range(0, size, pitch):
        img[y : y + fin_width, :] = 0.90

    # Gates (vertical stripes) – brighter
    for x in range(0, size, gate_pitch):
        img[:, x : x + gate_width] = np.maximum(
            img[:, x : x + gate_width], 0.60
        )
        # Junction highlight where fin meets gate
        for y in range(0, size, pitch):
            img[y : y + fin_width, x : x + gate_width] = 1.0

    # Add sidewall roughness
    roughness = rng.normal(0, 0.03, (size, size)).astype(np.float32)
    img = _clamp(img + roughness)

    return img


def _gen_nand_flash(
    size: int = 512,
    wordline_pitch: int | None = None,
    bitline_pitch: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    NAND flash: horizontal word-lines crossed by vertical bit-lines (crossbar).
    """
    rng = rng or np.random.default_rng()
    wl_pitch = wordline_pitch or int(rng.integers(8, 24))
    bl_pitch = bitline_pitch or int(rng.integers(8, 24))
    wl_w = max(2, wl_pitch // 3)
    bl_w = max(2, bl_pitch // 3)

    img = np.full((size, size), 0.1, dtype=np.float32)

    # Word-lines (horizontal)
    for y in range(0, size, wl_pitch):
        img[y : y + wl_w, :] = 0.75

    # Bit-lines (vertical) with slight intensity gradient to simulate
    # charging pattern
    x_lin = np.linspace(0, 1, size, dtype=np.float32)
    for x in range(0, size, bl_pitch):
        w_end = min(x + bl_w, size)
        img[:, x:w_end] = np.maximum(img[:, x:w_end], 0.55 + 0.15 * x_lin[x])

    # Cell nodes at intersections
    for y in range(0, size, wl_pitch):
        for x in range(0, size, bl_pitch):
            img[y : y + wl_w, x : x + bl_w] = 1.0

    return _clamp(img)


def _gen_logic_cell(
    size: int = 512,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Logic standard cell: irregular metal routing + via arrays + poly gates.
    """
    rng = rng or np.random.default_rng()
    img = np.full((size, size), 0.2, dtype=np.float32)

    # Multiple metal layers (horizontal + vertical routing)
    for _ in range(int(rng.integers(4, 10))):
        is_horiz = bool(rng.integers(0, 2))
        pos = int(rng.integers(0, size))
        w = int(rng.integers(3, 12))
        brightness = float(rng.uniform(0.6, 1.0))
        if is_horiz:
            img[pos : pos + w, :] = brightness
        else:
            img[:, pos : pos + w] = brightness

    # Via arrays (small bright squares)
    for _ in range(int(rng.integers(20, 80))):
        vy, vx = int(rng.integers(0, size - 8)), int(rng.integers(0, size - 8))
        vs = int(rng.integers(3, 8))
        img[vy : vy + vs, vx : vx + vs] = 0.95

    # Poly gate stripes (slightly tilted to simulate imperfection)
    for _ in range(int(rng.integers(2, 6))):
        x0 = int(rng.integers(0, size))
        angle = float(rng.uniform(-5, 5))
        pt1 = (x0, 0)
        pt2 = (int(x0 + size * math.tan(math.radians(angle))), size)
        cv2.line(img, pt1, pt2, 0.8, int(rng.integers(2, 6)))

    return _clamp(img)


# ─────────────────────────────────────────────────────────────────────────────
# Degradation pipeline
# ─────────────────────────────────────────────────────────────────────────────

class DegradationPipeline:
    """
    Applies a physically-motivated degradation stack to a clean wafer image.

    Parameters
    ----------
    speckle_var  : Variance of multiplicative Gaussian speckle noise.
    gaussian_var : Variance of additive Gaussian noise.
    sp_prob      : Probability for salt-and-pepper noise per pixel.
    lr_scale     : Integer downscale factor (e.g. 2 → 512→256).
    rng          : Reproducible random generator.
    """

    def __init__(
        self,
        speckle_var: float = 0.08,
        gaussian_var: float = 0.01,
        sp_prob: float = 0.005,
        lr_scale: int = 2,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.speckle_var = speckle_var
        self.gaussian_var = gaussian_var
        self.sp_prob = sp_prob
        self.lr_scale = lr_scale
        self.rng = rng or np.random.default_rng()

    # ------------------------------------------------------------------
    def _add_speckle(self, img: np.ndarray) -> np.ndarray:
        """Multiplicative speckle: I_out = I * (1 + N(0, σ²))."""
        noise = self.rng.normal(0.0, math.sqrt(self.speckle_var), img.shape).astype(
            np.float32
        )
        return _clamp(img * (1.0 + noise))

    def _add_gaussian(self, img: np.ndarray) -> np.ndarray:
        noise = self.rng.normal(0.0, math.sqrt(self.gaussian_var), img.shape).astype(
            np.float32
        )
        return _clamp(img + noise)

    def _add_salt_pepper(self, img: np.ndarray) -> np.ndarray:
        out = img.copy()
        mask_salt = self.rng.random(img.shape) < self.sp_prob / 2
        mask_pepper = self.rng.random(img.shape) < self.sp_prob / 2
        out[mask_salt] = 1.0
        out[mask_pepper] = 0.0
        return out

    def _downsample(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        lr_h, lr_w = h // self.lr_scale, w // self.lr_scale
        lr = cv2.resize(img, (lr_w, lr_h), interpolation=cv2.INTER_CUBIC)
        return lr

    # ------------------------------------------------------------------
    def __call__(self, hr_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        hr_image : Clean float32 array in [0,1], shape (H, W).

        Returns
        -------
        noisy_hr : HR image with noise (same spatial size).
        lr       : Degraded low-resolution image.
        """
        noisy = self._add_speckle(hr_image)
        noisy = self._add_gaussian(noisy)
        noisy = self._add_salt_pepper(noisy)
        lr = self._downsample(noisy)
        return noisy, lr


# ─────────────────────────────────────────────────────────────────────────────
# Dataset generator
# ─────────────────────────────────────────────────────────────────────────────

PATTERN_GENERATORS: Dict[str, Any] = {
    "dram_grid":   _gen_dram_grid,
    "finfet_array": _gen_finfet_array,
    "nand_flash":  _gen_nand_flash,
    "logic_cell":  _gen_logic_cell,
}


class SyntheticWaferDatasetGenerator:
    """
    Generates the full synthetic dataset and writes it to disk.

    Directory layout
    ----------------
    <root>/
        train/  hr/  lr/  noisy_hr/
        val/    hr/  lr/  noisy_hr/
        test/   hr/  lr/  noisy_hr/
    """

    def __init__(
        self,
        root_dir: str | Path,
        num_images: int = 1200,
        image_size: int = 512,
        lr_scale: int = 2,
        patterns: list[str] | None = None,
        noise_cfg: dict | None = None,
        splits: dict | None = None,
        seed: int = 42,
    ) -> None:
        self.root = Path(root_dir)
        self.num_images = num_images
        self.image_size = image_size
        self.lr_scale = lr_scale
        self.patterns = patterns or list(PATTERN_GENERATORS.keys())
        self.noise_cfg = noise_cfg or {}
        self.splits = splits or {"train": 0.70, "val": 0.15, "test": 0.15}
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.degrader = DegradationPipeline(
            speckle_var=self.noise_cfg.get("speckle_var", 0.08),
            gaussian_var=self.noise_cfg.get("gaussian_var", 0.01),
            sp_prob=self.noise_cfg.get("salt_pepper_prob", 0.005),
            lr_scale=self.lr_scale,
            rng=self.rng,
        )

    # ------------------------------------------------------------------
    def _split_indices(self) -> Dict[str, list[int]]:
        indices = list(range(self.num_images))
        # Reproducible shuffle
        rand = random.Random(self.seed)
        rand.shuffle(indices)

        n_train = int(self.num_images * self.splits["train"])
        n_val = int(self.num_images * self.splits["val"])

        return {
            "train": indices[:n_train],
            "val":   indices[n_train : n_train + n_val],
            "test":  indices[n_train + n_val :],
        }

    def _make_dirs(self, split: str) -> Dict[str, Path]:
        dirs: Dict[str, Path] = {}
        for sub in ("hr", "lr", "noisy_hr"):
            d = self.root / split / sub
            d.mkdir(parents=True, exist_ok=True)
            dirs[sub] = d
        return dirs

    def generate(self) -> None:
        """Generate and persist the full dataset."""
        print(f"[WaferGen] Generating {self.num_images} images -> {self.root}")
        splits_map = self._split_indices()

        # Create all directories
        for split in splits_map:
            self._make_dirs(split)

        # Assign patterns round-robin for balance
        pattern_cycle = [
            self.patterns[i % len(self.patterns)] for i in range(self.num_images)
        ]
        self.rng.shuffle(pattern_cycle)

        for split_name, idxs in splits_map.items():
            dirs = self._make_dirs(split_name)
            print(f"  [{split_name}]  {len(idxs)} images …")

            for idx in tqdm(idxs, desc=split_name, ncols=80):
                pattern_name = pattern_cycle[idx]
                gen_fn = PATTERN_GENERATORS[pattern_name]
                hr = gen_fn(size=self.image_size, rng=self.rng)

                noisy_hr, lr = self.degrader(hr)

                stem = f"{idx:05d}_{pattern_name}"
                Image.fromarray(_float2uint8(hr)).save(
                    dirs["hr"] / f"{stem}.png"
                )
                Image.fromarray(_float2uint8(noisy_hr)).save(
                    dirs["noisy_hr"] / f"{stem}.png"
                )
                Image.fromarray(_float2uint8(lr)).save(
                    dirs["lr"] / f"{stem}.png"
                )

        print("[WaferGen] Done.")

    def generate_matching_pairs(
        self,
        output_dir: str | Path,
        num_pairs: int = 500,
        template_size: int = 64,
        search_scale: float = 0.1,
    ) -> None:
        """
        Generate template-matching pairs for evaluating the robust matcher.

        Each pair:
          - template : 64×64 crop from an HR image  (1× reference)
          - search   : 10× shrunk full image        (navigation view)
          - gt_loc   : (cx, cy) in search image coords

        The template is at 1× (full size), while the search image is 10×
        shrunk, matching the real navigation-error-recovery scenario.
        """
        out = Path(output_dir)
        for sub in ("templates", "searches", "gt"):
            (out / sub).mkdir(parents=True, exist_ok=True)

        print(f"[WaferGen] Generating {num_pairs} matching pairs …")
        for i in tqdm(range(num_pairs), ncols=80):
            pattern_name = self.patterns[i % len(self.patterns)]
            gen_fn = PATTERN_GENERATORS[pattern_name]
            hr = gen_fn(size=self.image_size, rng=self.rng)

            # Random crop for template
            max_y = self.image_size - template_size
            max_x = self.image_size - template_size
            ty = int(self.rng.integers(0, max_y))
            tx = int(self.rng.integers(0, max_x))
            template = hr[ty : ty + template_size, tx : tx + template_size]

            # Search image: apply degradation then shrink by search_scale
            noisy_hr, _ = self.degrader(hr)
            search_h = max(1, int(self.image_size * search_scale))
            search_w = max(1, int(self.image_size * search_scale))
            search = cv2.resize(
                noisy_hr, (search_w, search_h), interpolation=cv2.INTER_AREA
            )

            # Ground-truth location in search coordinates
            gt_cx = (tx + template_size / 2) * search_scale
            gt_cy = (ty + template_size / 2) * search_scale

            stem = f"{i:05d}_{pattern_name}"
            Image.fromarray(_float2uint8(template)).save(
                out / "templates" / f"{stem}.png"
            )
            Image.fromarray(_float2uint8(search)).save(
                out / "searches" / f"{stem}.png"
            )
            np.save(
                out / "gt" / f"{stem}.npy",
                np.array([gt_cx, gt_cy], dtype=np.float32),
            )

        print(f"[WaferGen] Matching pairs saved to {out}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry-point (also callable from scripts/)
# ─────────────────────────────────────────────────────────────────────────────

def main(cfg_path: str = "configs/default.yaml") -> None:
    from src.utils.config import load_config

    cfg = load_config(cfg_path)
    dcfg = cfg.dataset

    gen = SyntheticWaferDatasetGenerator(
        root_dir=dcfg.root_dir,
        num_images=dcfg.num_images,
        image_size=dcfg.image_size,
        lr_scale=dcfg.lr_scale,
        patterns=dcfg.patterns,
        noise_cfg=dict(dcfg.noise),
        splits=dict(dcfg.splits),
        seed=dcfg.seed,
    )
    gen.generate()
    gen.generate_matching_pairs(
        output_dir=str(Path(dcfg.root_dir) / "matching_pairs"),
        num_pairs=500,
        template_size=64,
        search_scale=cfg.matching.search_scale,
    )


if __name__ == "__main__":
    main()
