"""
tests/test_pipeline.py
======================
Unit tests for synthetic dataset generation, restoration, ViT extraction, matching, and end-to-end pipeline.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dataset.generator import SyntheticWaferDatasetGenerator, DegradationPipeline
from src.utils.config import load_config
from src.utils.metrics import compute_psnr, compute_ssim, localization_error
from src.restoration.swinir_model import SwinIR
from src.features.vit_extractor import WaferViTExtractor, PeriodicPatternAttention
from src.matching.matcher import FeatureSpaceMatcher, PixelSpaceMatcher
from src.pipeline.inference import WaferInspectionPipeline


def test_degradation_pipeline():
    degrader = DegradationPipeline(speckle_var=0.05, gaussian_var=0.01, lr_scale=2)
    hr = np.ones((128, 128), dtype=np.float32) * 0.5
    noisy, lr = degrader(hr)

    assert noisy.shape == (128, 128)
    assert lr.shape == (64, 64)
    assert np.min(noisy) >= 0.0 and np.max(noisy) <= 1.0


def test_synthetic_generator():
    with tempfile.TemporaryDirectory() as tmpdir:
        gen = SyntheticWaferDatasetGenerator(
            root_dir=tmpdir,
            num_images=10,
            image_size=128,
            lr_scale=2,
        )
        gen.generate()

        assert (Path(tmpdir) / "train" / "hr").exists()
        assert len(list((Path(tmpdir) / "train" / "hr").glob("*.png"))) > 0


def test_metrics():
    a = np.ones((64, 64), dtype=np.float32)
    b = np.ones((64, 64), dtype=np.float32) * 0.9

    psnr = compute_psnr(a, b)
    ssim = compute_ssim(a, b)
    err = localization_error(np.array([10.0, 10.0]), np.array([12.0, 10.0]))

    assert psnr > 15.0
    assert ssim > 0.5
    assert abs(err - 2.0) < 1e-5


def test_swinir_forward():
    model = SwinIR(
        upscale=2,
        in_chans=1,
        img_size=32,
        window_size=8,
        embed_dim=60,
        depths=[2, 2],
        num_heads=[2, 2],
    )
    x = torch.randn(2, 1, 32, 32)
    out = model(x)
    assert out.shape == (2, 1, 64, 64)


def test_ppa_and_vit():
    ppa = PeriodicPatternAttention(grid_size=14)
    tokens = torch.randn(2, 196, 768)
    out_tokens = ppa(tokens)
    assert out_tokens.shape == (2, 196, 768)

    extractor = WaferViTExtractor(
        backbone="vit_base_patch16_224",
        pretrained=False,
        ppa_enabled=True,
    )
    img = torch.randn(2, 1, 224, 224)
    feat = extractor(img)
    assert feat.shape == (2, 768)
    # Check normalization
    norm = torch.norm(feat, dim=-1)
    assert torch.allclose(norm, torch.ones_like(norm), atol=1e-4)


def test_pipeline_end_to_end():
    extractor = WaferViTExtractor(pretrained=False)
    matcher = FeatureSpaceMatcher(extractor=extractor, stride=16, device="cpu")
    pipeline = WaferInspectionPipeline(
        restoration_model=None,
        feature_extractor=extractor,
        matcher=matcher,
        device="cpu",
    )

    template = np.random.rand(64, 64).astype(np.float32)
    search = np.random.rand(64, 64).astype(np.float32)

    result = pipeline.run(template, search, crop_size=32)
    assert isinstance(result.cx, float)
    assert isinstance(result.cy, float)
    assert "total_ms" in result.timing
