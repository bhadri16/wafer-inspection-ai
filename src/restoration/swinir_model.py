"""
src/restoration/swinir_model.py
================================
SwinIR-based image restoration model for wafer super-resolution + denoising.

Architecture
------------
Shallow feature extraction  (3×3 conv)
    ↓
Deep feature extraction     (N × RSTB blocks, each with SwinTransformerLayer)
    ↓
Reconstruction              (PixelShuffle upsampling + conv)

References
----------
Liang et al. "SwinIR: Image Restoration Using Swin Transformer" ICCVW 2021
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ─────────────────────────────────────────────────────────────────────────────
# Window-based multi-head self-attention helpers
# ─────────────────────────────────────────────────────────────────────────────

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition feature map into non-overlapping windows.

    Args
    ----
    x           : (B, H, W, C)
    window_size : integer window side-length

    Returns
    -------
    windows : (num_windows * B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, window_size, window_size, C)
    return windows


def window_reverse(
    windows: torch.Tensor, window_size: int, H: int, W: int
) -> torch.Tensor:
    """Reverse window_partition."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    x = x.view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """
    Window-based multi-head self-attention with relative position bias.
    Supports both regular and shifted windows (SW-MSA).
    """

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords = torch.stack(
            torch.meshgrid(
                torch.arange(window_size), torch.arange(window_size), indexing="ij"
            )
        )  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # Relative position bias
        rpb = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size ** 2, self.window_size ** 2, -1
        )
        rpb = rpb.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + rpb.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(
                1
            ).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Swin Transformer Layer (one block)
# ─────────────────────────────────────────────────────────────────────────────

class SwinTransformerLayer(nn.Module):
    """
    One Swin Transformer block.
    Alternates between W-MSA and SW-MSA based on `shift_size`.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        input_resolution: Tuple[int, int] = (64, 64),
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.input_resolution = input_resolution

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

        # Cyclic shift mask
        if shift_size > 0:
            H, W = input_resolution
            img_mask = torch.zeros(1, H, W, 1)
            h_slices = (
                slice(0, -window_size),
                slice(-window_size, -shift_size),
                slice(-shift_size, None),
            )
            w_slices = (
                slice(0, -window_size),
                slice(-window_size, -shift_size),
                slice(-shift_size, None),
            )
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, window_size)
            mask_windows = mask_windows.view(-1, window_size * window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(
                attn_mask == 0, 0.0
            )
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x: torch.Tensor, x_size: Tuple[int, int] | None = None) -> torch.Tensor:
        if x_size is not None:
            H, W = x_size
        else:
            H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, f"Length {L} != H*W ({H}*{W})"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        
        # Calculate mask dynamically if size differs from default input resolution
        mask = self.attn_mask if (H, W) == self.input_resolution else None
        attn_windows = self.attn(x_windows, mask=mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Residual Swin Transformer Block (RSTB)
# ─────────────────────────────────────────────────────────────────────────────

class RSTB(nn.Module):
    """Residual Swin Transformer Block: N × SwinLayer + conv + residual."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float,
        input_resolution: Tuple[int, int],
        resi_connection: str = "1conv",
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                SwinTransformerLayer(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    input_resolution=input_resolution,
                )
                for i in range(depth)
            ]
        )
        if resi_connection == "1conv":
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1),
            )
        self.input_resolution = input_resolution
        self.dim = dim

    def forward(self, x: torch.Tensor, x_size: Tuple[int, int] | None = None) -> torch.Tensor:
        if x_size is not None:
            H, W = x_size
        else:
            H, W = self.input_resolution
        B, L, C = x.shape
        residual = x
        for layer in self.layers:
            x = layer(x, x_size=(H, W))
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.conv(x)
        x = x.view(B, C, H * W).transpose(1, 2)
        return x + residual


# ─────────────────────────────────────────────────────────────────────────────
# Upsample tail
# ─────────────────────────────────────────────────────────────────────────────

class UpsamplePixelShuffle(nn.Module):
    """PixelShuffle-based upsampler for arbitrary integer scale."""

    def __init__(self, scale: int, dim: int) -> None:
        super().__init__()
        self.scale = scale
        layers: List[nn.Module] = []
        if scale in (2, 3):
            layers += [nn.Conv2d(dim, (scale ** 2) * dim, 3, 1, 1), nn.PixelShuffle(scale)]
        elif scale == 4:
            layers += [
                nn.Conv2d(dim, 4 * dim, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.Conv2d(dim, 4 * dim, 3, 1, 1),
                nn.PixelShuffle(2),
            ]
        else:
            raise ValueError(f"Unsupported upscale factor: {scale}")
        self.up = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


# ─────────────────────────────────────────────────────────────────────────────
# Full SwinIR model
# ─────────────────────────────────────────────────────────────────────────────

class SwinIR(nn.Module):
    """
    SwinIR: Swin Transformer-based Image Restoration.

    Parameters
    ----------
    upscale         : integer upsampling factor (2 or 4)
    in_chans        : input channels (1 = grayscale, 3 = RGB)
    img_size        : spatial size of the input patch (must be divisible by window_size)
    window_size     : attention window size
    embed_dim       : channel dimension after shallow feature extraction
    depths          : list of depths (number of SwinLayers) per RSTB
    num_heads       : list of attention heads per RSTB
    mlp_ratio       : MLP expansion ratio
    upsampler       : "pixelshuffle" (SR) or "none" (denoise)
    resi_connection : "1conv" | "3conv"
    """

    def __init__(
        self,
        upscale: int = 2,
        in_chans: int = 1,
        img_size: int = 64,
        window_size: int = 8,
        embed_dim: int = 180,
        depths: List[int] | None = None,
        num_heads: List[int] | None = None,
        mlp_ratio: float = 2.0,
        upsampler: str = "pixelshuffle",
        resi_connection: str = "1conv",
    ) -> None:
        super().__init__()
        depths = depths or [6, 6, 6, 6, 6, 6]
        num_heads = num_heads or [6, 6, 6, 6, 6, 6]
        assert len(depths) == len(num_heads)

        self.upscale = upscale
        self.window_size = window_size
        self.upsampler = upsampler
        input_resolution = (img_size, img_size)

        # ── Shallow feature extraction ────────────────────────────────────
        self.conv_first = nn.Conv2d(in_chans, embed_dim, 3, 1, 1)

        # ── Deep feature extraction (RSTB stack) ─────────────────────────
        self.body = nn.ModuleList(
            [
                RSTB(
                    dim=embed_dim,
                    depth=d,
                    num_heads=h,
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    input_resolution=input_resolution,
                    resi_connection=resi_connection,
                )
                for d, h in zip(depths, num_heads)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)

        # ── Reconstruction ────────────────────────────────────────────────
        if upsampler == "pixelshuffle":
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, 64, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True)
            )
            self.upsample = UpsamplePixelShuffle(upscale, 64)
            self.conv_last = nn.Conv2d(64, in_chans, 3, 1, 1)
        else:  # denoise only – no spatial upsampling
            self.conv_last = nn.Conv2d(embed_dim, in_chans, 3, 1, 1)

        self._init_weights()
        self.img_size = img_size
        self.embed_dim = embed_dim

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _check_image_size(self, x: torch.Tensor) -> torch.Tensor:
        """Pad input to be divisible by window_size."""
        _, _, h, w = x.shape
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), "reflect")
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2:]
        x = self._check_image_size(x)

        # Shallow features
        feat = self.conv_first(x)

        # Flatten for transformer blocks
        B, C, Hf, Wf = feat.shape
        feat_seq = feat.view(B, C, Hf * Wf).transpose(1, 2)  # B, HW, C

        # Deep features
        for rstb in self.body:
            feat_seq = rstb(feat_seq, x_size=(Hf, Wf))
        feat_seq = self.norm(feat_seq)

        # Reshape back
        feat_out = feat_seq.transpose(1, 2).view(B, C, Hf, Wf)
        feat_out = self.conv_after_body(feat_out) + feat

        # Reconstruction
        if self.upsampler == "pixelshuffle":
            out = self.conv_before_upsample(feat_out)
            out = self.conv_last(self.upsample(out))
        else:
            out = self.conv_last(feat_out)

        # Crop padding
        out = out[:, :, : H * self.upscale, : W * self.upscale]
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_swinir(cfg) -> SwinIR:  # type: ignore[no-untyped-def]
    """Build SwinIR from OmegaConf config node."""
    rcfg = cfg.restoration
    sc = rcfg.swinir
    return SwinIR(
        upscale=rcfg.upscale,
        in_chans=1,
        img_size=sc.img_size,
        window_size=sc.window_size,
        embed_dim=sc.embed_dim,
        depths=list(sc.depths),
        num_heads=list(sc.num_heads),
        mlp_ratio=sc.mlp_ratio,
        upsampler=sc.upsampler,
        resi_connection=sc.resi_connection,
    )
