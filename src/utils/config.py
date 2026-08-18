"""
src/utils/config.py
===================
OmegaConf-based configuration loader with dot-access and merging.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf, DictConfig


def load_config(path: str | Path, overrides: list[str] | None = None) -> DictConfig:
    """
    Load a YAML config file and optionally apply CLI-style overrides.

    Parameters
    ----------
    path      : Path to the YAML config file.
    overrides : List of ``key=value`` strings to merge on top of the file.

    Returns
    -------
    DictConfig with dot-access support.
    """
    cfg = OmegaConf.load(str(path))
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, cli_cfg)
    return cfg  # type: ignore[return-value]


def save_config(cfg: DictConfig, path: str | Path) -> None:
    """Persist a config back to YAML."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, str(path))


def cfg_to_dict(cfg: DictConfig) -> dict[str, Any]:
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
