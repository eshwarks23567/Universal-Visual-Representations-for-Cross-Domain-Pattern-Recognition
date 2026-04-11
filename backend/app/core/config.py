"""
Core configuration — wraps configs/base.yaml with Pydantic Settings.
Environment variables (prefixed UVSSL_) override YAML values at runtime.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root is two levels above this file: backend/app/core/ -> PR1/
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CONFIG = _PROJECT_ROOT / "configs" / "base.yaml"


class DataConfig(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    image_size: int = 224
    sample_limit_per_domain: int = 5000
    probe_sample_limit_per_domain: int = 1000
    domains: Dict[str, str] = {
        "stl10": "data/raw/stl10",
        "eurosat": "data/raw/eurosat",
        "nih_chest_xray": "data/raw/nih-chest-xrays",
        "mvtec_ad": "data/raw/mvtec-ad",
    }


class SimCLRConfig(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    projection_dim: int = 128
    temperature: float = 0.2


class DINOConfig(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    out_dim: int = 8192
    temp_student: float = 0.1
    temp_teacher: float = 0.04
    teacher_momentum: float = 0.996


class SSLConfig(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    simclr: SimCLRConfig = SimCLRConfig()
    dino: DINOConfig = DINOConfig()


class TrainConfig(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    batch_size: int = 32
    num_workers: int = 4
    lr: float = 3e-4
    weight_decay: float = 0.04
    epochs_week2: int = 10
    epochs_week3: int = 10


class Settings(BaseSettings):
    """
    Top-level settings. Reads configs/base.yaml first, then applies
    any UVSSL_* environment variable overrides.
    """
    model_config = SettingsConfigDict(
        env_prefix="UVSSL_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # Paths
    project_root: Path = _PROJECT_ROOT
    artifacts_dir: Path = _PROJECT_ROOT / "artifacts"
    weights_dir: Path = _PROJECT_ROOT / "backend" / "weights"
    experiments_dir: Path = _PROJECT_ROOT / "backend" / "experiments"

    # Sub-configs (populated from YAML)
    data: DataConfig = DataConfig()
    train: TrainConfig = TrainConfig()
    ssl: SSLConfig = SSLConfig()

    # Model defaults
    default_encoder: str = "vit_small_patch16_224"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False

    @field_validator("artifacts_dir", "weights_dir", "experiments_dir", mode="before")
    @classmethod
    def resolve_path(cls, v: str | Path) -> Path:
        return Path(v)


def _load_yaml_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _flatten_yaml(raw: dict) -> dict:
    """Pull nested YAML keys into a flat dict for Settings initialisation."""
    flat: dict = {}
    paths_section = raw.get("paths", {})
    if "artifacts_dir" in paths_section:
        flat["artifacts_dir"] = _PROJECT_ROOT / paths_section["artifacts_dir"]

    model_section = raw.get("model", {})
    if "encoder" in model_section:
        flat["default_encoder"] = model_section["encoder"]

    data_section = raw.get("data", {})
    if data_section:
        flat["data"] = DataConfig(**{k: v for k, v in data_section.items()
                                     if k in DataConfig.model_fields})

    train_section = raw.get("train", {})
    if train_section:
        flat["train"] = TrainConfig(**{k: v for k, v in train_section.items()
                                       if k in TrainConfig.model_fields})

    ssl_section = raw.get("ssl", {})
    if ssl_section:
        simclr_cfg = SimCLRConfig(**ssl_section.get("simclr", {}))
        dino_cfg = DINOConfig(**ssl_section.get("dino", {}))
        flat["ssl"] = SSLConfig(simclr=simclr_cfg, dino=dino_cfg)

    return flat


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    raw = _load_yaml_config(_DEFAULT_CONFIG)
    flat = _flatten_yaml(raw)
    return Settings(**flat)
