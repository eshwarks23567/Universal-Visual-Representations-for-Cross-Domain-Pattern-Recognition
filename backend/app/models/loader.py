"""
Model Registry & Loader
=======================
Central place that:
  1. Knows where checkpoints live (artifacts/ hierarchy).
  2. Builds the correct encoder + SSL head from src/.
  3. Caches loaded models so each (name, ckpt_path) pair is loaded only once.

Usage
-----
    from backend.app.models.loader import ModelRegistry
    registry = ModelRegistry.get()
    encoder = registry.get_encoder("simclr")          # latest SimCLR checkpoint
    encoder = registry.get_encoder("dino", ckpt="/path/to/dino.pt")
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import get_logger

# Absolute path to the src/ tree so we can import from it
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.backbones import build_encoder  # noqa: E402
from src.ssl.simclr import SimCLR, ProjectionHead  # noqa: E402
from src.ssl.dino import DINOWrapper  # noqa: E402

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default checkpoint resolution
# ---------------------------------------------------------------------------
_DEFAULT_CHECKPOINTS: Dict[str, str] = {
    "simclr": "checkpoints/week2_simclr_encoder.pt",
    "dino": "checkpoints/week3_dino_student_encoder.pt",
}


def _resolve_checkpoint(model_name: str, ckpt_override: Optional[str], settings: Settings) -> Path:
    """Return an absolute Path to the checkpoint file."""
    if ckpt_override:
        p = Path(ckpt_override)
        if not p.is_absolute():
            p = settings.artifacts_dir / p
        return p

    rel = _DEFAULT_CHECKPOINTS.get(model_name)
    if rel is None:
        raise ValueError(f"No default checkpoint known for model '{model_name}'. "
                         f"Pass checkpoint_path explicitly.")
    return settings.artifacts_dir / rel


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------

class ModelRegistry:
    """Thread-safe singleton registry for encoder models."""

    _instance: Optional["ModelRegistry"] = None
    _lock = threading.Lock()

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._cache: Dict[str, Tuple[nn.Module, str]] = {}  # key → (model, encoder_name)
        self._cache_lock = threading.Lock()

    # -- Singleton access ----------------------------------------------------

    @classmethod
    def get(cls, settings: Optional[Settings] = None) -> "ModelRegistry":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(settings or get_settings())
        return cls._instance

    # -- Public API ----------------------------------------------------------

    def get_encoder(
        self,
        model_name: str,
        encoder_name: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
    ) -> nn.Module:
        """
        Return a *frozen* encoder (backbone only, no SSL head) ready for inference.
        The model is moved to the best available device.
        """
        ckpt_path = _resolve_checkpoint(model_name, checkpoint_path, self._settings)
        cache_key = self._cache_key(model_name, encoder_name, ckpt_path)

        with self._cache_lock:
            if cache_key in self._cache:
                log.debug("Cache hit for %s", cache_key)
                return self._cache[cache_key][0]

        encoder = self._load_encoder(model_name, encoder_name, ckpt_path)
        with self._cache_lock:
            self._cache[cache_key] = (encoder, encoder_name or self._settings.default_encoder)
        return encoder

    @property
    def loaded_models(self) -> list[str]:
        with self._cache_lock:
            return list(self._cache.keys())

    def unload(self, model_name: str) -> None:
        """Evict a model from the cache to free VRAM."""
        with self._cache_lock:
            keys_to_drop = [k for k in self._cache if k.startswith(model_name)]
            for k in keys_to_drop:
                del self._cache[k]
        log.info("Unloaded %d model(s) matching '%s'", len(keys_to_drop), model_name)

    # -- Internals -----------------------------------------------------------

    @staticmethod
    def _cache_key(model_name: str, encoder_name: Optional[str], ckpt_path: Path) -> str:
        raw = f"{model_name}:{encoder_name}:{ckpt_path}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]

    def _load_encoder(
        self,
        model_name: str,
        encoder_name: Optional[str],
        ckpt_path: Path,
    ) -> nn.Module:
        enc_name = encoder_name or self._settings.default_encoder
        log.info("Building encoder '%s' for model '%s'", enc_name, model_name)

        encoder = build_encoder(enc_name, pretrained=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not ckpt_path.exists():
            log.warning(
                "Checkpoint not found at %s — returning untrained encoder.", ckpt_path
            )
            encoder.eval()
            return encoder.to(device)

        log.info("Loading checkpoint: %s", ckpt_path)
        state = torch.load(ckpt_path, map_location=device, weights_only=True)

        # Checkpoints may store the full SSL model or just the encoder state_dict.
        if isinstance(state, dict):
            if "encoder" in state:
                # Full SimCLR/DINO checkpoint {'encoder': ..., 'projector': ...}
                enc_state = state["encoder"]
            elif "model_state_dict" in state:
                enc_state = state["model_state_dict"]
            else:
                # Bare state_dict — attempt to filter encoder keys
                enc_state = {
                    k.removeprefix("encoder."): v
                    for k, v in state.items()
                    if k.startswith("encoder.")
                } or state
        else:
            raise ValueError(f"Unexpected checkpoint format at {ckpt_path}")

        missing, unexpected = encoder.load_state_dict(enc_state, strict=False)
        if missing:
            log.warning("Missing keys in checkpoint: %s", missing[:5])
        if unexpected:
            log.warning("Unexpected keys in checkpoint: %s", unexpected[:5])

        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad_(False)

        log.info("Encoder ready on %s (feature_dim=%d)", device, encoder.feature_dim)
        return encoder.to(device)
