"""
Embedding Service
=================
Decodes an image from base64, runs it through the encoder, and returns
the feature vector.  No ML logic lives here — it delegates to ModelRegistry
and the src/ transform utilities.
"""
from __future__ import annotations

import base64
import io
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.models.loader import ModelRegistry
from backend.app.schemas.requests import EmbeddingRequest
from backend.app.schemas.responses import EmbeddingResponse

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.transforms import eval_transform  # noqa: E402

log = get_logger(__name__)


def _decode_image(image_b64: str) -> Image.Image:
    """Decode a base64 JPEG/PNG string into a PIL image."""
    try:
        raw = base64.b64decode(image_b64)
    except Exception as exc:
        raise ValueError(f"Invalid base64 payload: {exc}") from exc
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return img


class EmbeddingService:
    """Stateless service: extract a single-image embedding via a cached encoder."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._registry = ModelRegistry.get(self._settings)
        self._transform = eval_transform(self._settings.data.image_size)

    def extract(self, req: EmbeddingRequest) -> EmbeddingResponse:
        t_start = time.perf_counter()

        # 1. Decode
        try:
            pil_img = _decode_image(req.image_b64)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc

        # 2. Preprocess
        tensor = self._transform(pil_img)  # shape: (C, H, W)
        tensor = tensor.unsqueeze(0)        # shape: (1, C, H, W)

        # 3. Load encoder (cached)
        encoder = self._registry.get_encoder(
            model_name=req.model_name,
            encoder_name=req.encoder_name,
            checkpoint_path=req.checkpoint_path,
        )
        device = next(encoder.parameters()).device
        tensor = tensor.to(device)

        # 4. Forward pass
        with torch.no_grad():
            feat = encoder(tensor)  # (1, D)

        if req.normalize:
            feat = F.normalize(feat, dim=-1)

        embedding: List[float] = feat.squeeze(0).cpu().tolist()
        enc_name = req.encoder_name or self._settings.default_encoder
        ckpt_used = req.checkpoint_path or f"artifacts/checkpoints/{req.model_name}_encoder.pt"

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        log.info(
            "Extracted embedding: model=%s enc=%s dim=%d norm=%s (%.1f ms)",
            req.model_name, enc_name, len(embedding), req.normalize, elapsed_ms,
        )

        return EmbeddingResponse(
            model_name=req.model_name,
            encoder_name=enc_name,
            embedding=embedding,
            embedding_dim=len(embedding),
            normalized=req.normalize,
            checkpoint_used=ckpt_used,
            processing_time_ms=round(elapsed_ms, 2),
        )
