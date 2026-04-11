"""
POST /predict
=============
Run a domain-classification prediction for a single image.

Strategy: extract the embedding, then compute cosine similarity against
per-domain centroid embeddings (loaded from artifacts/embeddings/).
If centroids are not yet computed, returns the raw embedding with
a uniform domain score distribution.
"""
from __future__ import annotations

import time
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import APIRouter, HTTPException, status

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.schemas.requests import PredictRequest, EmbeddingRequest
from backend.app.schemas.responses import PredictResponse
from backend.app.services.embedding_service import EmbeddingService
from backend.app.utils.artifact_store import ArtifactStore

log = get_logger(__name__)
router = APIRouter(prefix="/predict", tags=["Prediction"])

_service = EmbeddingService()
_store = ArtifactStore()
_settings = get_settings()

_DOMAIN_NAMES = list(_settings.data.domains.keys())


def _load_domain_centroids() -> Dict[str, np.ndarray]:
    """
    Load pre-computed per-domain centroid embeddings.
    Returns an empty dict if the artifacts do not exist yet.
    """
    try:
        embeddings = _store.read_npy("embeddings/embeddings.npy")    # (N, D)
        labels = _store.read_npy("embeddings/domain_labels.npy")     # (N,)
    except FileNotFoundError:
        return {}

    centroids: Dict[str, np.ndarray] = {}
    for idx, name in enumerate(_DOMAIN_NAMES):
        mask = labels == idx
        if mask.sum() > 0:
            centroids[name] = embeddings[mask].mean(axis=0)
    return centroids


@router.post(
    "",
    response_model=PredictResponse,
    summary="Predict domain affinities for an image",
    responses={
        400: {"description": "Invalid image or model"},
    },
)
async def predict(req: PredictRequest) -> PredictResponse:
    """
    Encode the image and return softmax-normalised cosine similarities
    against per-domain centroid embeddings.

    When centroids are not yet computed (run `evaluate_embeddings` first),
    returns a uniform distribution over domains.
    """
    t0 = time.perf_counter()

    # 1. Extract embedding
    emb_req = EmbeddingRequest(
        image_b64=req.image_b64,
        model_name=req.model_name,
        encoder_name=req.encoder_name,
        normalize=True,
    )
    try:
        emb_resp = _service.extract(emb_req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    embedding = np.array(emb_resp.embedding, dtype=np.float32)

    # 2. Score against centroids
    centroids = _load_domain_centroids()
    if centroids:
        raw_scores = {}
        for name, centroid in centroids.items():
            centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-8)
            raw_scores[name] = float(np.dot(embedding, centroid_norm))

        # Softmax
        score_arr = np.array([raw_scores[n] for n in _DOMAIN_NAMES if n in raw_scores])
        exp_s = np.exp(score_arr - score_arr.max())
        softmax_scores = exp_s / exp_s.sum()
        domain_scores = {
            name: round(float(s), 6)
            for name, s in zip(
                [n for n in _DOMAIN_NAMES if n in raw_scores],
                softmax_scores,
            )
        }
    else:
        # Fallback: uniform
        domain_scores = {name: round(1.0 / len(_DOMAIN_NAMES), 6) for name in _DOMAIN_NAMES}

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return PredictResponse(
        model_name=req.model_name,
        encoder_name=emb_resp.encoder_name,
        domain=req.domain,
        domain_scores=domain_scores,
        embedding_dim=emb_resp.embedding_dim,
        processing_time_ms=round(elapsed_ms, 2),
    )
