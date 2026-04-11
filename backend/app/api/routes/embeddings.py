"""
POST /extract-embedding
=======================
Encode a single image into a feature vector using a trained SSL encoder.

Request body: EmbeddingRequest (image_b64, model_name, encoder_name, normalize)
Response:     EmbeddingResponse (embedding, embedding_dim, processing_time_ms, …)

The heavy lifting is done by EmbeddingService which:
  1. Base64-decodes the image
  2. Applies the standard eval_transform
  3. Looks up the encoder in ModelRegistry (loaded once, cached)
  4. Runs a torch.no_grad forward pass
  5. Optionally L2-normalises the vector
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from backend.app.schemas.requests import EmbeddingRequest
from backend.app.schemas.responses import EmbeddingResponse
from backend.app.services.embedding_service import EmbeddingService
from backend.app.core.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/extract-embedding", tags=["Embeddings"])

# One service instance per worker process; encoder models are cached inside it.
_service = EmbeddingService()


@router.post(
    "",
    response_model=EmbeddingResponse,
    summary="Extract a feature embedding from a single image",
    responses={
        400: {"description": "Invalid image payload or bad model name"},
        503: {"description": "Checkpoint not available"},
    },
)
async def extract_embedding(req: EmbeddingRequest) -> EmbeddingResponse:
    """
    Encode a base64-encoded image using the specified SSL encoder.

    - **model_name**: `simclr` or `dino` — selects the default checkpoint.
    - **encoder_name**: optionally override the backbone (`resnet50`, `vit_small_patch16_224`, …).
    - **checkpoint_path**: optionally point to a custom `.pt` file.
    - **normalize**: if `true`, L2-normalises the embedding vector.
    """
    try:
        response = _service.extract(req)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except Exception as exc:
        log.exception("Unexpected error in /extract-embedding")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error: {exc}",
        )
    return response
