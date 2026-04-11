"""
POST /run-pipeline
==================
Submit a training or evaluation pipeline run.

Supported pipelines:
  - simclr              → SimCLRPipeline (full training loop)
  - dino                → DINOPipeline   (full training loop)
  - evaluate_embeddings → script wrapper (week2_evaluate_embeddings.py)
  - cross_domain_transfer → script wrapper (week4_cross_domain_transfer.py)

Returns immediately with a job_id when async_run=true (default).
Poll GET /metrics/{job_id} to track progress.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from backend.app.core.logging import get_logger
from backend.app.schemas.requests import PipelineRunRequest
from backend.app.schemas.responses import PipelineRunResponse
from backend.app.services.pipeline_service import PipelineService

log = get_logger(__name__)
router = APIRouter(prefix="/run-pipeline", tags=["Pipelines"])

_service = PipelineService()


@router.post(
    "",
    response_model=PipelineRunResponse,
    summary="Launch a training or evaluation pipeline",
    responses={
        400: {"description": "Invalid pipeline name or config"},
    },
)
async def run_pipeline(req: PipelineRunRequest) -> PipelineRunResponse:
    """
    Trigger a named pipeline run.

    **async_run=true** (default): returns a `job_id` immediately; the pipeline
    runs in a background thread.  Track progress via `GET /metrics/{job_id}`.

    **async_run=false**: blocks until completion (suitable for short jobs or
    debugging).

    Config overrides:
    ```json
    {
      "pipeline": "simclr",
      "config": { "epochs": 5, "batch_size": 64, "lr": 1e-4 }
    }
    ```
    """
    try:
        response = _service.submit(req)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        log.exception("Error submitting pipeline %s", req.pipeline)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start pipeline: {exc}",
        )
    return response
