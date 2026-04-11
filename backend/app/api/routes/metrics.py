"""
GET /metrics/{job_id}
=====================
Retrieve the status, progress, and results of a pipeline job.
"""
from __future__ import annotations

from fastapi import APIRouter, Path

from backend.app.core.logging import get_logger
from backend.app.schemas.responses import MetricsResponse
from backend.app.services.metrics_service import MetricsService

log = get_logger(__name__)
router = APIRouter(prefix="/metrics", tags=["Metrics"])

_service = MetricsService()


@router.get(
    "/{job_id}",
    response_model=MetricsResponse,
    summary="Get pipeline job status and metrics",
)
async def get_metrics(
    job_id: str = Path(..., description="Job ID returned by POST /run-pipeline"),
) -> MetricsResponse:
    """
    Poll this endpoint after submitting an async pipeline run.

    Returns:
    - **status**: `pending` | `running` | `completed` | `failed`
    - **progress**: 0.0 – 1.0
    - **metrics**: training loss curve and any evaluation metrics
    - **artifacts**: name → file path for checkpoints, plots, etc.
    """
    return _service.get(job_id)
