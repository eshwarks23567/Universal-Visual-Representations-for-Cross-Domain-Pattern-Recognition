"""
Metrics Service
===============
Reads structured JSON artifacts from the ArtifactStore and returns them
in the MetricsResponse schema.  Does not perform any ML computation.
"""
from __future__ import annotations

from typing import Optional

from backend.app.core.logging import get_logger
from backend.app.schemas.responses import JobStatus, MetricsResponse
from backend.app.utils.artifact_store import ArtifactStore

log = get_logger(__name__)


class MetricsService:
    """Retrieve job metrics and artifact paths for a given job_id."""

    def __init__(self, store: Optional[ArtifactStore] = None) -> None:
        self._store = store or ArtifactStore()

    def get(self, job_id: str) -> MetricsResponse:
        try:
            data = self._store.read_job(job_id)
        except FileNotFoundError:
            return MetricsResponse(
                job_id=job_id,
                pipeline="unknown",
                status=JobStatus.FAILED,
                error=f"Job '{job_id}' not found.",
            )

        return MetricsResponse(
            job_id=job_id,
            pipeline=data.get("pipeline", "unknown"),
            status=JobStatus(data.get("status", "pending")),
            progress=float(data.get("progress", 0.0)),
            metrics=data.get("metrics", {}),
            artifacts=data.get("artifacts", {}),
            error=data.get("error"),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
        )
