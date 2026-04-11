"""
Pipeline Service
================
Manages pipeline job lifecycle:
  - Submit a job (sync or async background thread)
  - Track progress updates written to ArtifactStore
  - Return job status
"""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Type

from backend.app.core.logging import get_logger
from backend.app.pipelines.base import BasePipeline, PipelineResult
from backend.app.pipelines.simclr_pipeline import SimCLRPipeline
from backend.app.pipelines.dino_pipeline import DINOPipeline
from backend.app.schemas.requests import PipelineRunRequest
from backend.app.schemas.responses import JobStatus, PipelineRunResponse
from backend.app.utils.artifact_store import ArtifactStore

log = get_logger(__name__)

_PIPELINE_REGISTRY: Dict[str, Type[BasePipeline]] = {
    "simclr": SimCLRPipeline,
    "dino": DINOPipeline,
}


class PipelineService:
    """Submit and track pipeline jobs."""

    def __init__(self, store: Optional[ArtifactStore] = None) -> None:
        self._store = store or ArtifactStore()
        # In-memory progress map {job_id: float} — augments the JSON on-disk record
        self._progress: Dict[str, float] = {}
        self._lock = threading.Lock()

    # -- Submission ----------------------------------------------------------

    def submit(self, req: PipelineRunRequest) -> PipelineRunResponse:
        pipeline_cls = _PIPELINE_REGISTRY.get(req.pipeline)
        if pipeline_cls is None:
            # For script-wrapping pipelines not yet ported to classes,
            # run the corresponding weekly script as a subprocess.
            return self._submit_script_fallback(req)

        job_id = str(uuid.uuid4())
        config = req.config.model_dump(exclude_none=True)
        config.update(req.config.extra)

        self._store.record_job_start(job_id, req.pipeline)

        def _progress_cb(fraction: float, message: str) -> None:
            with self._lock:
                self._progress[job_id] = fraction
            self._store.update_job(job_id, progress=fraction, message=message)

        pipeline = pipeline_cls(config=config, progress_callback=_progress_cb)

        if req.async_run:
            thread = threading.Thread(
                target=self._run_pipeline,
                args=(job_id, pipeline),
                daemon=True,
                name=f"pipeline-{job_id[:8]}",
            )
            thread.start()
            return PipelineRunResponse(
                job_id=job_id,
                pipeline=req.pipeline,
                status=JobStatus.PENDING,
                message="Pipeline started in background.",
                async_run=True,
            )
        else:
            result = self._run_pipeline(job_id, pipeline)
            status = JobStatus.COMPLETED if result.success else JobStatus.FAILED
            return PipelineRunResponse(
                job_id=job_id,
                pipeline=req.pipeline,
                status=status,
                message=result.error or "Pipeline completed.",
                async_run=False,
            )

    # -- Status query --------------------------------------------------------

    def get_status(self, job_id: str) -> Dict[str, Any]:
        try:
            return self._store.read_job(job_id)
        except FileNotFoundError:
            return {"job_id": job_id, "status": "not_found", "error": "Job ID not found."}

    # -- Internals -----------------------------------------------------------

    def _run_pipeline(self, job_id: str, pipeline: BasePipeline) -> PipelineResult:
        self._store.update_job(job_id, status=JobStatus.RUNNING)
        try:
            result = pipeline.run()
        except Exception as exc:
            log.exception("Pipeline %s job %s crashed", pipeline.name, job_id)
            result = PipelineResult(success=False, error=str(exc))

        self._store.finish_job(
            job_id,
            metrics=result.metrics,
            artifacts=result.artifacts,
            error=result.error,
        )
        return result

    def _submit_script_fallback(self, req: PipelineRunRequest) -> PipelineRunResponse:
        """For pipelines not yet converted to classes — run the weekly script."""
        import subprocess
        script_map = {
            "evaluate_embeddings": "scripts/evaluate_embeddings.py",
            "cross_domain_transfer": "scripts/week4_cross_domain_transfer.py",
        }
        script_rel = script_map.get(req.pipeline)
        if script_rel is None:
            return PipelineRunResponse(
                job_id="N/A",
                pipeline=req.pipeline,
                status=JobStatus.FAILED,
                message=f"Unknown pipeline: {req.pipeline}",
                async_run=False,
            )

        job_id = str(uuid.uuid4())
        self._store.record_job_start(job_id, req.pipeline)

        from pathlib import Path
        script_path = Path(__file__).resolve().parents[3] / script_rel

        def _run() -> None:
            import sys
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                self._store.finish_job(job_id, metrics={}, artifacts={})
            else:
                self._store.finish_job(job_id, metrics={}, artifacts={},
                                       error=proc.stderr[-2000:])

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()

        return PipelineRunResponse(
            job_id=job_id,
            pipeline=req.pipeline,
            status=JobStatus.PENDING,
            message=f"Script-based pipeline '{req.pipeline}' started.",
            async_run=True,
        )
