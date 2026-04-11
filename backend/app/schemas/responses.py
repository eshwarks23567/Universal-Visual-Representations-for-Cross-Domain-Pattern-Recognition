"""Pydantic v2 response schemas for all API endpoints."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class PredictResponse(BaseModel):
    model_name: str
    encoder_name: str
    domain: Optional[str]
    # Embedding-space nearest-domain probabilities (softmax over centroid distances)
    domain_scores: Dict[str, float] = Field(
        default_factory=dict,
        description="Softmax similarity scores per domain.",
    )
    embedding_dim: int
    processing_time_ms: float


class EmbeddingResponse(BaseModel):
    model_name: str
    encoder_name: str
    embedding: List[float] = Field(..., description="Feature vector.")
    embedding_dim: int
    normalized: bool
    checkpoint_used: str
    processing_time_ms: float


class PipelineRunResponse(BaseModel):
    job_id: str
    pipeline: str
    status: JobStatus
    message: str
    async_run: bool


class MetricsResponse(BaseModel):
    job_id: str
    pipeline: str
    status: JobStatus
    progress: float = Field(0.0, ge=0.0, le=1.0, description="0.0 – 1.0")
    metrics: Dict[str, Any] = Field(default_factory=dict)
    artifacts: Dict[str, str] = Field(
        default_factory=dict,
        description="Artifact name → file path.",
    )
    error: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "0.1.0"
    gpu_available: bool = False
    loaded_models: List[str] = Field(default_factory=list)
