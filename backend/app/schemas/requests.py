"""Pydantic v2 request schemas for all API endpoints."""
from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """POST /predict — run a forward pass and return class probabilities."""

    image_b64: str = Field(..., description="Base64-encoded image (JPEG or PNG).")
    model_name: str = Field(
        "simclr",
        description="Which model to use: 'simclr' | 'dino'.",
    )
    encoder_name: Optional[str] = Field(
        None,
        description="Encoder backbone override (e.g. 'resnet50', 'vit_small_patch16_224').",
    )
    domain: Optional[str] = Field(
        None,
        description="Source domain hint (stl10 | eurosat | nih_chest_xray | mvtec_ad).",
    )


class EmbeddingRequest(BaseModel):
    """POST /extract-embedding — encode a single image into a feature vector."""

    image_b64: str = Field(..., description="Base64-encoded image (JPEG or PNG).")
    model_name: str = Field(
        "simclr",
        description="Which SSL model checkpoint to load: 'simclr' | 'dino'.",
    )
    encoder_name: Optional[str] = Field(
        None,
        description="Encoder backbone override.",
    )
    checkpoint_path: Optional[str] = Field(
        None,
        description="Explicit path to a .pt checkpoint file.  "
                    "Defaults to the latest artifact for model_name.",
    )
    normalize: bool = Field(True, description="L2-normalise the output embedding.")


class PipelineConfig(BaseModel):
    """Inline config overrides forwarded to the pipeline run."""

    batch_size: Optional[int] = Field(None, ge=1)
    epochs: Optional[int] = Field(None, ge=1)
    lr: Optional[float] = Field(None, gt=0)
    weight_decay: Optional[float] = Field(None, ge=0)
    encoder: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class PipelineRunRequest(BaseModel):
    """POST /run-pipeline — launch a training or evaluation pipeline."""

    pipeline: Literal["simclr", "dino", "evaluate_embeddings", "cross_domain_transfer"] = Field(
        ...,
        description="Which pipeline to run.",
    )
    config: PipelineConfig = Field(default_factory=PipelineConfig)
    async_run: bool = Field(
        True,
        description="If True, start in background and return a job_id immediately.",
    )

    @field_validator("pipeline")
    @classmethod
    def validate_pipeline(cls, v: str) -> str:
        allowed = {"simclr", "dino", "evaluate_embeddings", "cross_domain_transfer"}
        if v not in allowed:
            raise ValueError(f"pipeline must be one of {allowed}")
        return v
