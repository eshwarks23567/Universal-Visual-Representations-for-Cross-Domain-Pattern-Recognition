"""
FastAPI application entry point.

Run with:
    uvicorn backend.app.main:app --reload --port 8000

Or via the helper script:
    python -m backend.app.main
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api import inference_routes
from backend.app.api.inference import get_inference_engine
from backend.app.api.routes import embeddings, metrics, pipeline, predict
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging, get_logger
from backend.app.models.loader import ModelRegistry
from backend.app.schemas.responses import HealthResponse

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
configure_logging("DEBUG" if get_settings().debug else "INFO")
log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup / shutdown hooks."""
    settings = get_settings()
    log.info("Starting Universal Visual Representations API")
    log.info("  Project root : %s", settings.project_root)
    log.info("  Artifacts    : %s", settings.artifacts_dir)
    log.info("  GPU available: %s", torch.cuda.is_available())

    # Warm up model registry (pre-load default encoder if checkpoint exists)
    registry = ModelRegistry.get(settings)
    ckpt = settings.artifacts_dir / "checkpoints" / "week2_simclr_encoder.pt"
    if ckpt.exists():
        log.info("Pre-loading SimCLR encoder from %s", ckpt)
        registry.get_encoder("simclr")

    # Warm the multi-domain inference engine up front so the first test request
    # does not absorb the expensive model/probe/reference-bank initialization.
    try:
        log.info("Pre-loading multi-domain inference engine")
        get_inference_engine()
    except Exception as exc:  # pragma: no cover - startup safety fallback
        log.warning("Inference engine warmup failed: %s", exc)

    yield

    log.info("Shutting down — releasing model cache")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Universal Visual Representations API",
        description=(
            "Production-grade + research-friendly ML backend for multi-domain "
            "self-supervised learning (SimCLR, DINO) across STL10, EuroSAT, "
            "NIH X-ray, and MVTec."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS — permissive for development; tighten in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount routers under /api/v1
    PREFIX = "/api/v1"
    app.include_router(embeddings.router, prefix=PREFIX)
    app.include_router(predict.router, prefix=PREFIX)
    app.include_router(pipeline.router, prefix=PREFIX)
    app.include_router(metrics.router, prefix=PREFIX)
    app.include_router(inference_routes.router, prefix=PREFIX)

    # Health check
    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health() -> HealthResponse:
        registry = ModelRegistry.get()
        return HealthResponse(
            status="ok",
            gpu_available=torch.cuda.is_available(),
            loaded_models=registry.loaded_models,
        )

    return app


app = create_app()


# ---------------------------------------------------------------------------
# Dev runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "backend.app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level="debug" if settings.debug else "info",
    )
