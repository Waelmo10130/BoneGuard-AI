"""FastAPI application factory and ASGI entrypoint for BoneGuard AI."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional, Union

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.pipeline import BoneGuardPipeline
from src.api.routes import router
from src.api.schemas import ErrorResponse
from src.utils.logging import configure_logging


def create_app(
    pipeline: Optional[BoneGuardPipeline] = None,
    models_dir: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    device: Optional[str] = None,
) -> FastAPI:
    """Create and configure the BoneGuard AI FastAPI application."""
    log_dir = Path(os.getenv("BONEGUARD_OUTPUTS_DIR", "outputs")) / "logs"
    logger = configure_logging(log_dir=log_dir, log_filename="api.log")

    resolved_pipeline = pipeline or BoneGuardPipeline(
        models_dir=models_dir,
        output_dir=output_dir,
        device=device,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logger.info("BoneGuard AI API starting on device=%s", resolved_pipeline.device)
        application.state.pipeline = resolved_pipeline
        yield
        logger.info("BoneGuard AI API shutting down.")

    application = FastAPI(
        title="BoneGuard AI",
        description=(
            "Modular multi-model diagnostic decision-support API for bone tumor "
            "radiographs (classification, lesion detection, tumor segmentation, and Grad-CAM). "
            "Research decision-support only — not a substitute for clinical diagnosis."
        ),
        version=BoneGuardPipeline.SERVICE_VERSION,
        lifespan=lifespan,
    )

    cors_raw = os.getenv("BONEGUARD_CORS_ORIGINS", "*")
    allow_origins = [origin.strip() for origin in cors_raw.split(",") if origin.strip()] or ["*"]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s: %s", request.method, request.url.path, exc)
        payload = ErrorResponse(
            status="error",
            error_code="internal_server_error",
            detail="An unexpected internal error occurred while processing the request.",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    application.state.pipeline = resolved_pipeline
    application.include_router(router)
    return application


app = create_app()
