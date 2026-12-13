"""FastAPI application factory and shared exception handling."""

import logging
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from childhandwritingai.api.routes import (
    annotations,
    assessments,
    documents,
    evaluation,
    health,
    images,
    ocr,
    preprocessing,
    quality,
    references,
    segmentation,
    single_assessment,
)
from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError
from childhandwritingai.core.logging_config import configure_logging

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info("Starting %s", settings.app_name)
        yield
        logger.info("Shutting down %s", settings.app_name)

    application = FastAPI(title=settings.app_name, lifespan=lifespan)
    application.include_router(health.router)
    application.include_router(assessments.router)
    application.include_router(documents.router)
    application.include_router(references.router)
    application.include_router(images.router)
    application.include_router(annotations.router)
    application.include_router(evaluation.router)
    application.include_router(quality.router)
    application.include_router(preprocessing.router)
    application.include_router(segmentation.router)
    application.include_router(ocr.router)
    application.include_router(ocr.history_router)
    application.include_router(single_assessment.router)
    application.add_exception_handler(ApplicationError, _handle_application_error)

    web_dir = settings.resolve_path(settings.web_dir)
    if web_dir.is_dir():
        application.mount("/ui", StaticFiles(directory=web_dir, html=True), name="ui")

    return application


async def _handle_application_error(
    request: Request, exception: ApplicationError
) -> JSONResponse:
    """Log an expected application error and return a consistent response."""
    logger.warning(
        "Application error for %s %s: %s",
        request.method,
        request.url.path,
        exception,
    )
    return JSONResponse(
        status_code=exception.status_code,
        content={"detail": str(exception)},
    )

