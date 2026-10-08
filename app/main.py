"""FastAPI application entry point.

Run locally with:
    uvicorn app.main:app --reload

Key ideas:
- `create_app()` is a *factory*. Building the app inside a function (instead
  of at import time) makes it easy to create differently-configured instances
  in tests, and avoids import-order surprises.
- `lifespan` is an async context manager that runs start-up and shutdown code.
  Phase 2+ will use it to open the vector store and the MCP connection once,
  rather than once per request.
- The `/api/config/status` route tells you at a glance whether `.env` loaded.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import router as api_router
from app.config import get_settings
from app.logging_config import (
    configure_logging,
    get_logger,
    get_request_id,
    new_request_id,
    set_request_id,
)

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start-up and shutdown hooks."""
    settings = get_settings()
    logger.info(
        "Starting %s v%s (env=%s)", settings.app_name, __version__, settings.app_env
    )

    # Non-fatal warnings so development is not blocked by missing credentials.
    if missing := settings.missing_llm_settings():
        logger.warning(
            "Missing LLM configuration %s - RAG/agent phases will not work yet.",
            missing,
        )
    if missing := settings.missing_oracle_settings():
        logger.warning(
            "Missing Oracle configuration %s - MCP Oracle tools will not work yet.",
            missing,
        )

    settings.vector_db_path.mkdir(parents=True, exist_ok=True)
    settings.documents_path.mkdir(parents=True, exist_ok=True)

    yield  # ---- application runs here ----

    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()
    configure_logging(
        level=settings.log_level,
        json_output=settings.is_production,
    )

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "Enterprise Knowledge & Oracle Data Assistant - "
            "RAG + Oracle (MCP) + LLM, orchestrated with LangGraph."
        ),
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Middleware: attach a request id and log how long each request took.
    # A middleware wraps every request; here we use it purely for
    # observability, which is what the logging requirements ask for.
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def request_context_middleware(
        request: Request, call_next
    ):  # type: ignore[no-untyped-def]
        request_id = new_request_id()
        set_request_id(request_id)
        started = time.perf_counter()

        response = await call_next(request)

        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "%s %s -> %s (%.1f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        response.headers["X-Request-ID"] = request_id
        return response

    # ------------------------------------------------------------------
    # Global error handling: turn unexpected exceptions into a friendly,
    # non-leaking JSON response while logging the full detail server-side.
    # ------------------------------------------------------------------
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        # `get_request_id()` reflects whichever request is currently in this
        # task's context - async-safe, unlike a module-level variable.
        return JSONResponse(
            status_code=500,
            content={
                "detail": (
                    "An unexpected error occurred. "
                    "Please try again or contact support with the request id."
                ),
                "request_id": get_request_id(),
            },
        )

    app.include_router(api_router)

    @app.get("/", tags=["root"], summary="Root endpoint")
    async def root() -> dict[str, str]:
        """Small landing response so hitting `/` is not a 404."""
        return {
            "name": settings.app_name,
            "version": __version__,
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


# Uvicorn looks for a module-level `app` by default.
app = create_app()
