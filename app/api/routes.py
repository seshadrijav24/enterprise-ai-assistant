"""HTTP routes.

Phase 1 exposes only diagnostic endpoints, so you can prove the project is
wired correctly before any AI code exists:

- `GET  /api/health`          liveness for humans, Streamlit, and Docker
- `GET  /api/config/status`   non-secret view of which settings are missing
- `POST /api/ask`             the real endpoint, stubbed until Phase 7

Every response is validated by a Pydantic model from `app.models.schemas`,
so the OpenAPI docs at `/docs` are accurate automatically.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app import __version__
from app.config import get_settings
from app.logging_config import get_logger, new_request_id, set_request_id
from app.models.schemas import (
    AgentResponse,
    AskRequest,
    HealthResponse,
    QuestionType,
    SourceType,
    SourceCitation,
)

router = APIRouter(prefix="/api", tags=["assistant"])
logger = get_logger(__name__)


@router.get("/health", response_model=HealthResponse, summary="Liveness check")
async def health() -> HealthResponse:
    """Return basic information proving the API is up."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=__version__,
        environment=settings.app_env,
    )


@router.get("/config/status", summary="Which settings are configured")
async def config_status() -> dict[str, object]:
    """Report missing configuration WITHOUT revealing any secret values.

    Useful during setup: it tells you whether `.env` is being read, and which
    pieces you still need to fill in. It only ever returns variable *names*.
    """
    settings = get_settings()
    return {
        "environment": settings.app_env,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "vector_db_path": str(settings.vector_db_path),
        "documents_path": str(settings.documents_path),
        "documents_path_exists": settings.documents_path.exists(),
        "missing_llm_settings": settings.missing_llm_settings(),
        "missing_oracle_settings": settings.missing_oracle_settings(),
    }


@router.post(
    "/ask",
    response_model=AgentResponse,
    summary="Ask a question (wired up in Phase 7)",
    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
    responses={503: {"description": "Agent pipeline not built yet."}},
)
async def ask(payload: AskRequest) -> AgentResponse:
    """Placeholder for the real question-answering endpoint.

    Phase 1 deliberately returns a clear 503 instead of a half-working
    answer, so you are never misled about what is implemented.
    """
    request_id = new_request_id()
    set_request_id(request_id)
    logger.info("Received /api/ask question=%r", payload.question[:120])

    # Raising before returning keeps the response model honest: this endpoint
    # is not yet functional.
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=(
            "The agent pipeline is not implemented yet. "
            "Complete Phase 2-7 to enable this endpoint."
        ),
    )
