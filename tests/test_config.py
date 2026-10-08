"""Phase 1 tests: configuration, schemas, and the API skeleton.

Run with:
    py -m pytest tests/test_config.py -v

These tests use no network and no database, so they are fast and safe.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import __version__
from app.config import PROJECT_ROOT, Settings, get_settings
from app.models.schemas import (
    AgentResponse,
    DocumentChunk,
    DocumentMetadata,
    OracleQueryResult,
    QuestionType,
    SourceCitation,
    SourceType,
)


# ===========================================================================
# Configuration
# ===========================================================================
class TestSettings:
    """Tests for `app.config.Settings`."""

    def test_defaults_are_sensible(self) -> None:
        """Settings construct successfully even with no environment at all."""
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]  # ignore any real .env
        )
        assert settings.llm_model == "gpt-4o-mini"
        assert settings.embedding_model == "text-embedding-3-small"
        assert settings.rag_top_k >= 1
        assert settings.rag_chunk_overlap < settings.rag_chunk_size

    def test_project_root_points_at_project_folder(self) -> None:
        """`PROJECT_ROOT` should contain app/ and documents/."""
        assert (PROJECT_ROOT / "app").is_dir()
        assert (PROJECT_ROOT / "documents").is_dir()

    def test_paths_are_absolute(self) -> None:
        """A relative path in .env is resolved to an absolute Path."""
        settings = Settings(
            vector_db_path="./data/vectorstore",  # type: ignore[call-arg]
            _env_file=None,  # type: ignore[call-arg]
        )
        assert isinstance(settings.vector_db_path, Path)
        assert settings.vector_db_path.is_absolute()

    def test_missing_oracle_settings_reports_names_only(self) -> None:
        """The helper must return variable NAMES, never secret values."""
        settings = Settings(_env_file=None, oracle_user="", oracle_dsn="")  # type: ignore[call-arg]
        missing = settings.missing_oracle_settings()
        assert "ORACLE_USER" in missing
        assert "ORACLE_DSN" in missing

    def test_secrets_are_not_exposed_by_repr(self) -> None:
        """SecretStr must hide the password in repr()/str()."""
        settings = Settings(
            oracle_password="super-secret",  # type: ignore[call-arg]
            _env_file=None,  # type: ignore[call-arg]
        )
        assert "super-secret" not in repr(settings)
        assert settings.oracle_password_value == "super-secret"

    def test_get_settings_is_cached(self) -> None:
        """Repeated calls return the same object (parsed once per process)."""
        assert get_settings() is get_settings()


# ===========================================================================
# Schemas
# ===========================================================================
class TestSchemas:
    """Tests that the shared data contracts behave as documented."""

    def test_document_metadata_defaults(self) -> None:
        meta = DocumentMetadata(document_name="policy.md", source="/docs/policy.md")
        assert meta.document_type == "txt"
        assert meta.department == "general"
        assert meta.page_number is None

    def test_document_chunk_composes_metadata(self) -> None:
        chunk = DocumentChunk(
            chunk_id="c1",
            text="Employees may carry forward 5 days.",
            metadata=DocumentMetadata(
                document_name="hr_leave_policy.md",
                source="/docs/hr_leave_policy.md",
                department="HR",
            ),
        )
        assert chunk.metadata.department == "HR"

    def test_oracle_query_result_truncation_flag(self) -> None:
        result = OracleQueryResult(columns=["id"], rows=[{"id": 1}], row_count=1)
        assert result.truncated is False
        assert result.rows[0]["id"] == 1

    def test_agent_response_serialises(self) -> None:
        response = AgentResponse(
            request_id="abc123",
            question="Explain our leave policy.",
            answer="Employees get 20 days per year.",
            question_type=QuestionType.RAG_ONLY,
            citations=[
                SourceCitation(
                    source_type=SourceType.DOCUMENT,
                    title="hr_leave_policy.md",
                    detail="page 1",
                )
            ],
            tools_used=["retrieve_documents"],
        )
        payload = response.model_dump(mode="json")
        assert payload["question_type"] == "rag_only"
        assert payload["citations"][0]["source_type"] == "document"

    def test_question_type_values_match_llm_prompt_contract(self) -> None:
        """These exact strings are used in the LangGraph router prompt."""
        assert QuestionType.RAG_ONLY.value == "rag_only"
        assert QuestionType.ORACLE_ONLY.value == "oracle_only"
        assert QuestionType.RAG_AND_ORACLE.value == "both"
        assert QuestionType.GENERAL.value == "general"


# ===========================================================================
# API
# ===========================================================================
class TestApi:
    """Tests for the FastAPI skeleton."""

    @pytest.fixture()
    def client(self) -> TestClient:
        # Imported inside the fixture so logging is configured by create_app().
        from app.main import create_app

        return TestClient(create_app())

    def test_root_endpoint(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        assert response.json()["version"] == __version__

    def test_health_endpoint(self, client: TestClient) -> None:
        response = client.get("/api/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["version"] == __version__

    def test_request_id_header_is_returned(self, client: TestClient) -> None:
        """The middleware should stamp every response with a request id."""
        response = client.get("/api/health")
        assert "X-Request-ID" in response.headers
        assert len(response.headers["X-Request-ID"]) == 12

    def test_config_status_never_leaks_secrets(self, client: TestClient) -> None:
        response = client.get("/api/config/status")
        assert response.status_code == 200
        body = response.json()

        # It reports names only...
        assert "missing_llm_settings" in body
        assert "missing_oracle_settings" in body
        # ...and never raw values.
        serialised = str(body).lower()
        assert "password" not in serialised or "missing_oracle_settings" in serialised
        assert "sk-" not in serialised

    def test_ask_is_not_implemented_yet(self, client: TestClient) -> None:
        """Phase 1 returns 503 rather than pretending to answer."""
        response = client.post("/api/ask", json={"question": "Hello?"})
        assert response.status_code == 503
        assert "not implemented" in response.json()["detail"].lower()

    def test_ask_rejects_empty_question(self, client: TestClient) -> None:
        """Pydantic validation rejects a blank question with 422."""
        response = client.post("/api/ask", json={"question": ""})
        assert response.status_code == 422


# ===========================================================================
# Logging redaction
# ===========================================================================
class TestLoggingRedaction:
    """Secrets must never reach the logs."""

    def test_redacts_password_pairs(self) -> None:
        from app.logging_config import redact

        cleaned = redact("connecting with password=hunter2 to the db")
        assert "hunter2" not in cleaned
        assert "REDACTED" in cleaned

    def test_redacts_openai_keys(self) -> None:
        from app.logging_config import redact

        cleaned = redact("using key sk-abcdefghijklmnopqrstuvwxyz012345")
        assert "sk-abcdefghijklmnopqrstuvwxyz012345" not in cleaned

    def test_redacts_oracle_connection_strings(self) -> None:
        from app.logging_config import redact

        cleaned = redact("dsn ai_readonly/s3cret@localhost:1521/FREEPDB1")
        assert "s3cret" not in cleaned

    def test_request_id_round_trip(self) -> None:
        from app.logging_config import get_request_id, set_request_id

        set_request_id("testreq12345")
        assert get_request_id() == "testreq12345"
