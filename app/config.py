"""Application configuration.

This module is the SINGLE place where environment variables are read.
Every other module imports `get_settings()` instead of touching `os.environ`
directly. That keeps configuration centralised, validated, and testable.

Concepts used here:
- `pydantic-settings` reads values from environment variables and/or a `.env`
  file, validates their types, and gives clear errors when something is wrong.
- `@lru_cache` makes `get_settings()` return the same object every time,
  so we parse the environment once per process instead of on every call.
- Secret values are wrapped in `SecretStr`, which prevents them from being
  printed in logs or tracebacks (they show as `**********`).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# `__file__` is .../enterprise-ai-assistant/app/config.py
# parents[0] -> app/ , parents[1] -> enterprise-ai-assistant/
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """All runtime configuration for the application.

    Values are read (in this priority order):
      1. Real environment variables (highest priority)
      2. The `.env` file at the project root
      3. The defaults defined below
    """

    # `env_file` points at the project-root `.env`.
    # `extra="ignore"` means unrelated variables in the environment (there are
    # many on a normal machine) do not cause validation errors.
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------
    app_name: str = "Enterprise Knowledge & Oracle Data Assistant"
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)

    # ------------------------------------------------------------------
    # LLM / Embeddings (OpenAI)
    # ------------------------------------------------------------------
    # Required: the app cannot start without it. `SecretStr` keeps the value
    # out of logs. `Field(...)` with `...` means "required".
    openai_api_key: SecretStr = Field(default=SecretStr(""))
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_request_timeout_seconds: int = Field(default=60, ge=1)

    # ------------------------------------------------------------------
    # Oracle Database (used ONLY inside the MCP server)
    # ------------------------------------------------------------------
    oracle_user: str = ""
    oracle_password: SecretStr = Field(default=SecretStr(""))
    oracle_dsn: str = ""
    oracle_schema: str = ""

    # Safety limits enforced by the MCP server.
    oracle_query_timeout_seconds: int = Field(default=30, ge=1, le=300)
    oracle_max_rows: int = Field(default=200, ge=1, le=10_000)

    # ------------------------------------------------------------------
    # Vector store (local, for development)
    # ------------------------------------------------------------------
    # Chroma is the default vector database because it runs entirely locally
    # with no server, which is ideal for development and learning.
    vector_db_path: Path = PROJECT_ROOT / "data" / "vectorstore"
    rag_collection_name: str = "enterprise_documents"
    rag_top_k: int = Field(default=5, ge=1, le=50)
    rag_chunk_size: int = Field(default=800, ge=100)
    rag_chunk_overlap: int = Field(default=150, ge=0)

    # ------------------------------------------------------------------
    # MCP server
    # ------------------------------------------------------------------
    # The MCP server can be launched two ways. During development we use
    # stdio, which simply starts `mcp_server/server.py` as a child process.
    mcp_transport: Literal["stdio", "streamable-http"] = "stdio"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = Field(default=8765, ge=1, le=65535)

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------
    documents_path: Path = PROJECT_ROOT / "documents"

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator("vector_db_path", "documents_path", mode="before")
    @classmethod
    def _expand_path(cls, value: str | Path) -> Path:
        """Allow `~` and relative paths in `.env` by resolving them.

        `mode="before"` runs this before Pydantic tries to coerce the type,
        so we receive the raw string from the environment.
        """
        return Path(str(value)).expanduser().resolve()

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    @property
    def openai_api_key_value(self) -> str:
        """Return the raw OpenAI key (callers should avoid logging it)."""
        return self.openai_api_key.get_secret_value()

    @property
    def oracle_password_value(self) -> str:
        """Return the raw Oracle password (callers should avoid logging it)."""
        return self.oracle_password.get_secret_value()

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    def missing_oracle_settings(self) -> list[str]:
        """Names of Oracle settings that are still blank.

        Phase 1 does not connect to Oracle, so blank values are allowed.
        Later phases use this to report a clear, non-crashing warning.
        """
        required = {
            "ORACLE_USER": self.oracle_user,
            "ORACLE_PASSWORD": self.oracle_password_value,
            "ORACLE_DSN": self.oracle_dsn,
        }
        return [name for name, value in required.items() if not value]

    def missing_llm_settings(self) -> list[str]:
        """Names of LLM settings that are still blank."""
        if not self.openai_api_key_value:
            return ["OPENAI_API_KEY"]
        return []


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide `Settings` instance (cached).

    Import and call this anywhere you need configuration::

        from app.config import get_settings

        settings = get_settings()
        print(settings.llm_model)
    """
    return Settings()
