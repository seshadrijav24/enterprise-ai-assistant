"""Shared Pydantic schemas (data contracts) for the application.

These models are the agreed vocabulary between components. Defining them
early means the RAG layer, the MCP layer, the agent, and the API all agree
on the shape of the data long before they are wired together.

Why Pydantic?
- It validates data at runtime, so a malformed LLM response or a bad API
  payload fails loudly with a clear message instead of silently.
- It gives us type hints and IDE autocompletion for free.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ===========================================================================
# Enums
# ===========================================================================
class QuestionType(str, Enum):
    """How a user question should be routed through the agent.

    Inheriting from `str` means the value serialises as a plain string
    (useful for JSON, logs, and LLM prompts).
    """

    RAG_ONLY = "rag_only"          # answer from enterprise documents
    ORACLE_ONLY = "oracle_only"    # answer from the Oracle database
    RAG_AND_ORACLE = "both"        # needs documents AND database
    GENERAL = "general"            # general world knowledge, no tools


class SourceType(str, Enum):
    """Where a piece of evidence came from."""

    DOCUMENT = "document"
    ORACLE = "oracle"
    GENERAL_KNOWLEDGE = "general_knowledge"


# ===========================================================================
# Documents & RAG
# ===========================================================================
class DocumentMetadata(BaseModel):
    """Metadata attached to every ingested file.

    This is what makes retrieval explainable: instead of returning anonymous
    text, we can say *which* document, on *which* page, from *which* department.
    """

    document_name: str
    document_type: str = Field(
        default="txt",
        description="pdf | docx | txt | md",
    )
    page_number: int | None = Field(
        default=None,
        description="1-based page number when the format has pages.",
    )
    department: str = Field(default="general")
    source: str = Field(description="Absolute or relative path of the file.")
    created_date: date | None = None


class DocumentChunk(BaseModel):
    """A single retrievable piece of a document.

    A long document is split into many chunks. Each chunk keeps its parent
    metadata so we can cite it precisely.
    """

    chunk_id: str = Field(description="Stable unique id for the chunk.")
    text: str = Field(description="The chunk text that gets embedded.")
    metadata: DocumentMetadata


class RetrievedChunk(BaseModel):
    """A chunk returned by vector search, with its relevance score."""

    chunk: DocumentChunk
    score: float = Field(
        description="Similarity/relevance score; higher means more relevant."
    )


# ===========================================================================
# Oracle / MCP
# ===========================================================================
class OracleColumn(BaseModel):
    """A single column in an Oracle table."""

    name: str
    data_type: str
    nullable: bool = True
    is_primary_key: bool = False


class OracleTableMetadata(BaseModel):
    """Metadata describing one Oracle table."""

    schema_name: str = Field(alias="schema")
    table_name: str
    columns: list[OracleColumn] = Field(default_factory=list)
    primary_keys: list[str] = Field(default_factory=list)
    relationships: list[str] = Field(
        default_factory=list,
        description="Human-readable foreign key relationships, e.g. "
        "'employee.department_id -> department.id'.",
    )

    model_config = {"populate_by_name": True}


class OracleQueryResult(BaseModel):
    """Result of a read-only SQL query executed via MCP."""

    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = Field(
        default=False,
        description="True when more rows existed than the configured maximum.",
    )
    execution_time_ms: float = Field(default=0.0)
    sql: str = ""


class McpToolCall(BaseModel):
    """A record of one MCP tool invocation, for logging and citation."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool = True
    error: str | None = None
    duration_ms: float = 0.0


# ===========================================================================
# Agent
# ===========================================================================
class SourceCitation(BaseModel):
    """A single source shown to the user with the answer."""

    source_type: SourceType
    title: str = Field(description="Document name or Oracle table/query label.")
    detail: str = Field(default="", description="Page, path, or SQL snippet.")
    snippet: str = Field(default="", description="The exact supporting text.")


class AgentResponse(BaseModel):
    """The final answer returned by the agent to the API/UI."""

    request_id: str
    question: str
    answer: str
    question_type: QuestionType
    citations: list[SourceCitation] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    warnings: list[str] = Field(default_factory=list)


# ===========================================================================
# API request / response bodies
# ===========================================================================
class AskRequest(BaseModel):
    """Body of `POST /api/ask`."""

    question: str = Field(min_length=1, max_length=4000)


class HealthResponse(BaseModel):
    """Body of `GET /api/health`."""

    status: str = "ok"
    app_name: str
    version: str
    environment: str
