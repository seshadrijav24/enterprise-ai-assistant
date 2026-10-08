"""Structured logging setup.

Requirements this module satisfies:
- every log line carries a request id, so one user question can be traced
  through routing -> retrieval -> MCP calls -> LLM -> answer;
- secrets (passwords, API keys) are never written to disk;
- output is machine-readable (JSON in production, colourless in development).

How it works:
- A `contextvars.ContextVar` holds the current request id. Context variables
  are async-safe: concurrent requests each see their own value, unlike a
  global variable.
- A custom `logging.Filter` injects that request id into every record.
- A custom `logging.Formatter` redacts anything that looks like a credential.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import uuid
from contextvars import ContextVar

# ---------------------------------------------------------------------------
# Request-scoped context
# ---------------------------------------------------------------------------
_request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


def new_request_id() -> str:
    """Generate a short, human-readable request id."""
    return uuid.uuid4().hex[:12]


def set_request_id(request_id: str) -> None:
    """Bind a request id to the current async task / call stack."""
    _request_id_var.set(request_id)


def get_request_id() -> str:
    """Return the request id bound to the current task."""
    return _request_id_var.get()


# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------
# Patterns that must never reach a log file. Applied to the formatted message.
_REDACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # key=value style secrets
    (
        re.compile(r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key)\s*[=:]\s*\S+"),
        r"\1=***REDACTED***",
    ),
    # OpenAI style keys (sk-...)
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{10,}\b"), "***REDACTED_OPENAI_KEY***"),
    # Oracle style user/password@dsn connect strings
    (
        re.compile(r"(?i)\b[a-z0-9_]+/[^@\s]+@[a-z0-9_.:\-]+"),
        "***REDACTED_CONNECTION_STRING***",
    ),
]


def redact(text: str) -> str:
    """Remove anything that looks like a credential from `text`."""
    for pattern, replacement in _REDACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


# ---------------------------------------------------------------------------
# Filters and formatters
# ---------------------------------------------------------------------------
class RequestIdFilter(logging.Filter):
    """Attach the current request id to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id()
        return True


class RedactingFormatter(logging.Formatter):
    """Plain-text formatter that redacts secrets."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


class JsonFormatter(logging.Formatter):
    """JSON formatter, ideal for production log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return redact(json.dumps(payload, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Public setup function
# ---------------------------------------------------------------------------
def configure_logging(level: str = "INFO", *, json_output: bool = False) -> None:
    """Configure root logging once, at application start-up.

    Args:
        level: One of DEBUG/INFO/WARNING/ERROR/CRITICAL.
        json_output: Emit JSON lines (production) instead of human text.
    """
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.addFilter(RequestIdFilter())

    if json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            RedactingFormatter(
                fmt="%(asctime)s | %(levelname)-8s | req=%(request_id)s | "
                "%(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )

    root = logging.getLogger()
    # Remove handlers added by earlier calls (important for tests/uvicorn reload).
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level.upper())

    # These libraries are noisy at INFO/DEBUG level.
    for noisy in ("httpx", "httpcore", "openai", "chromadb", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger. Usage: `logger = get_logger(__name__)`."""
    return logging.getLogger(name)
