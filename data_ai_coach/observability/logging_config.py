"""Structured JSON logging compatible with Google Cloud Logging and OpenTelemetry."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any

from data_ai_coach.observability.pii_redaction import redact_payload, redact_text

_STANDARD_LOG_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


def _current_trace_context() -> tuple[str | None, str | None]:
    """Extracts active OpenTelemetry trace_id and span_id if available."""
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        ctx = span.get_span_context()
        if ctx and ctx.is_valid:
            return f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"
    except Exception:
        return None, None
    return None, None


class StructuredJsonFormatter(logging.Formatter):
    """Formats every log record as PII-scrubbed JSON with trace correlation fields."""

    def format(self, record: logging.LogRecord) -> str:
        trace_id, span_id = _current_trace_context()
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }
        if trace_id:
            entry["trace_id"] = trace_id
            entry["span_id"] = span_id

        extra_fields = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STANDARD_LOG_ATTRS and not key.startswith("_")
        }
        if extra_fields:
            entry.update(redact_payload(extra_fields))

        if record.exc_info:
            entry["exception"] = redact_text(self.formatException(record.exc_info))

        return json.dumps(entry, default=str)


def configure_structured_logging(level: str | None = None) -> None:
    """Configures structured JSON logging once on the `data_ai_coach` logger hierarchy."""
    log_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    root_logger = logging.getLogger("data_ai_coach")
    root_logger.setLevel(log_level)
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredJsonFormatter())
        root_logger.addHandler(handler)
    root_logger.propagate = False


def get_structured_logger(name: str) -> logging.Logger:
    """Returns a child logger under the structured `data_ai_coach` namespace."""
    configure_structured_logging()
    return logging.getLogger(f"data_ai_coach.{name}")
