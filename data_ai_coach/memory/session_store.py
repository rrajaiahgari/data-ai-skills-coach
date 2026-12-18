"""Factories for persistent ADK SessionService and MemoryService backends."""

from __future__ import annotations

import os
from typing import Any

from google.adk.memory import InMemoryMemoryService
from google.adk.sessions import DatabaseSessionService, InMemorySessionService

from data_ai_coach.observability.logging_config import get_structured_logger

logger = get_structured_logger("memory.session_store")


def build_session_service(
    db_url: str | None = None,
    use_in_memory: bool | None = None,
) -> DatabaseSessionService | InMemorySessionService:
    """Returns persistent DatabaseSessionService (SQLite/Postgres) by default."""
    if use_in_memory is None:
        use_in_memory = os.getenv("USE_IN_MEMORY_SESSIONS", "false").lower() == "true"

    if use_in_memory:
        logger.info("Using InMemorySessionService (explicit override).")
        return InMemorySessionService()

    resolved_url = db_url or os.getenv(
        "SESSION_DB_URL",
        "sqlite+aiosqlite:///./data_ai_coach_sessions.db",
    )
    logger.info(
        "Initialized persistent DatabaseSessionService.",
        extra={"backend": resolved_url.split("://")[0]},
    )
    return DatabaseSessionService(db_url=resolved_url)


def build_memory_service() -> Any:
    """Returns VertexAiMemoryBankService when configured, falling back to InMemoryMemoryService."""
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    agent_engine_id = os.getenv("AGENT_ENGINE_ID")

    if project_id and agent_engine_id:  # pragma: no cover - requires Vertex AI Agent Engine
        try:
            from google.adk.memory import VertexAiMemoryBankService

            logger.info(
                "Initialized VertexAiMemoryBankService for cross-session long-term memory.",
                extra={"location": location},
            )
            return VertexAiMemoryBankService(
                project=project_id,
                location=location,
                agent_engine_id=agent_engine_id,
            )
        except Exception as exc:
            logger.warning(
                "VertexAiMemoryBankService unavailable; falling back to InMemoryMemoryService.",
                extra={"error_type": type(exc).__name__},
            )

    return InMemoryMemoryService()
