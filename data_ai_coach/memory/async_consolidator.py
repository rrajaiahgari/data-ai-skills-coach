"""Non-blocking asynchronous background memory consolidation after agent turns."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from data_ai_coach.memory.knowledge_store import PersistentKnowledgeStore
from data_ai_coach.observability.logging_config import get_structured_logger
from data_ai_coach.observability.pii_redaction import redact_text
from data_ai_coach.schemas.models import (
    DataAiDomain,
    LearnerRole,
    LearnerSkillProfile,
    SkillLevel,
)

logger = get_structured_logger("memory.async_consolidator")

_DOMAIN_PATTERNS: dict[DataAiDomain, re.Pattern[str]] = {
    "conversational_analytics_nl2sql": re.compile(
        r"\b(nl2sql|text-to-sql|conversational analytics|bi\b|dashboard|sql generation)\b",
        re.I,
    ),
    "rag_vector_search": re.compile(
        r"\b(rag|vector search|embedding|hybrid search|chunking)\b",
        re.I,
    ),
    "semantic_layers_knowledge_graphs": re.compile(
        r"\b(semantic layer|knowledge graph|data catalog|lookml|ontology|lineage|glossary)\b",
        re.I,
    ),
    "data_engineering_ai_pipelines": re.compile(
        r"\b(etl|elt|data pipeline|data quality|anomaly|unstructured extraction)\b",
        re.I,
    ),
    "data_agents_adk": re.compile(
        r"\b(adk|agent|multi-agent|tool calling|hitl|orchestration)\b",
        re.I,
    ),
    "mlops_evals_governance": re.compile(
        r"\b(eval|evaluation|guardrail|pii|dlp|governance|mlops|observability)\b",
        re.I,
    ),
}

_LEVEL_PATTERNS: list[tuple[SkillLevel, re.Pattern[str]]] = [
    ("advanced", re.compile(r"\b(advanced|architect|staff|principal|production scale)\b", re.I)),
    ("beginner", re.compile(r"\b(beginner|new to ai|just starting|fundamentals|intro)\b", re.I)),
    ("intermediate", re.compile(r"\b(intermediate|hands-on|practitioner)\b", re.I)),
]

_ROLE_PATTERNS: list[tuple[LearnerRole, re.Pattern[str]]] = [
    ("cloud_data_consultant", re.compile(r"\b(data consultant|cloud consultant|pso|advisory)\b", re.I)),
    ("analytics_engineer", re.compile(r"\b(analytics engineer|dbt)\b", re.I)),
    ("data_engineer", re.compile(r"\b(data engineer|pipeline engineer)\b", re.I)),
    ("bi_developer", re.compile(r"\b(bi developer|looker|tableau|power bi)\b", re.I)),
    ("data_scientist", re.compile(r"\b(data scientist|ml engineer)\b", re.I)),
    ("data_analyst", re.compile(r"\b(data analyst|business analyst)\b", re.I)),
]

_HOURS_RE = re.compile(r"\b(\d{1,2})\s*(?:hours?|hrs?)\s*(?:per|a|/)\s*week\b", re.I)


def extract_learning_signals(transcript: str) -> dict[str, Any]:
    """Deterministically extracts PII-free learning goals and progress from turn text."""
    scrubbed = redact_text(transcript)
    signals: dict[str, Any] = {}

    domains = [d for d, pat in _DOMAIN_PATTERNS.items() if pat.search(scrubbed)]
    if domains:
        signals["focus_domains"] = domains

    for level, pat in _LEVEL_PATTERNS:
        if pat.search(scrubbed):
            signals["current_level"] = level
            break

    for role, pat in _ROLE_PATTERNS:
        if pat.search(scrubbed):
            signals["role"] = role
            break

    hours_match = _HOURS_RE.search(scrubbed)
    if hours_match:
        parsed_hours = int(hours_match.group(1))
        if 1 <= parsed_hours <= 30:
            signals["weekly_hours"] = parsed_hours

    return signals


class AsyncMemoryConsolidator:
    """Schedules non-blocking background memory consolidation tasks after agent turns."""

    def __init__(
        self,
        knowledge_store: PersistentKnowledgeStore,
        memory_service: Any | None = None,
    ) -> None:
        self.knowledge_store = knowledge_store
        self.memory_service = memory_service
        self._pending_tasks: set[asyncio.Task[Any]] = set()

    def schedule_consolidation(
        self,
        learner_id: str,
        session_id: str,
        transcript_text: str,
        session_obj: Any | None = None,
    ) -> asyncio.Task[Any] | None:
        """Fires a background asyncio task so user response latency is unaffected."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        task = loop.create_task(
            self._consolidate(
                learner_id=learner_id,
                session_id=session_id,
                transcript_text=transcript_text,
                session_obj=session_obj,
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def flush(self) -> None:
        """Awaits any in-flight background memory consolidation tasks (used in tests/shutdown)."""
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)

    async def _consolidate(
        self,
        learner_id: str,
        session_id: str,
        transcript_text: str,
        session_obj: Any | None = None,
    ) -> None:
        try:
            signals = extract_learning_signals(transcript_text)
            if signals:
                existing = self.knowledge_store.get_learner_profile(learner_id) or {}
                merged_domains = list(
                    dict.fromkeys(
                        existing.get("focus_domains", []) + signals.get("focus_domains", [])
                    )
                ) or ["conversational_analytics_nl2sql", "data_agents_adk"]

                profile = LearnerSkillProfile(
                    learner_id=learner_id,
                    display_name=existing.get("display_name", "Data Practitioner"),
                    role=signals.get("role", existing.get("role", "cloud_data_consultant")),
                    current_level=signals.get(
                        "current_level", existing.get("current_level", "intermediate")
                    ),
                    weekly_hours=signals.get("weekly_hours", existing.get("weekly_hours", 5)),
                    focus_domains=merged_domains,
                    completed_topics=existing.get("completed_topics", []),
                    preferred_stack=existing.get("preferred_stack", "python, sql"),
                )
                self.knowledge_store.upsert_learner_profile(profile)
                self.knowledge_store.append_episodic_memory(
                    learner_id=learner_id,
                    session_id=session_id,
                    summary=f"Consolidated Data & AI learning signals: {signals}",
                )

            if self.memory_service is not None and session_obj is not None:
                add_fn = getattr(self.memory_service, "add_session_to_memory", None)
                if callable(add_fn):
                    await add_fn(session_obj)

            logger.info(
                "Async background memory consolidation finished.",
                extra={
                    "learner_id": learner_id,
                    "session_id": session_id,
                    "signals_extracted": sorted(signals.keys()),
                },
            )
        except Exception as exc:  # pragma: no cover - defensive background guard
            logger.error(
                "Background memory consolidation failed.",
                extra={"learner_id": learner_id, "error_type": type(exc).__name__},
            )
