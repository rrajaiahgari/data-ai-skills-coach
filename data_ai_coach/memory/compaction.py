"""Context compaction, prompt caching, and sliding-window token budgeting."""

from __future__ import annotations

from typing import Any

from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import EventsCompactionConfig
from google.genai import types

from data_ai_coach.observability.pii_redaction import redact_text


def build_events_compaction_config(
    compaction_interval: int = 4,
    overlap_size: int = 1,
) -> EventsCompactionConfig:
    """Returns native ADK EventsCompactionConfig to prevent long-session context rot."""
    return EventsCompactionConfig(
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
    )


def build_context_cache_config(
    min_tokens: int = 2048,
    ttl_seconds: int = 1800,
    cache_intervals: int = 10,
) -> ContextCacheConfig:
    """Returns native ADK ContextCacheConfig to cache static instructions and schemas."""
    return ContextCacheConfig(
        min_tokens=min_tokens,
        ttl_seconds=ttl_seconds,
        cache_intervals=cache_intervals,
    )


def estimate_content_tokens(contents: list[Any]) -> int:
    """Fast heuristic token estimator (~4 chars per token) for sliding-window budgeting."""
    total_chars = 0
    for content in contents:
        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = getattr(part, "text", None)
            if text:
                total_chars += len(text)
            elif getattr(part, "function_response", None):
                total_chars += len(str(part.function_response))
            elif getattr(part, "function_call", None):
                total_chars += len(str(part.function_call))
    return max(1, total_chars // 4) if total_chars else 0


def compact_llm_request_contents(
    contents: list[types.Content],
    max_token_budget: int = 6000,
    preserve_recent_turns: int = 4,
) -> list[types.Content]:
    """Compacts older conversation turns into a digest when exceeding token budget."""
    if len(contents) <= preserve_recent_turns:
        return contents
    if estimate_content_tokens(contents) <= max_token_budget:
        return contents

    older = contents[:-preserve_recent_turns]
    recent = contents[-preserve_recent_turns:]

    digest_lines: list[str] = []
    for item in older:
        role = getattr(item, "role", "user") or "user"
        parts = getattr(item, "parts", None) or []
        snippets: list[str] = []
        for part in parts:
            text = getattr(part, "text", None)
            if text:
                cleaned = redact_text(" ".join(text.split()))
                snippets.append(cleaned[:140])
        if snippets:
            digest_lines.append(f"- {role}: {' | '.join(snippets)}")

    summary_text = (
        "[Compacted Earlier Coaching Context]\n"
        + "\n".join(digest_lines[-10:])
        if digest_lines
        else "[Compacted Earlier Coaching Context]"
    )
    summary_content = types.Content(
        role="user",
        parts=[types.Part(text=summary_text)],
    )
    return [summary_content, *recent]
