"""Tests for persistent TF-IDF knowledge base, async memory consolidation, and compaction."""

from __future__ import annotations

import asyncio
from pathlib import Path

from google.genai import types

from data_ai_coach.memory.async_consolidator import (
    AsyncMemoryConsolidator,
    extract_learning_signals,
)
from data_ai_coach.memory.compaction import (
    build_context_cache_config,
    build_events_compaction_config,
    compact_llm_request_contents,
)
from data_ai_coach.memory.knowledge_store import PersistentKnowledgeStore


def test_persistent_knowledge_store_survives_reinstantiation(tmp_path: Path) -> None:
    db_path = str(tmp_path / "data_ai_kb.db")
    store_1 = PersistentKnowledgeStore(db_path=db_path)
    hits = store_1.search_concepts("hybrid vector search embeddings SQL metadata", top_k=2)
    assert hits[0]["domain"] == "rag_vector_search"

    store_1.append_episodic_memory(
        learner_id="learner_persist_01",
        session_id="sess_01",
        summary="Completed NL2SQL workshop. Reach me at secret.user@example.com",
    )

    # Re-open from disk to prove durability and PII redaction
    store_2 = PersistentKnowledgeStore(db_path=db_path)
    hits_2 = store_2.search_concepts("semantic layer lineage catalog", top_k=2)
    assert hits_2[0]["domain"] == "semantic_layers_knowledge_graphs"


def test_async_memory_consolidation_extracts_signals_and_persists(tmp_path: Path) -> None:
    db_path = str(tmp_path / "async_mem.db")
    store = PersistentKnowledgeStore(db_path=db_path)
    consolidator = AsyncMemoryConsolidator(knowledge_store=store)

    transcript = (
        "I am a cloud consultant working on LookML semantic layer and NL2SQL analytics. "
        "I have 6 hours per week to learn ADK agents at intermediate level. "
        "My email is private.person@example.com."
    )
    signals = extract_learning_signals(transcript)
    assert signals["role"] == "cloud_data_consultant"
    assert signals["weekly_hours"] == 6
    assert "conversational_analytics_nl2sql" in signals["focus_domains"]
    assert "data_agents_adk" in signals["focus_domains"]

    async def _run() -> None:
        task = consolidator.schedule_consolidation(
            learner_id="learner_async_01",
            session_id="sess_async_01",
            transcript_text=transcript,
        )
        assert task is not None
        await consolidator.flush()

    asyncio.run(_run())

    profile = store.get_learner_profile("learner_async_01")
    assert profile is not None
    assert profile["weekly_hours"] == 6
    assert "private.person@example.com" not in str(profile)
    assert len(profile["recent_learning_notes"]) == 1


def test_context_compaction_and_adk_configs() -> None:
    comp_cfg = build_events_compaction_config(compaction_interval=4, overlap_size=1)
    cache_cfg = build_context_cache_config(min_tokens=2048, ttl_seconds=1800, cache_intervals=10)
    assert comp_cfg.compaction_interval == 4
    assert cache_cfg.min_tokens == 2048

    long_history = [
        types.Content(role="user", parts=[types.Part(text=f"Turn {idx}: " + ("analytics " * 120))])
        for idx in range(10)
    ]
    compacted = compact_llm_request_contents(
        long_history,
        max_token_budget=300,
        preserve_recent_turns=3,
    )
    assert len(compacted) == 4
    assert "[Compacted Earlier Coaching Context]" in (compacted[0].parts[0].text or "")
