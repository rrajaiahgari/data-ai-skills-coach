"""Unit tests for Data & AI tool schemas, guided recovery, loop escalation, and HITL gating."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest

from data_ai_coach.memory.knowledge_store import PersistentKnowledgeStore
from data_ai_coach.tools import coach_tools
from data_ai_coach.tools.coach_tools import (
    build_data_ai_next_steps_roadmap,
    commit_training_program_enrollment,
    fetch_data_ai_code_examples,
    fetch_data_ai_news_digest,
    retrieve_learner_skill_profile,
    save_learner_skill_profile,
    search_data_ai_concepts,
)
from data_ai_coach.tools.loop_tools import exit_roadmap_refinement_loop


class FakeToolContext:
    """Minimal ADK ToolContext test double supporting actions and HITL confirmation."""

    def __init__(self, confirmed: bool | None = None) -> None:
        self.actions = SimpleNamespace(escalate=False, skip_summarization=False)
        self.tool_confirmation = (
            None if confirmed is None else SimpleNamespace(confirmed=confirmed)
        )
        self.confirmation_calls: list[dict[str, Any]] = []

    def request_confirmation(self, *, hint: str, payload: dict[str, Any]) -> None:
        self.confirmation_calls.append({"hint": hint, "payload": payload})


def test_all_tools_have_rich_google_style_docstrings() -> None:
    tools = [
        search_data_ai_concepts,
        fetch_data_ai_code_examples,
        fetch_data_ai_news_digest,
        build_data_ai_next_steps_roadmap,
        retrieve_learner_skill_profile,
        save_learner_skill_profile,
        commit_training_program_enrollment,
        exit_roadmap_refinement_loop,
    ]
    for fn in tools:
        doc = inspect.getdoc(fn) or ""
        assert "Args:" in doc, f"{fn.__name__} missing Args docstring section"
        assert "Returns:" in doc, f"{fn.__name__} missing Returns docstring section"


def test_concept_search_covers_all_data_ai_domains(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    store = PersistentKnowledgeStore(db_path=str(tmp_path / "kb.db"))
    monkeypatch.setattr(coach_tools, "_KNOWLEDGE_STORE", store)

    for domain in (
        "conversational_analytics_nl2sql",
        "rag_vector_search",
        "semantic_layers_knowledge_graphs",
        "data_engineering_ai_pipelines",
        "data_agents_adk",
        "mlops_evals_governance",
    ):
        res = search_data_ai_concepts(
            topic_query="data architecture patterns and governance",
            domain_filter=domain,
            top_k=2,
        )
        assert res["status"] == "ok"
        assert len(res["matches"]) == 2
        assert all(hit["domain"] == domain for hit in res["matches"])


def test_code_examples_and_news_and_roadmap_happy_paths() -> None:
    examples = fetch_data_ai_code_examples(
        domain="rag_vector_search",
        skill_level="intermediate",
        preferred_stack="sql",
    )
    assert examples["status"] == "ok"
    assert len(examples["examples"]) == 2
    assert examples["examples"][0]["stack"] == "sql"

    news = fetch_data_ai_news_digest(domain="all", max_items=3, focus_keyword="semantic")
    assert news["status"] == "ok"
    assert len(news["items"]) >= 1

    roadmap = build_data_ai_next_steps_roadmap(
        target_domain="data_agents_adk",
        current_level="intermediate",
        weekly_hours=6,
        duration_weeks=4,
        learner_role="cloud_data_consultant",
    )
    assert roadmap["status"] == "ok"
    assert roadmap["total_study_hours"] == 24
    assert len(roadmap["milestones"]) == 4
    assert roadmap["immediate_next_step_today"]


def test_guided_error_recovery_on_invalid_inputs() -> None:
    bad_example = fetch_data_ai_code_examples(domain="unsupported_topic")
    assert bad_example["status"] == "error"
    assert bad_example["error_code"] == "INPUT_VALIDATION_ERROR"
    assert "recovery_instructions" in bad_example

    bad_roadmap = build_data_ai_next_steps_roadmap(
        target_domain="conversational_analytics_nl2sql",
        current_level="intermediate",
        weekly_hours=99,
        duration_weeks=4,
    )
    assert bad_roadmap["status"] == "error"
    assert "weekly_hours" in bad_roadmap["invalid_fields"]

    bad_profile = retrieve_learner_skill_profile("alex@example.com")
    assert bad_profile["status"] == "error"
    assert bad_profile["error_code"] == "INVALID_LEARNER_ID"


def test_profile_save_and_retrieve_round_trip(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    store = PersistentKnowledgeStore(db_path=str(tmp_path / "profiles.db"))
    monkeypatch.setattr(coach_tools, "_KNOWLEDGE_STORE", store)

    saved = save_learner_skill_profile(
        learner_id="learner_bi_01",
        display_name="Jordan BI",
        role="bi_developer",
        current_level="intermediate",
        weekly_hours=5,
        focus_domains=["conversational_analytics_nl2sql", "semantic_layers_knowledge_graphs"],
        completed_topics=["SQL dry-run guardrails"],
    )
    assert saved["status"] == "ok"

    fetched = retrieve_learner_skill_profile("learner_bi_01")
    assert fetched["status"] == "ok"
    assert fetched["profile"]["role"] == "bi_developer"
    assert fetched["profile"]["weekly_hours"] == 5


def test_hitl_enrollment_pause_approve_and_reject() -> None:
    # Low-cost short workshop auto-approves without HITL pause
    ctx_small = FakeToolContext()
    small = commit_training_program_enrollment(
        program_id="WKSP-101",
        program_title="Intro to Prompting for SQL Analysts",
        learner_id="learner_01",
        cost_usd=50.0,
        commitment_hours=4,
        schedule_summary="2 hours/week for 2 weeks",
        tool_context=ctx_small,  # type: ignore[arg-type]
    )
    assert small["status"] == "approved"
    assert len(ctx_small.confirmation_calls) == 0

    # High-cost certification pauses for HITL confirmation
    ctx_pause = FakeToolContext(confirmed=None)
    paused = commit_training_program_enrollment(
        program_id="CERT-201",
        program_title="Applied Data & AI Agents Certification",
        learner_id="learner_01",
        cost_usd=250.0,
        commitment_hours=20,
        schedule_summary="5 hours/week for 4 weeks",
        tool_context=ctx_pause,  # type: ignore[arg-type]
    )
    assert paused["status"] == "pending_confirmation"
    assert len(ctx_pause.confirmation_calls) == 1

    # Resuming with confirmed=True approves and generates code
    ctx_ok = FakeToolContext(confirmed=True)
    approved = commit_training_program_enrollment(
        program_id="CERT-201",
        program_title="Applied Data & AI Agents Certification",
        learner_id="learner_01",
        cost_usd=250.0,
        commitment_hours=20,
        schedule_summary="5 hours/week for 4 weeks",
        tool_context=ctx_ok,  # type: ignore[arg-type]
    )
    assert approved["status"] == "approved"
    assert str(approved["enrollment_code"]).startswith("ENR-CERT-201-")

    # Resuming with confirmed=False cleanly rejects
    ctx_no = FakeToolContext(confirmed=False)
    rejected = commit_training_program_enrollment(
        program_id="CERT-201",
        program_title="Applied Data & AI Agents Certification",
        learner_id="learner_01",
        cost_usd=250.0,
        commitment_hours=20,
        schedule_summary="5 hours/week for 4 weeks",
        tool_context=ctx_no,  # type: ignore[arg-type]
    )
    assert rejected["status"] == "rejected"
    assert rejected["enrollment_code"] is None


def test_loop_exit_tool_escalates_only_on_passing_score() -> None:
    ctx_bad = FakeToolContext()
    err = exit_roadmap_refinement_loop(
        approval_summary="Needs work",
        quality_score=6,
        tool_context=ctx_bad,  # type: ignore[arg-type]
    )
    assert err["status"] == "error"
    assert ctx_bad.actions.escalate is False

    ctx_good = FakeToolContext()
    ok = exit_roadmap_refinement_loop(
        approval_summary="All four pedagogy and grounding checks passed.",
        quality_score=9,
        tool_context=ctx_good,  # type: ignore[arg-type]
    )
    assert ok["status"] == "approved"
    assert ctx_good.actions.escalate is True
    assert ctx_good.actions.skip_summarization is True
