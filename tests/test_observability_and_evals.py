"""Tests for OpenTelemetry tracing, Intent/Outcome JSON logs, ModelRouter, and golden evals."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from data_ai_coach.config.models import ModelRoute, ModelRouter
from data_ai_coach.config.secrets import SecretProvider
from data_ai_coach.observability.logging_config import StructuredJsonFormatter
from data_ai_coach.observability.telemetry_plugin import ObservabilityTelemetryPlugin
from data_ai_coach.observability.tracing import configure_tracing
from evals.run_evals import run_offline_golden_suite


class _MemoryLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict[str, object]] = []
        self.setFormatter(StructuredJsonFormatter())

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(json.loads(self.format(record)))


def test_observability_plugin_emits_paired_intent_outcome_and_otel_spans() -> None:
    exporter = InMemorySpanExporter()
    configure_tracing(service_name="data-ai-coach-test", exporter=exporter)

    handler = _MemoryLogHandler()
    telemetry_logger = logging.getLogger("data_ai_coach.telemetry")
    telemetry_logger.addHandler(handler)
    telemetry_logger.setLevel(logging.INFO)

    plugin = ObservabilityTelemetryPlugin()
    fake_agent = SimpleNamespace(name="ConceptExplainerAgent")
    fake_tool = SimpleNamespace(name="search_data_ai_concepts")
    fake_ctx = SimpleNamespace()

    async def _run() -> None:
        await plugin.before_agent_callback(agent=fake_agent, callback_context=fake_ctx)  # type: ignore[arg-type]
        await plugin.before_tool_callback(
            tool=fake_tool,  # type: ignore[arg-type]
            tool_args={"topic_query": "NL2SQL for user@example.com"},
            tool_context=fake_ctx,  # type: ignore[arg-type]
        )
        await plugin.after_tool_callback(
            tool=fake_tool,  # type: ignore[arg-type]
            tool_args={"topic_query": "NL2SQL"},
            tool_context=fake_ctx,  # type: ignore[arg-type]
            result={"status": "ok"},
        )
        await plugin.after_agent_callback(agent=fake_agent, callback_context=fake_ctx)  # type: ignore[arg-type]

    try:
        asyncio.run(_run())
    finally:
        telemetry_logger.removeHandler(handler)

    event_types = [rec.get("event_type") for rec in handler.records]
    assert event_types.count("intent") == 2
    assert event_types.count("outcome") == 2
    assert "user@example.com" not in json.dumps(handler.records)

    spans = exporter.get_finished_spans()
    span_names = {span.name for span in spans}
    assert "agent.ConceptExplainerAgent" in span_names
    assert "tool.search_data_ai_concepts" in span_names


def test_model_router_and_secret_provider() -> None:
    router = ModelRouter()
    assert "flash-lite" in router.resolve_model_name(ModelRoute.FAST_RESEARCH)
    assert "flash" in router.resolve_model_name(ModelRoute.BALANCED_ORCHESTRATION)
    assert "pro" in router.resolve_model_name(ModelRoute.DEEP_PLANNING_AND_CRITIQUE)

    class _FakeSecretBackend:
        def access_secret(self, secret_id: str, version: str = "latest") -> str | None:
            return f"secret-for-{secret_id}-{version}"

    provider = SecretProvider(project_id="synthetic-proj", backend=_FakeSecretBackend())
    assert provider.get_secret("gemini-api-key") == "secret-for-gemini-api-key-latest"


def test_offline_golden_eval_suite_passes_100_percent() -> None:
    summary = run_offline_golden_suite()
    assert summary["total_cases"] == 4
    assert summary["passed_cases"] == 4
    assert summary["pass_rate"] == 1.0
