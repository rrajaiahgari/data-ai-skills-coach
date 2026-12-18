"""OpenTelemetry tracing setup with optional Google Cloud Trace export."""

from __future__ import annotations

import os
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)

_TRACING_CONFIGURED = False


def configure_tracing(
    service_name: str = "data-ai-skills-coach",
    exporter: SpanExporter | None = None,
) -> TracerProvider:
    """Configures the global OpenTelemetry TracerProvider safely (idempotent)."""
    global _TRACING_CONFIGURED

    current_provider = trace.get_tracer_provider()
    if isinstance(current_provider, TracerProvider):
        if exporter is not None:
            current_provider.add_span_processor(SimpleSpanProcessor(exporter))
        _TRACING_CONFIGURED = True
        return current_provider

    resource = Resource.create({"service.name": service_name, "service.version": "1.0.0"})
    provider = TracerProvider(resource=resource)

    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif os.getenv("ENABLE_CLOUD_TRACE", "false").lower() == "true":  # pragma: no cover
        try:
            from opentelemetry.exporter.cloud_trace import (  # type: ignore[import-untyped]
                CloudTraceSpanExporter,
            )

            provider.add_span_processor(BatchSpanProcessor(CloudTraceSpanExporter()))
        except Exception:
            pass

    trace.set_tracer_provider(provider)
    _TRACING_CONFIGURED = True
    return provider


def get_tracer(name: str = "data_ai_coach") -> Any:
    """Returns an OpenTelemetry tracer for instrumenting agent and tool spans."""
    return trace.get_tracer(name)
