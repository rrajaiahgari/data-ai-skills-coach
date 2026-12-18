"""ADK BasePlugin implementing Intent/Outcome audit logging and OpenTelemetry tracing."""

from __future__ import annotations

import time
import uuid
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry.trace import Status, StatusCode

from data_ai_coach.observability.logging_config import get_structured_logger
from data_ai_coach.observability.pii_redaction import redact_payload
from data_ai_coach.observability.tracing import get_tracer

logger = get_structured_logger("telemetry")


class ObservabilityTelemetryPlugin(BasePlugin):
    """Emits paired Intent/Outcome JSON logs and OpenTelemetry spans for every agent and tool."""

    def __init__(self, name: str = "observability_telemetry_plugin") -> None:
        super().__init__(name=name)
        self._active_agent_spans: dict[str, tuple[Any, float, str]] = {}
        self._active_tool_spans: dict[str, tuple[Any, float, str]] = {}

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        action_id = str(uuid.uuid4())
        tracer = get_tracer("data_ai_coach.agent")
        span = tracer.start_span(
            name=f"agent.{agent.name}",
            attributes={
                "agent.name": agent.name,
                "action.id": action_id,
                "event.type": "intent",
            },
        )
        self._active_agent_spans[agent.name] = (span, time.perf_counter(), action_id)
        logger.info(
            "Agent execution intent recorded.",
            extra={
                "event_type": "intent",
                "component": "agent",
                "agent_name": agent.name,
                "action_id": action_id,
            },
        )
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        record = self._active_agent_spans.pop(agent.name, None)
        if record is not None:
            span, started_at, action_id = record
            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            span.set_attribute("latency_ms", latency_ms)
            span.set_status(Status(StatusCode.OK))
            span.end()
        else:
            latency_ms = 0.0
            action_id = "untracked"

        logger.info(
            "Agent execution outcome recorded.",
            extra={
                "event_type": "outcome",
                "component": "agent",
                "agent_name": agent.name,
                "action_id": action_id,
                "status": "success",
                "latency_ms": latency_ms,
            },
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        action_id = str(uuid.uuid4())
        key = f"{tool.name}:{id(tool_context)}"
        tracer = get_tracer("data_ai_coach.tool")
        span = tracer.start_span(
            name=f"tool.{tool.name}",
            attributes={
                "tool.name": tool.name,
                "action.id": action_id,
                "event.type": "intent",
            },
        )
        self._active_tool_spans[key] = (span, time.perf_counter(), action_id)
        logger.info(
            "Tool invocation intent recorded.",
            extra={
                "event_type": "intent",
                "component": "tool",
                "tool_name": tool.name,
                "action_id": action_id,
                "tool_args": redact_payload(tool_args),
            },
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        key = f"{tool.name}:{id(tool_context)}"
        record = self._active_tool_spans.pop(key, None)
        result_status = (
            result.get("status", "ok") if isinstance(result, dict) else "ok"
        )
        if record is not None:
            span, started_at, action_id = record
            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            span.set_attribute("latency_ms", latency_ms)
            span.set_attribute("result.status", str(result_status))
            if result_status == "error":
                span.set_status(Status(StatusCode.ERROR, str(result.get("error_code", ""))))
            else:
                span.set_status(Status(StatusCode.OK))
            span.end()
        else:
            latency_ms = 0.0
            action_id = "untracked"

        logger.info(
            "Tool invocation outcome recorded.",
            extra={
                "event_type": "outcome",
                "component": "tool",
                "tool_name": tool.name,
                "action_id": action_id,
                "status": result_status,
                "latency_ms": latency_ms,
                "result_summary": redact_payload(result),
            },
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        key = f"{tool.name}:{id(tool_context)}"
        record = self._active_tool_spans.pop(key, None)
        if record is not None:
            span, started_at, action_id = record
            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            span.end()
        else:
            latency_ms = 0.0
            action_id = "untracked"

        logger.error(
            "Tool invocation raised an unhandled exception.",
            extra={
                "event_type": "outcome",
                "component": "tool",
                "tool_name": tool.name,
                "action_id": action_id,
                "status": "exception",
                "error_type": type(error).__name__,
                "latency_ms": latency_ms,
            },
        )
        return None
