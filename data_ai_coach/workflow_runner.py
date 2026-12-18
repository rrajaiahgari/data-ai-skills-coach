"""Resumable async runner demonstrating persistent sessions and HITL pause/resume."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from google.adk.runners import Runner
from google.genai import types

from data_ai_coach.agent import app, memory_consolidator
from data_ai_coach.memory.session_store import build_memory_service, build_session_service
from data_ai_coach.observability.logging_config import get_structured_logger
from data_ai_coach.observability.pii_redaction import redact_text
from data_ai_coach.observability.tracing import get_tracer

logger = get_structured_logger("workflow_runner")


def _extract_confirmation_request(events: list[Any]) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Scans ADK events for a pending `adk_request_confirmation` function call."""
    for event in events:
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc and getattr(fc, "name", "") == "adk_request_confirmation":
                return (
                    getattr(event, "invocation_id", None),
                    getattr(fc, "id", None),
                    dict(getattr(fc, "args", {}) or {}),
                )
    return None, None, None


def _extract_final_text(events: list[Any]) -> str:
    """Collects user-visible text parts from the final model turn."""
    texts: list[str] = []
    for event in events:
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = getattr(part, "text", None)
            if text:
                texts.append(text)
    return "\n".join(texts).strip()


class DataAiCoachWorkflowRunner:
    """Executes resumable coaching turns with persistent SQLite sessions and HITL support."""

    def __init__(self) -> None:
        self.session_service = build_session_service()
        self.memory_service = build_memory_service()
        memory_consolidator.memory_service = self.memory_service
        self.runner = Runner(
            app=app,
            session_service=self.session_service,
            memory_service=self.memory_service,
        )

    async def run_turn(
        self,
        learner_id: str,
        prompt: str,
        session_id: str | None = None,
        auto_approve_hitl: bool | None = None,
    ) -> dict[str, Any]:
        """Runs a coaching turn, detecting HITL confirmation pauses and optionally resuming."""
        sid = session_id or f"session-{uuid.uuid4().hex[:8]}"
        session = await self.session_service.get_session(
            app_name=app.name,
            user_id=learner_id,
            session_id=sid,
        )
        if session is None:
            await self.session_service.create_session(
                app_name=app.name,
                user_id=learner_id,
                session_id=sid,
            )

        tracer = get_tracer("data_ai_coach.workflow")
        with tracer.start_as_current_span("workflow.run_turn") as span:
            span.set_attribute("learner.id", learner_id)
            span.set_attribute("session.id", sid)

            message = types.Content(role="user", parts=[types.Part(text=redact_text(prompt))])
            events: list[Any] = []
            async for event in self.runner.run_async(
                user_id=learner_id,
                session_id=sid,
                new_message=message,
            ):
                events.append(event)

            inv_id, call_id, args = _extract_confirmation_request(events)
            if inv_id and call_id:
                logger.info(
                    "Detected ADK HITL confirmation pause.",
                    extra={"invocation_id": inv_id, "session_id": sid},
                )
                if auto_approve_hitl is None:
                    return {
                        "status": "paused_for_hitl",
                        "session_id": sid,
                        "invocation_id": inv_id,
                        "confirmation_call_id": call_id,
                        "confirmation_payload": args,
                        "response_text": _extract_final_text(events),
                    }
                return await self.resume_hitl(
                    learner_id=learner_id,
                    session_id=sid,
                    invocation_id=inv_id,
                    confirmation_call_id=call_id,
                    confirmed=auto_approve_hitl,
                )

            await memory_consolidator.flush()
            return {
                "status": "completed",
                "session_id": sid,
                "response_text": _extract_final_text(events),
            }

    async def resume_hitl(
        self,
        learner_id: str,
        session_id: str,
        invocation_id: str,
        confirmation_call_id: str,
        confirmed: bool,
    ) -> dict[str, Any]:
        """Resumes a paused ADK workflow with the explicit human approval decision."""
        resume_message = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=confirmation_call_id,
                        name="adk_request_confirmation",
                        response={"confirmed": confirmed},
                    )
                )
            ],
        )
        events: list[Any] = []
        async for event in self.runner.run_async(
            user_id=learner_id,
            session_id=session_id,
            invocation_id=invocation_id,
            new_message=resume_message,
        ):
            events.append(event)

        await memory_consolidator.flush()
        return {
            "status": "resumed_approved" if confirmed else "resumed_rejected",
            "session_id": session_id,
            "response_text": _extract_final_text(events),
        }


async def _demo() -> None:
    runner = DataAiCoachWorkflowRunner()
    result = await runner.run_turn(
        learner_id="learner_demo_01",
        prompt=(
            "I am a Cloud Data Consultant at intermediate level with 5 hours per week. "
            "Help me master governed NL2SQL and semantic layers: give me a clear explanation, "
            "a hands-on example, recent Data+AI news, and a 4-week next-steps roadmap."
        ),
    )
    logger.info("Demo run finished.", extra={"status": result["status"]})


if __name__ == "__main__":
    asyncio.run(_demo())
