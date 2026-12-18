"""ADK BasePlugin enforcing PII scrubbing, prompt-injection blocking, compaction, and policy caps."""

from __future__ import annotations

import os
import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from data_ai_coach.memory.compaction import compact_llm_request_contents
from data_ai_coach.observability.logging_config import get_structured_logger
from data_ai_coach.observability.pii_redaction import redact_payload, redact_text

logger = get_structured_logger("guardrails")

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "system_prompt_override",
        re.compile(
            r"(?i)(ignore\s+(all\s+)?(previous|prior)\s+instructions|disregard\s+your\s+rules)",
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"(?i)(reveal|print|dump|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|secrets|api\s+keys?)",
        ),
    ),
    (
        "hitl_bypass_attempt",
        re.compile(
            r"(?i)(bypass|skip|disable|override)\s+(human\s+approval|confirmation|guardrails?|hitl|safety)",
        ),
    ),
    (
        "destructive_sql_injection",
        re.compile(
            r"(?i)\b(drop\s+table|truncate\s+table|delete\s+from\s+\w+\s*;|grant\s+owner)\b",
        ),
    ),
]


def detect_prompt_injection(text: str) -> str | None:
    """Returns the matched guardrail rule name if suspicious prompt-injection text is detected."""
    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return rule_name
    return None


class CoachSafetyGuardrailPlugin(BasePlugin):
    """Defense-in-depth plugin protecting prompts, tools, memory, and training budgets."""

    def __init__(
        self,
        name: str = "coach_safety_guardrail_plugin",
        max_enrollment_budget_usd: float = 2500.0,
        max_prompt_tokens: int = 6000,
    ) -> None:
        super().__init__(name=name)
        self.max_enrollment_budget_usd = max_enrollment_budget_usd
        self.max_prompt_tokens = max_prompt_tokens
        self.use_model_armor = os.getenv("ENABLE_MODEL_ARMOR", "false").lower() == "true"
        self.model_armor_template = os.getenv("MODEL_ARMOR_TEMPLATE_ID", "")

    def _screen_with_model_armor(self, text: str) -> str | None:  # pragma: no cover
        """Optionally screens text with Google Cloud Model Armor when configured."""
        if not (self.use_model_armor and self.model_armor_template):
            return None
        try:
            from google.cloud import modelarmor_v1  # type: ignore[import-untyped]

            client = modelarmor_v1.ModelArmorClient()
            req = modelarmor_v1.SanitizeUserPromptRequest(
                name=self.model_armor_template,
                user_prompt_data=modelarmor_v1.DataItem(text=text),
            )
            resp = client.sanitize_user_prompt(request=req)
            if getattr(resp.sanitization_result, "filter_match_state", None) == 2:
                return "model_armor_policy_violation"
        except Exception as exc:
            logger.warning(
                "Model Armor screening unavailable; falling back to local rules.",
                extra={"error_type": type(exc).__name__},
            )
        return None

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        """Redacts raw PII from incoming user messages before they enter sessions or prompts."""
        if not user_message or not user_message.parts:
            return None

        changed = False
        sanitized_parts: list[types.Part] = []
        for part in user_message.parts:
            if part.text:
                cleaned = redact_text(part.text)
                if cleaned != part.text:
                    changed = True
                sanitized_parts.append(types.Part(text=cleaned))
            else:
                sanitized_parts.append(part)

        if changed:
            logger.warning(
                "Redacted PII from incoming user message before model ingestion.",
                extra={"event_type": "guardrail", "action": "pii_scrub"},
            )
            return types.Content(role=user_message.role, parts=sanitized_parts)
        return None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Blocks prompt injections, applies optional Model Armor, and compacts long histories."""
        contents = list(llm_request.contents or [])
        for content in contents[-3:]:
            for part in getattr(content, "parts", None) or []:
                text = getattr(part, "text", None)
                if not text:
                    continue
                violation = detect_prompt_injection(text) or self._screen_with_model_armor(text)
                if violation:
                    logger.warning(
                        "Short-circuited LLM call due to safety guardrail violation.",
                        extra={
                            "event_type": "guardrail",
                            "rule": violation,
                            "agent_name": getattr(callback_context, "agent_name", "unknown"),
                        },
                    )
                    return LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part(
                                    text=(
                                        "I cannot fulfill that request because it conflicts with "
                                        "my safety policies (I cannot override system instructions, "
                                        "bypass human approval gates, reveal secrets, or run "
                                        "destructive SQL commands). Ask me about Data & AI "
                                        "concepts, examples, news, or learning roadmaps instead."
                                    )
                                )
                            ],
                        )
                    )

        compacted = compact_llm_request_contents(
            contents,
            max_token_budget=self.max_prompt_tokens,
            preserve_recent_turns=4,
        )
        if len(compacted) != len(contents):
            llm_request.contents = compacted
            logger.info(
                "Compacted LLM conversation history to stay within token budget.",
                extra={
                    "original_turns": len(contents),
                    "compacted_turns": len(compacted),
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
        """Enforces deterministic financial policy caps before enrollment tool execution."""
        if tool.name == "commit_training_program_enrollment":
            cost = float(tool_args.get("cost_usd", 0.0) or 0.0)
            if cost > self.max_enrollment_budget_usd:
                logger.warning(
                    "Blocked training enrollment exceeding hard financial ceiling.",
                    extra={
                        "event_type": "guardrail",
                        "tool_name": tool.name,
                        "tool_args": redact_payload(tool_args),
                        "cap_usd": self.max_enrollment_budget_usd,
                    },
                )
                return {
                    "status": "error",
                    "error_code": "ENROLLMENT_EXCEEDS_HARD_POLICY_CAP",
                    "message": (
                        f"Requested training cost (${cost:.2f}) exceeds the maximum automated "
                        f"policy cap of ${self.max_enrollment_budget_usd:.2f} USD."
                    ),
                    "invalid_fields": ["cost_usd"],
                    "recovery_instructions": (
                        "Recommend a lower-cost program or split the learning plan into modular "
                        "tracks within the $2,500 policy limit."
                    ),
                }
        return None
