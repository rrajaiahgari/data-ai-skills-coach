"""Loop termination tool enabling PedagogyCriticAgent to exit LoopAgent cleanly."""

from __future__ import annotations

from typing import Any

from google.adk.tools.tool_context import ToolContext


def exit_roadmap_refinement_loop(
    approval_summary: str,
    quality_score: int,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Exits the coaching refinement loop once the response passes pedagogy and grounding checks.

    Call this tool ONLY when the proposed coaching response (answer, examples, news, and
    next-steps roadmap) is grounded in verified tool outputs, matches the learner's skill
    level and weekly hour budget, provides concrete next steps, and contains zero PII.

    Args:
        approval_summary: Brief explanation of why the coaching response passed all criteria.
        quality_score: Integer score from 8 to 10 confirming high quality.
        tool_context: ADK ToolContext used to escalate and exit the parent LoopAgent.

    Returns:
        Confirmation payload signaling loop termination.
    """
    if quality_score < 8 or quality_score > 10:
        return {
            "status": "error",
            "error_code": "INVALID_APPROVAL_SCORE",
            "message": "Only call exit_roadmap_refinement_loop when quality_score is between 8 and 10.",
            "invalid_fields": ["quality_score"],
            "recovery_instructions": (
                "If the coaching response scores below 8, do NOT call this tool; instead provide "
                "specific revision feedback so NextStepsArchitectAgent can improve it."
            ),
        }

    tool_context.actions.escalate = True
    tool_context.actions.skip_summarization = True
    return {
        "status": "approved",
        "quality_score": quality_score,
        "approval_summary": approval_summary,
    }
