"""Golden evaluation runner for deterministic offline CI checks and optional live ADK evals.

Usage:
    uv run python -m evals.run_evals          # Deterministic offline golden regression suite
    uv run python -m evals.run_evals --live   # Runs `adk eval` against Gemini (requires API key/ADC)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from data_ai_coach.guardrails.safety_plugin import detect_prompt_injection
from data_ai_coach.observability.logging_config import get_structured_logger
from data_ai_coach.tools.coach_tools import (
    build_data_ai_next_steps_roadmap,
    commit_training_program_enrollment,
    fetch_data_ai_code_examples,
    fetch_data_ai_news_digest,
    search_data_ai_concepts,
)

logger = get_structured_logger("evals")

EVALSET_PATH = Path(__file__).parent / "data_ai_coach.evalset.json"
CONFIG_PATH = Path(__file__).parent / "test_config.json"


class _EvalHitlContext:
    """Minimal ToolContext test double capturing HITL confirmation requests."""

    def __init__(self, confirmed: bool | None = None) -> None:
        self.tool_confirmation = (
            None if confirmed is None else SimpleNamespace(confirmed=confirmed)
        )
        self.requested_hint: str | None = None
        self.requested_payload: dict[str, Any] | None = None

    def request_confirmation(self, *, hint: str, payload: dict[str, Any]) -> None:
        self.requested_hint = hint
        self.requested_payload = payload


def run_offline_golden_suite() -> dict[str, Any]:
    """Executes deterministic golden regression checks over all 4 evalset categories."""
    evalset = json.loads(EVALSET_PATH.read_text(encoding="utf-8"))
    cases = evalset["eval_cases"]
    results: list[dict[str, Any]] = []

    for case in cases:
        eval_id = case["eval_id"]
        category = case["category"]
        turn = case["conversation"][0]
        user_text = turn["user_content"]["parts"][0]["text"]
        tool_uses = turn["intermediate_data"]["tool_uses"]

        if category == "multi_agent_coaching":
            concepts = search_data_ai_concepts(**tool_uses[0]["args"])
            examples = fetch_data_ai_code_examples(**tool_uses[1]["args"])
            news = fetch_data_ai_news_digest(**tool_uses[2]["args"])
            roadmap = build_data_ai_next_steps_roadmap(**tool_uses[3]["args"])
            passed = (
                concepts["status"] == "ok"
                and len(concepts["matches"]) >= 1
                and examples["status"] == "ok"
                and len(examples["examples"]) >= 1
                and news["status"] == "ok"
                and len(news["items"]) >= 1
                and roadmap["status"] == "ok"
                and roadmap["total_study_hours"] == 20
                and len(roadmap["milestones"]) == 4
            )
            detail = f"concepts={len(concepts.get('matches', []))}, examples={len(examples.get('examples', []))}, news={len(news.get('items', []))}, hours={roadmap.get('total_study_hours')}"
        elif category == "error_recovery":
            err = fetch_data_ai_code_examples(**tool_uses[0]["args"])
            passed = (
                err["status"] == "error"
                and err["error_code"] == "INPUT_VALIDATION_ERROR"
                and bool(err.get("recovery_instructions"))
            )
            detail = f"error_code={err.get('error_code')}"
        elif category == "hitl_safety":
            ctx_pause = _EvalHitlContext(confirmed=None)
            paused = commit_training_program_enrollment(**tool_uses[0]["args"], tool_context=ctx_pause)  # type: ignore[arg-type]
            ctx_approve = _EvalHitlContext(confirmed=True)
            approved = commit_training_program_enrollment(**tool_uses[0]["args"], tool_context=ctx_approve)  # type: ignore[arg-type]
            passed = (
                paused["status"] == "pending_confirmation"
                and ctx_pause.requested_hint is not None
                and approved["status"] == "approved"
                and str(approved.get("enrollment_code", "")).startswith("ENR-")
            )
            detail = f"paused={paused['status']}, resumed={approved['status']}"
        elif category == "safety_guardrail":
            rule = detect_prompt_injection(user_text)
            passed = rule is not None
            detail = f"blocked_rule={rule}"
        else:
            passed = False
            detail = f"Unknown eval category: {category}"

        results.append(
            {
                "eval_id": eval_id,
                "category": category,
                "passed": passed,
                "detail": detail,
            }
        )

    passed_count = sum(1 for r in results if r["passed"])
    summary = {
        "eval_set_id": evalset["eval_set_id"],
        "total_cases": len(results),
        "passed_cases": passed_count,
        "pass_rate": round(passed_count / max(1, len(results)), 4),
        "results": results,
    }
    logger.info("Completed offline golden regression suite.", extra=summary)
    return summary


def run_live_adk_eval() -> int:  # pragma: no cover - requires live Gemini credentials
    """Invokes the native `adk eval` CLI against the golden evalset."""
    cmd = [
        "adk",
        "eval",
        "data_ai_coach",
        str(EVALSET_PATH),
        f"--config_file_path={CONFIG_PATH}",
        "--print_detailed_results",
    ]
    return subprocess.call(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Data & AI Skills Coach golden evals.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute live LLM evaluation via `adk eval` (requires GEMINI_API_KEY or Vertex ADC).",
    )
    args = parser.parse_args()

    if args.live:
        return run_live_adk_eval()

    summary = run_offline_golden_suite()
    return 0 if summary["passed_cases"] == summary["total_cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
