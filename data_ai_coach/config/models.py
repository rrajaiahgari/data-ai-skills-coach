"""Cost- and latency-aware Gemini model routing and HTTP retry configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum

from google.adk.models.google_llm import Gemini
from google.genai import types


class ModelRoute(str, Enum):
    """Semantic workload tiers mapped to specialized Gemini models."""

    FAST_RESEARCH = "fast_research"
    BALANCED_ORCHESTRATION = "balanced_orchestration"
    DEEP_PLANNING_AND_CRITIQUE = "deep_planning_and_critique"


def get_retry_options() -> types.HttpRetryOptions:
    """Returns exponential-backoff retry configuration for transient API errors."""
    return types.HttpRetryOptions(
        attempts=5,
        exp_base=2.0,
        initial_delay=1.0,
        http_status_codes=[429, 500, 503, 504],
    )


@dataclass(frozen=True)
class ModelRouter:
    """Routes each agent role to the optimal model tier for cost and latency."""

    fast_model: str = os.getenv("MODEL_FAST_RESEARCH", "gemini-2.5-flash-lite")
    balanced_model: str = os.getenv("MODEL_BALANCED_ORCHESTRATION", "gemini-2.5-flash")
    deep_model: str = os.getenv("MODEL_DEEP_REASONING", "gemini-2.5-pro")

    def resolve_model_name(self, route: ModelRoute) -> str:
        """Resolves a semantic workload tier to a concrete Gemini model identifier."""
        mapping = {
            ModelRoute.FAST_RESEARCH: self.fast_model,
            ModelRoute.BALANCED_ORCHESTRATION: self.balanced_model,
            ModelRoute.DEEP_PLANNING_AND_CRITIQUE: self.deep_model,
        }
        return mapping[route]

    def build_model(self, route: ModelRoute) -> Gemini:
        """Constructs an ADK Gemini model instance configured with retry policies."""
        return Gemini(
            model=self.resolve_model_name(route),
            retry_options=get_retry_options(),
        )
