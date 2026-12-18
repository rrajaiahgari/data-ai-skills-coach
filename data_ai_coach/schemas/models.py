"""Strict Pydantic v2 input/output contracts for all Data & AI Coach tools."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SkillLevel = Literal["beginner", "intermediate", "advanced"]
DataAiDomain = Literal[
    "conversational_analytics_nl2sql",
    "rag_vector_search",
    "semantic_layers_knowledge_graphs",
    "data_engineering_ai_pipelines",
    "data_agents_adk",
    "mlops_evals_governance",
]
LearnerRole = Literal[
    "data_analyst",
    "bi_developer",
    "data_engineer",
    "analytics_engineer",
    "data_scientist",
    "cloud_data_consultant",
]


class StrictBaseModel(BaseModel):
    """Base schema rejecting undeclared fields to prevent silent LLM hallucinations."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GuidedToolError(StrictBaseModel):
    """Structured error guiding the LLM on how to self-correct a failed tool call."""

    status: Literal["error"] = "error"
    error_code: str = Field(..., description="Machine-readable error identifier.")
    message: str = Field(..., description="Human-readable explanation of what failed.")
    invalid_fields: list[str] = Field(
        default_factory=list,
        description="Input fields that failed schema or domain validation.",
    )
    recovery_instructions: str = Field(
        ...,
        description="Actionable corrective steps the agent should follow before retrying.",
    )


class ConceptSearchRequest(StrictBaseModel):
    """Validated query for searching the persistent Data & AI concept knowledge store."""

    topic_query: str = Field(
        ...,
        min_length=3,
        max_length=240,
        description="Natural-language Data & AI question or concept phrase.",
    )
    domain_filter: DataAiDomain | None = Field(
        default=None,
        description="Optional Data & AI domain filter to narrow retrieval.",
    )
    skill_level: SkillLevel = Field(
        default="intermediate",
        description="Target depth of explanation (beginner, intermediate, advanced).",
    )
    top_k: int = Field(default=3, ge=1, le=6, description="Maximum concept matches to return.")


class ConceptKnowledgeHit(StrictBaseModel):
    """Single retrieved Data & AI concept entry with relevance score."""

    doc_id: str
    domain: DataAiDomain
    title: str
    skill_level: SkillLevel
    summary: str
    key_patterns: list[str]
    common_pitfalls: list[str]
    similarity_score: float = Field(..., ge=0.0, le=1.0)


class ConceptSearchResponse(StrictBaseModel):
    """Structured response for concept Q&A retrieval."""

    status: Literal["ok"] = "ok"
    query: str
    matches: list[ConceptKnowledgeHit]


class CodeExampleRequest(StrictBaseModel):
    """Validated query for retrieving practical Data & AI hands-on code examples."""

    domain: DataAiDomain = Field(
        ...,
        description="Target Data & AI domain for the hands-on example.",
    )
    skill_level: SkillLevel = Field(
        default="intermediate",
        description="Difficulty level for the example (beginner, intermediate, advanced).",
    )
    preferred_stack: Literal["sql", "python", "lookml_semantic", "adk", "any"] = Field(
        default="any",
        description="Preferred implementation stack for the example.",
    )


class CodeExampleItem(StrictBaseModel):
    """Synthetic runnable pattern/code snippet tailored to Data & AI practitioners."""

    example_id: str
    domain: DataAiDomain
    title: str
    skill_level: SkillLevel
    stack: str
    scenario: str
    code_snippet: str
    expected_outcome: str


class CodeExampleResponse(StrictBaseModel):
    """Structured list of matching hands-on examples."""

    status: Literal["ok"] = "ok"
    domain: DataAiDomain
    examples: list[CodeExampleItem]


class AiNewsDigestRequest(StrictBaseModel):
    """Validated request for fetching curated synthetic Data & AI news updates."""

    domain: DataAiDomain | Literal["all"] = Field(
        default="all",
        description="Specific Data & AI domain or 'all' for cross-domain updates.",
    )
    max_items: int = Field(default=3, ge=1, le=6, description="Maximum news items to return.")
    focus_keyword: str | None = Field(
        default=None,
        max_length=80,
        description="Optional keyword filter (e.g., 'semantic', 'SQL', 'governance', 'evals').",
    )


class AiNewsItem(StrictBaseModel):
    """Curated synthetic news brief highlighting a Data & AI industry shift."""

    news_id: str
    published_date: str
    domain: DataAiDomain
    headline: str
    why_it_matters_for_data_teams: str
    recommended_action: str


class AiNewsDigestResponse(StrictBaseModel):
    """Structured briefing of recent Data & AI industry developments."""

    status: Literal["ok"] = "ok"
    items: list[AiNewsItem]
    source_note: str


class RoadmapPlanRequest(StrictBaseModel):
    """Validated inputs for building a time-budgeted Data & AI next-steps roadmap."""

    target_domain: DataAiDomain = Field(
        ...,
        description="Primary Data & AI domain the learner wants to build mastery in.",
    )
    current_level: SkillLevel = Field(
        ...,
        description="Learner's current proficiency level.",
    )
    learner_role: LearnerRole = Field(
        default="cloud_data_consultant",
        description="Primary job role used to tailor exercises and capstones.",
    )
    weekly_hours: int = Field(
        ...,
        ge=1,
        le=30,
        description="Realistic study hours available per week (1 to 30).",
    )
    duration_weeks: int = Field(
        default=4,
        ge=1,
        le=12,
        description="Total roadmap length in weeks (1 to 12).",
    )


class RoadmapMilestone(StrictBaseModel):
    """Single week milestone inside a structured Data & AI learning roadmap."""

    week_number: int = Field(..., ge=1)
    focus_title: str
    allocated_hours: int = Field(..., ge=1)
    hands_on_deliverable: str
    verification_checkpoint: str


class RoadmapPlanResponse(StrictBaseModel):
    """Deterministic time-budgeted learning roadmap and next steps."""

    status: Literal["ok"] = "ok"
    target_domain: DataAiDomain
    current_level: SkillLevel
    learner_role: LearnerRole
    total_study_hours: int
    prerequisites: list[str]
    milestones: list[RoadmapMilestone]
    immediate_next_step_today: str
    recommended_capstone: str


class LearnerSkillProfile(StrictBaseModel):
    """Durable, PII-free cross-session skill profile for a learner."""

    learner_id: str = Field(..., min_length=2, max_length=64)
    display_name: str = Field(default="Data Practitioner", min_length=1, max_length=80)
    role: LearnerRole = Field(default="cloud_data_consultant")
    current_level: SkillLevel = Field(default="intermediate")
    weekly_hours: int = Field(default=5, ge=1, le=30)
    focus_domains: list[DataAiDomain] = Field(
        default_factory=lambda: ["conversational_analytics_nl2sql", "data_agents_adk"]
    )
    completed_topics: list[str] = Field(default_factory=list)
    preferred_stack: str = Field(default="python, sql")

    @field_validator("learner_id")
    @classmethod
    def validate_learner_id(cls, value: str) -> str:
        if "@" in value:
            raise ValueError("Use an opaque learner_id handle, never a raw email address.")
        return value


class TrainingEnrollmentRequest(StrictBaseModel):
    """Validated request for committing a paid workshop/certification or locked team plan."""

    program_id: str = Field(
        ...,
        pattern=r"^[A-Z]{3,5}-\d{3,4}$",
        description="Catalog program identifier (e.g., CERT-201, WKSP-305).",
    )
    program_title: str = Field(..., min_length=4, max_length=120)
    learner_id: str = Field(..., min_length=2, max_length=64)
    cost_usd: float = Field(
        ...,
        ge=0.0,
        le=2500.0,
        description="Synthetic training/exam voucher cost in USD.",
    )
    commitment_hours: int = Field(..., ge=1, le=80)
    schedule_summary: str = Field(..., min_length=5, max_length=200)


class TrainingEnrollmentResponse(StrictBaseModel):
    """Result of a synthetic training enrollment or HITL approval pause."""

    status: Literal["approved", "pending_confirmation", "rejected"]
    enrollment_code: str | None = None
    program_id: str
    cost_usd: float
    message: str


class PedagogyCritiqueOutput(StrictBaseModel):
    """Structured rubric verdict produced by the Pedagogy & Accuracy Critic."""

    verdict: Literal["APPROVE", "REVISE"]
    quality_score: int = Field(..., ge=1, le=10)
    grounded_in_tools: bool
    level_and_time_aligned: bool
    actionable_next_steps: bool
    safety_and_privacy_clean: bool
    revision_instructions: list[str] = Field(default_factory=list)
