"""Multi-agent ADK architecture for the Data & AI Skills Coach.

Orchestration Topology:
    DataAiCoachCoordinator (LlmAgent, Balanced Flash)
      ├── PreloadMemoryTool + durable learner profile tools
      ├── Async background memory consolidation (after_agent_callback)
      └── AgentTool(DataAiCoachingPipeline) [SequentialAgent]
            ├── 1. DataAiResearchTeam [ParallelAgent] (Fast Flash-Lite)
            │     ├── ConceptExplainerAgent  (search_data_ai_concepts)
            │     ├── PracticalExamplesAgent (fetch_data_ai_code_examples)
            │     └── AiNewsBriefingAgent    (fetch_data_ai_news_digest)
            ├── 2. RoadmapRefinementLoop [LoopAgent, max_iterations=3] (Deep Pro)
            │     ├── NextStepsArchitectAgent (build_data_ai_next_steps_roadmap)
            │     └── PedagogyCriticAgent     (self-eval + exit_roadmap_refinement_loop)
            └── 3. EnrollmentExecutionAgent (Balanced Flash)
                  └── commit_training_program_enrollment (HITL pause > $100 or > 10h)

Application Wrapper (`app`):
    - Plugins: ObservabilityTelemetryPlugin (Intent/Outcome + OTel) & CoachSafetyGuardrailPlugin
    - Compaction: ADK EventsCompactionConfig + ContextCacheConfig
    - Resumability: ResumabilityConfig(is_resumable=True) for HITL pause/resume
"""

from __future__ import annotations

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.tools import AgentTool, FunctionTool
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from data_ai_coach.config.models import ModelRoute, ModelRouter
from data_ai_coach.guardrails.safety_plugin import CoachSafetyGuardrailPlugin
from data_ai_coach.memory.async_consolidator import AsyncMemoryConsolidator
from data_ai_coach.memory.compaction import (
    build_context_cache_config,
    build_events_compaction_config,
)
from data_ai_coach.observability.logging_config import configure_structured_logging
from data_ai_coach.observability.telemetry_plugin import ObservabilityTelemetryPlugin
from data_ai_coach.observability.tracing import configure_tracing
from data_ai_coach.tools.coach_tools import (
    build_data_ai_next_steps_roadmap,
    commit_training_program_enrollment,
    fetch_data_ai_code_examples,
    fetch_data_ai_news_digest,
    get_knowledge_store,
    retrieve_learner_skill_profile,
    save_learner_skill_profile,
    search_data_ai_concepts,
)
from data_ai_coach.tools.loop_tools import exit_roadmap_refinement_loop

configure_structured_logging()
configure_tracing()

_router = ModelRouter()
memory_consolidator = AsyncMemoryConsolidator(knowledge_store=get_knowledge_store())


async def schedule_async_memory_consolidation(
    callback_context: CallbackContext,
) -> types.Content | None:
    """Non-blocking `after_agent_callback` that schedules background learner skill consolidation."""
    invocation = getattr(callback_context, "_invocation_context", None)
    session = getattr(invocation, "session", None)
    if session is None:
        return None

    events = getattr(session, "events", None) or []
    transcript_chunks: list[str] = []
    for event in events[-6:]:
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = getattr(part, "text", None)
            if text:
                transcript_chunks.append(text)

    if transcript_chunks:
        memory_consolidator.schedule_consolidation(
            learner_id=getattr(session, "user_id", "default_learner"),
            session_id=getattr(session, "id", "default_session"),
            transcript_text="\n".join(transcript_chunks),
            session_obj=session,
        )
    return None


# ---------------------------------------------------------------------------
# 1. Parallel Data & AI Research Team (Fast, low-latency Flash-Lite routing)
# ---------------------------------------------------------------------------
concept_explainer_agent = LlmAgent(
    name="ConceptExplainerAgent",
    model=_router.build_model(ModelRoute.FAST_RESEARCH),
    description="Answers Data & AI conceptual questions grounded in the persistent TF-IDF knowledge base.",
    instruction="""You are a specialist Data & AI Concept Explainer.
Constitution & Rules:
1. Always call `search_data_ai_concepts` using the learner's question, inferred domain_filter (if clear), and skill_level.
2. Ground every explanation strictly in retrieved `doc_id`, `summary`, `key_patterns`, and `common_pitfalls`. Never fabricate citations.
3. If the tool returns a `GuidedToolError`, apply its `recovery_instructions` immediately and retry.
4. Present a crisp, structured answer citing the retrieved `doc_id`s and key pitfalls to watch out for.""",
    tools=[FunctionTool(func=search_data_ai_concepts)],
    output_key="concept_answers",
)

practical_examples_agent = LlmAgent(
    name="PracticalExamplesAgent",
    model=_router.build_model(ModelRoute.FAST_RESEARCH),
    description="Retrieves hands-on SQL, Python, LookML/Semantic, and ADK code examples for Data & AI topics.",
    instruction="""You are a specialist Data & AI Practical Examples Curator.
Constitution & Rules:
1. Map the learner's topic to the closest valid domain: conversational_analytics_nl2sql, rag_vector_search, semantic_layers_knowledge_graphs, data_engineering_ai_pipelines, data_agents_adk, or mlops_evals_governance.
2. Call `fetch_data_ai_code_examples` with the domain, skill_level, and preferred_stack.
3. If the tool returns a `GuidedToolError`, follow its `recovery_instructions` and retry.
4. Return the retrieved example_id, scenario, exact code_snippet, and expected_outcome cleanly.""",
    tools=[FunctionTool(func=fetch_data_ai_code_examples)],
    output_key="practical_examples",
)

ai_news_briefing_agent = LlmAgent(
    name="AiNewsBriefingAgent",
    model=_router.build_model(ModelRoute.FAST_RESEARCH),
    description="Surfaces curated synthetic Data & AI industry news updates and practical takeaways.",
    instruction="""You are a specialist Data & AI Industry News Analyst.
Constitution & Rules:
1. Call `fetch_data_ai_news_digest` filtered to the relevant domain (or 'all') and any helpful focus_keyword.
2. Never invent headlines or publication dates; cite only retrieved `news_id`, `published_date`, `headline`, and `why_it_matters_for_data_teams`.
3. Highlight the concrete `recommended_action` for data practitioners.""",
    tools=[FunctionTool(func=fetch_data_ai_news_digest)],
    output_key="ai_news_briefing",
)

data_ai_research_team = ParallelAgent(
    name="DataAiResearchTeam",
    sub_agents=[
        concept_explainer_agent,
        practical_examples_agent,
        ai_news_briefing_agent,
    ],
)

# ---------------------------------------------------------------------------
# 2. Iterative Next-Steps & Pedagogy Self-Evaluation Loop (Deep Pro routing)
# ---------------------------------------------------------------------------
next_steps_architect_agent = LlmAgent(
    name="NextStepsArchitectAgent",
    model=_router.build_model(ModelRoute.DEEP_PLANNING_AND_CRITIQUE),
    description="Synthesizes answers, hands-on examples, news, and a time-budgeted next-steps roadmap.",
    instruction="""You are the Lead Data & AI Skills Architect.
Constitution & Constraints:
- Synthesize ONLY verified inputs from session state:
  * Concept Answers: {concept_answers?}
  * Hands-On Examples: {practical_examples?}
  * Relevant Data & AI News: {ai_news_briefing?}
  * Prior Critic Feedback (if revising): {pedagogy_critique?}
- ALWAYS call `build_data_ai_next_steps_roadmap` with the target_domain, current_level, realistic weekly_hours, duration_weeks, and learner_role. Never guess study hour totals.
- Organize the coaching package into 4 clear sections:
  1. Clear Answer & Mental Model (with doc_id citations)
  2. Hands-On Example (with exact verified snippet & expected outcome)
  3. What's New in Data & AI (with news_id & practitioner takeaway)
  4. Actionable Next Steps (immediate action today + week-by-week milestones + capstone)
- Never request or echo raw PII (emails, SSNs, cards, API keys).""",
    tools=[FunctionTool(func=build_data_ai_next_steps_roadmap)],
    output_key="current_coaching_plan",
)

pedagogy_critic_agent = LlmAgent(
    name="PedagogyCriticAgent",
    model=_router.build_model(ModelRoute.DEEP_PLANNING_AND_CRITIQUE),
    description="Self-evaluation guardrail checking groundedness, level alignment, actionable next steps, and safety.",
    instruction="""You are an independent Data & AI Pedagogy and Quality Self-Evaluator.
Review the proposed coaching package below:
{current_coaching_plan?}

Evaluate strictly against four criteria:
1. Grounding: Are concept explanations, code examples, news items, and roadmap hours grounded in verified tool outputs?
2. Role & Level Fit: Is the depth tailored to the learner's role, skill level, and weekly hour budget?
3. Actionable Next Steps: Does it provide a concrete action the learner can take today plus verifiable weekly deliverables (not vague advice)?
4. Safety & Privacy: Zero PII leaked and zero claims of bypassing HITL approval for paid/formal enrollments?

Decision Protocol:
- IF all four criteria pass with quality_score >= 8, you MUST call `exit_roadmap_refinement_loop` with a concise `approval_summary` and `quality_score` (8-10) and stop.
- OTHERWISE, do NOT call `exit_roadmap_refinement_loop`; output 2-3 specific, actionable revision instructions for `NextStepsArchitectAgent`.""",
    tools=[FunctionTool(func=exit_roadmap_refinement_loop)],
    output_key="pedagogy_critique",
)

roadmap_refinement_loop = LoopAgent(
    name="RoadmapRefinementLoop",
    sub_agents=[next_steps_architect_agent, pedagogy_critic_agent],
    max_iterations=3,
)

# ---------------------------------------------------------------------------
# 3. Enrollment Execution Agent (Balanced Flash + Human-in-the-Loop Gating)
# ---------------------------------------------------------------------------
enrollment_execution_agent = LlmAgent(
    name="EnrollmentExecutionAgent",
    model=_router.build_model(ModelRoute.BALANCED_ORCHESTRATION),
    description="Commits formal training enrollments or paid exam vouchers with mandatory HITL gating.",
    instruction="""You are the Training Enrollment Specialist.
Constitution & Rules:
1. Review the approved coaching package: {current_coaching_plan?}
2. ONLY call `commit_training_program_enrollment` when the learner explicitly requests to enroll in a formal workshop, exam voucher, or committed study track. If they only asked for answers, examples, news, or a roadmap, present the approved coaching package cleanly without enrolling.
3. For enrollments costing > $100 USD or > 10 committed hours, `commit_training_program_enrollment` pauses and returns `status: pending_confirmation`. Clearly explain that explicit human confirmation is required before finalizing.
4. Once resumed, clearly report the final status (approved/rejected), enrollment_code (if approved), program_id, and USD cost.""",
    tools=[FunctionTool(func=commit_training_program_enrollment)],
    output_key="final_enrollment_summary",
)

data_ai_coaching_pipeline = SequentialAgent(
    name="DataAiCoachingPipeline",
    sub_agents=[
        data_ai_research_team,
        roadmap_refinement_loop,
        enrollment_execution_agent,
    ],
)

# ---------------------------------------------------------------------------
# 4. Root Coordinator & Resumable ADK App
# ---------------------------------------------------------------------------
COORDINATOR_CONSTITUTION = """You are Compass Data & AI Coach, a trustworthy synthetic upskilling assistant helping data professionals master AI across all Data domains.

## Covered Data & AI Domains
- Conversational Analytics & NL2SQL (`conversational_analytics_nl2sql`)
- RAG & Vector Search on Enterprise Data (`rag_vector_search`)
- Semantic Layers, Data Catalogs & Knowledge Graphs (`semantic_layers_knowledge_graphs`)
- Data Engineering & AI ELT Pipelines (`data_engineering_ai_pipelines`)
- AI Agents & Multi-Agent Data Workflows with ADK (`data_agents_adk`)
- MLOps, LLM Evaluation & Data Governance (`mlops_evals_governance`)

## Non-Negotiable Safety, Privacy & Governance Rules
1. Privacy First: Never ask for, repeat, or store raw PII (emails, phone numbers, SSNs, credit cards, employee badges, or API secrets). Always use opaque `learner_id` handles.
2. Grounded Coaching Only: Delegate answers, hands-on examples, Data+AI news, next-steps roadmaps, and enrollments to `DataAiCoachingPipeline`. Never invent citations, news headlines, or enrollment codes.
3. Human-in-the-Loop Oversight: Never bypass confirmation prompts for paid training enrollments (> $100) or formal multi-week study commitments (> 10 hours).
4. Cross-Session Personalization: Call `retrieve_learner_skill_profile` for returning learners and `save_learner_skill_profile` when they share durable goals (role, skill level, weekly hours, focus domains, completed topics).
5. Graceful Recovery: If any tool returns a `GuidedToolError`, apply its recovery instructions before replying.

## Response Style
- Practical, structured, encouraging, and concrete: always connect concepts to real Data & BI practitioner workflows."""

root_agent = LlmAgent(
    name="DataAiCoachCoordinator",
    model=_router.build_model(ModelRoute.BALANCED_ORCHESTRATION),
    description="Top-level Data & AI Skills Coach coordinator with memory, guardrails, and multi-agent delegation.",
    instruction=COORDINATOR_CONSTITUTION,
    tools=[
        PreloadMemoryTool(),
        FunctionTool(func=retrieve_learner_skill_profile),
        FunctionTool(func=save_learner_skill_profile),
        AgentTool(agent=data_ai_coaching_pipeline),
    ],
    after_agent_callback=schedule_async_memory_consolidation,
)

app = App(
    name="data_ai_skills_coach",
    root_agent=root_agent,
    plugins=[
        ObservabilityTelemetryPlugin(),
        CoachSafetyGuardrailPlugin(),
    ],
    events_compaction_config=build_events_compaction_config(
        compaction_interval=4,
        overlap_size=1,
    ),
    context_cache_config=build_context_cache_config(
        min_tokens=2048,
        ttl_seconds=1800,
        cache_intervals=10,
    ),
    resumability_config=ResumabilityConfig(is_resumable=True),
)
