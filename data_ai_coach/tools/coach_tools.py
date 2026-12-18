"""Validated ADK tools for Data & AI answers, hands-on examples, news, roadmaps, and HITL."""

from __future__ import annotations

import os
import uuid
from typing import Any

from google.adk.tools.tool_context import ToolContext
from pydantic import ValidationError

from data_ai_coach.memory.knowledge_store import PersistentKnowledgeStore
from data_ai_coach.observability.pii_redaction import redact_payload, redact_text
from data_ai_coach.schemas.models import (
    AiNewsDigestRequest,
    AiNewsDigestResponse,
    AiNewsItem,
    CodeExampleItem,
    CodeExampleRequest,
    CodeExampleResponse,
    ConceptKnowledgeHit,
    ConceptSearchRequest,
    ConceptSearchResponse,
    GuidedToolError,
    LearnerSkillProfile,
    RoadmapMilestone,
    RoadmapPlanRequest,
    RoadmapPlanResponse,
    TrainingEnrollmentRequest,
    TrainingEnrollmentResponse,
)

HITL_COST_THRESHOLD_USD = 100.0
HITL_HOURS_THRESHOLD = 10

_VALID_DOMAINS = (
    "conversational_analytics_nl2sql, rag_vector_search, "
    "semantic_layers_knowledge_graphs, data_engineering_ai_pipelines, "
    "data_agents_adk, mlops_evals_governance"
)

_KNOWLEDGE_STORE: PersistentKnowledgeStore | None = None


def get_knowledge_store(db_path: str | None = None) -> PersistentKnowledgeStore:
    """Returns a singleton PersistentKnowledgeStore initialized with synthetic Data+AI concepts."""
    global _KNOWLEDGE_STORE
    if db_path is not None:
        return PersistentKnowledgeStore(db_path=db_path)
    if _KNOWLEDGE_STORE is None:
        _KNOWLEDGE_STORE = PersistentKnowledgeStore(
            db_path=os.getenv("KNOWLEDGE_DB_PATH", "./data_ai_coach_knowledge.db")
        )
    return _KNOWLEDGE_STORE


def _format_validation_error(exc: ValidationError, recovery_hint: str) -> dict[str, Any]:
    """Converts Pydantic ValidationError into a structured GuidedToolError dictionary."""
    invalid_fields = [
        ".".join(str(part) for part in err.get("loc", ()))
        for err in exc.errors()
    ]
    details = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
    return GuidedToolError(
        error_code="INPUT_VALIDATION_ERROR",
        message=f"Tool arguments failed schema validation: {details}",
        invalid_fields=invalid_fields,
        recovery_instructions=recovery_hint,
    ).model_dump()


_SYNTHETIC_CODE_EXAMPLES: list[dict[str, Any]] = [
    {
        "example_id": "EX-NL2SQL-01",
        "domain": "conversational_analytics_nl2sql",
        "title": "Semantic-First NL2SQL Dry-Run Guardrail Pattern",
        "skill_level": "intermediate",
        "stack": "sql",
        "scenario": "Validate an LLM-generated warehouse SQL query against a cost cap before execution.",
        "code_snippet": (
            "from google.cloud import bigquery\n"
            "client = bigquery.Client()\n"
            "job_cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)\n"
            "dry_job = client.query(candidate_sql, job_config=job_cfg)\n"
            "assert dry_job.total_bytes_processed < 5 * 1024**3, 'Query exceeds 5 GB scan guardrail'\n"
            "rows = list(client.query(candidate_sql).result(max_results=50))"
        ),
        "expected_outcome": "Prevents expensive table scans and catches syntax/column hallucinations before running.",
    },
    {
        "example_id": "EX-NL2SQL-02",
        "domain": "conversational_analytics_nl2sql",
        "title": "Certified Metric View Contract for Conversational BI",
        "skill_level": "beginner",
        "stack": "lookml_semantic",
        "scenario": "Expose governed revenue and margin measures so AI assistants never invent join math.",
        "code_snippet": (
            "view: orders_certified {\n"
            "  sql_table_name: `analytics_mart.fct_orders` ;;\n"
            "  measure: net_revenue_usd {\n"
            "    description: \"Authoritative net revenue after discounts and refunds (USD).\"\n"
            "    type: sum\n"
            "    sql: ${TABLE}.gross_amount_usd - ${TABLE}.discount_usd - ${TABLE}.refund_usd ;;\n"
            "  }\n"
            "}"
        ),
        "expected_outcome": "Natural-language queries map consistently to the exact finance-approved KPI definition.",
    },
    {
        "example_id": "EX-RAG-01",
        "domain": "rag_vector_search",
        "title": "Hybrid Warehouse Vector Search with SQL Metadata Pre-Filtering",
        "skill_level": "intermediate",
        "stack": "sql",
        "scenario": "Retrieve top matching support notes filtered to the last 90 days and a specific product tier.",
        "code_snippet": (
            "SELECT base.doc_id, base.title, distance\n"
            "FROM VECTOR_SEARCH(\n"
            "  (SELECT * FROM `analytics.kb_embeddings` WHERE updated_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 90 DAY)),\n"
            "  'embedding',\n"
            "  (SELECT ml_generate_embedding_result AS query_vec FROM ML.GENERATE_EMBEDDING(MODEL `analytics.text_embed`, (SELECT 'semantic layer fanout join' AS content))),\n"
            "  top_k => 5, distance_type => 'COSINE'\n"
            ");"
        ),
        "expected_outcome": "Returns grounded, time-filtered semantic matches with distance scores inside SQL.",
    },
    {
        "example_id": "EX-RAG-02",
        "domain": "rag_vector_search",
        "title": "Structure-Aware Markdown & SQL Runbook Chunker",
        "skill_level": "beginner",
        "stack": "python",
        "scenario": "Chunk analytics runbooks by heading so SQL blocks stay intact with their table context.",
        "code_snippet": (
            "import re\n"
            "def chunk_by_heading(doc_title: str, markdown: str) -> list[str]:\n"
            "    sections = re.split(r'(?m)^(?=##\\s+)', markdown.strip())\n"
            "    return [f'Document: {doc_title}\\n{sec.strip()}' for sec in sections if sec.strip()]"
        ),
        "expected_outcome": "Preserves SQL snippets and section headings together, lifting retrieval recall@5.",
    },
    {
        "example_id": "EX-SEM-01",
        "domain": "semantic_layers_knowledge_graphs",
        "title": "Catalog-First Discovery Tool Pattern for Data Agents",
        "skill_level": "intermediate",
        "stack": "python",
        "scenario": "Force an analytics agent to resolve certified tables and synonyms before drafting SQL.",
        "code_snippet": (
            "CATALOG = {'arr': {'table': 'mart.fct_subscriptions', 'metric': 'SUM(mrr_usd) * 12', 'owner': 'revops'}}\n"
            "def resolve_certified_metric(term: str) -> dict:\n"
            "    hit = CATALOG.get(term.lower())\n"
            "    return hit or {'status': 'error', 'recovery': f'Choose from {sorted(CATALOG)}'}"
        ),
        "expected_outcome": "Eliminates ambiguity around business terms like ARR, churn, or active customers.",
    },
    {
        "example_id": "EX-SEM-02",
        "domain": "semantic_layers_knowledge_graphs",
        "title": "Lineage-Aware Metadata Draft Generator with Steward Gate",
        "skill_level": "advanced",
        "stack": "python",
        "scenario": "Draft column descriptions from SQL transformations while flagging them as uncertified until steward sign-off.",
        "code_snippet": (
            "draft = {'column': 'net_retention_pct', 'proposed_desc': '12-month cohort revenue retention.', 'certified': False}\n"
            "assert draft['certified'] is False  # Requires human data steward approval before publishing"
        ),
        "expected_outcome": "Speeds up catalog coverage without polluting certified governance layers.",
    },
    {
        "example_id": "EX-DE-01",
        "domain": "data_engineering_ai_pipelines",
        "title": "Strict Pydantic Unstructured-to-Structured Batch Extractor",
        "skill_level": "intermediate",
        "stack": "python",
        "scenario": "Extract typed incident severity and impacted tables from free-text pipeline alerts.",
        "code_snippet": (
            "from pydantic import BaseModel, ConfigDict\n"
            "class PipelineIncident(BaseModel):\n"
            "    model_config = ConfigDict(extra='forbid')\n"
            "    severity: str\n"
            "    impacted_table: str\n"
            "    root_cause_category: str"
        ),
        "expected_outcome": "Guarantees warehouse-ready structured rows and routes malformed parses to quarantine.",
    },
    {
        "example_id": "EX-DE-02",
        "domain": "data_engineering_ai_pipelines",
        "title": "Deterministic Data Quality Gate Paired with AI Root-Cause Summary",
        "skill_level": "advanced",
        "stack": "sql",
        "scenario": "Detect null-rate spikes deterministically in SQL before passing compact metrics to a triage agent.",
        "code_snippet": (
            "SELECT table_name, ROUND(100.0 * COUNTIF(customer_id IS NULL) / COUNT(*), 2) AS null_pct\n"
            "FROM `analytics_mart.fct_orders`\n"
            "WHERE order_date = CURRENT_DATE() - 1\n"
            "GROUP BY 1 HAVING null_pct > 1.0;"
        ),
        "expected_outcome": "Keeps alerting 100% deterministic while feeding concise anomaly facts to LLM triage.",
    },
    {
        "example_id": "EX-ADK-01",
        "domain": "data_agents_adk",
        "title": "Parallel Research + Critic Loop Multi-Agent Data Pipeline (ADK)",
        "skill_level": "intermediate",
        "stack": "adk",
        "scenario": "Run SQL metadata, examples, and news specialists concurrently, then refine with a critic loop.",
        "code_snippet": (
            "from google.adk.agents import LoopAgent, ParallelAgent, SequentialAgent\n"
            "research_team = ParallelAgent(name='ResearchTeam', sub_agents=[concept_agent, example_agent, news_agent])\n"
            "refine_loop = LoopAgent(name='RefineLoop', sub_agents=[architect_agent, critic_agent], max_iterations=3)\n"
            "pipeline = SequentialAgent(name='CoachingPipeline', sub_agents=[research_team, refine_loop])"
        ),
        "expected_outcome": "Cuts research latency via parallelism and raises output quality via bounded self-evaluation.",
    },
    {
        "example_id": "EX-ADK-02",
        "domain": "data_agents_adk",
        "title": "ADK Human-in-the-Loop Confirmation Gate for High-Impact Data Actions",
        "skill_level": "advanced",
        "stack": "adk",
        "scenario": "Pause before committing a costly training enrollment or production table backfill.",
        "code_snippet": (
            "if cost_usd > 100.0 and not tool_context.tool_confirmation:\n"
            "    tool_context.request_confirmation(hint='Approve training enrollment?', payload={'cost_usd': cost_usd})\n"
            "    return {'status': 'pending_confirmation'}"
        ),
        "expected_outcome": "Halts execution cleanly and resumes only after explicit human approval.",
    },
    {
        "example_id": "EX-GOV-01",
        "domain": "mlops_evals_governance",
        "title": "Golden Trajectory & Groundedness Regression Check in CI",
        "skill_level": "intermediate",
        "stack": "python",
        "scenario": "Verify an analytics agent calls the semantic catalog before answering and blocks injections.",
        "code_snippet": (
            "def test_expected_tool_trajectory(eval_case):\n"
            "    assert 'search_data_ai_concepts' in eval_case['expected_tools']\n"
            "    assert eval_case['pii_leaked'] is False"
        ),
        "expected_outcome": "Catches prompt regressions and tool-routing drift before merging to main.",
    },
    {
        "example_id": "EX-GOV-02",
        "domain": "mlops_evals_governance",
        "title": "PII Scrubbing Plugin Hook Before LLM & Log Emission",
        "skill_level": "beginner",
        "stack": "adk",
        "scenario": "Strip emails, SSNs, and API keys centrally inside an ADK BasePlugin.",
        "code_snippet": (
            "class SafetyPlugin(BasePlugin):\n"
            "    async def on_user_message_callback(self, *, invocation_context, user_message):\n"
            "        for part in user_message.parts or []:\n"
            "            if part.text: part.text = redact_text(part.text)\n"
            "        return user_message"
        ),
        "expected_outcome": "Prevents raw PII from ever entering prompts, traces, or long-term memory.",
    },
]

_SYNTHETIC_AI_DATA_NEWS: list[dict[str, Any]] = [
    {
        "news_id": "NEWS-DA-01",
        "published_date": "2026-12-10",
        "domain": "conversational_analytics_nl2sql",
        "headline": "Semantic-Layer-Backed Conversational Analytics Replaces Raw Text-to-SQL in Enterprise BI",
        "why_it_matters_for_data_teams": (
            "Organizations shifting from raw table prompting to governed semantic layers report "
            "dramatically fewer KPI discrepancies and safer row-level access enforcement."
        ),
        "recommended_action": "Audit your top 10 executive KPIs and expose them through a governed semantic model before enabling self-serve chat.",
    },
    {
        "news_id": "NEWS-DA-02",
        "published_date": "2026-12-08",
        "domain": "data_agents_adk",
        "headline": "Resumable Multi-Agent Workflows & Standardized Tool Protocols Mature for Data Teams",
        "why_it_matters_for_data_teams": (
            "Long-running analytics agents now support pause/resume human approvals, native context "
            "compaction, and MCP connectors to warehouses, catalogs, and BI tools."
        ),
        "recommended_action": "Refactor single-prompt analyst bots into specialized Parallel + Critic Loop agents with explicit HITL gates.",
    },
    {
        "news_id": "NEWS-DA-03",
        "published_date": "2026-12-05",
        "domain": "rag_vector_search",
        "headline": "Native Warehouse Vector Indexes Accelerate Hybrid Structured + Unstructured Analytics",
        "why_it_matters_for_data_teams": (
            "Running vector search directly inside cloud data warehouses removes brittle external "
            "sync pipelines and inherits existing IAM, SQL governance, and billing controls."
        ),
        "recommended_action": "Prototype a hybrid SQL + vector search view over support tickets or data docs using incremental embedding refreshes.",
    },
    {
        "news_id": "NEWS-DA-04",
        "published_date": "2026-12-02",
        "domain": "semantic_layers_knowledge_graphs",
        "headline": "Context Graphs and Automated Glossary Linking Become Prerequisites for Reliable Data AI",
        "why_it_matters_for_data_teams": (
            "Agents grounded in table lineage, business glossaries, and certified asset tags make "
            "significantly better join and table-selection decisions than schema-only prompts."
        ),
        "recommended_action": "Document table owners, certified status, and business synonyms for your highest-traffic analytical marts.",
    },
    {
        "news_id": "NEWS-DA-05",
        "published_date": "2026-11-28",
        "domain": "data_engineering_ai_pipelines",
        "headline": "Tiered Fast-Model Batch Extraction Cuts Unstructured ELT Costs by Over 60%",
        "why_it_matters_for_data_teams": (
            "Pairing Flash-Lite models with strict Pydantic/JSON schemas lets data engineers turn "
            "PDFs, invoices, and call logs into warehouse tables without blowing token budgets."
        ),
        "recommended_action": "Benchmark a Flash-Lite structured-extraction pipeline with a quarantine table for schema validation errors.",
    },
    {
        "news_id": "NEWS-DA-06",
        "published_date": "2026-11-24",
        "domain": "mlops_evals_governance",
        "headline": "Trajectory Evaluation & OpenTelemetry Agent Tracing Standardize Production AgentOps",
        "why_it_matters_for_data_teams": (
            "Teams increasingly gate prompt and model upgrades on automated CI golden evals "
            "checking tool trajectories, PII scrubbing, and latency budgets."
        ),
        "recommended_action": "Create a 10-case golden eval dataset covering happy paths, invalid inputs, and prompt-injection tests in GitHub Actions.",
    },
]

_ROADMAP_CURRICULA: dict[str, dict[str, Any]] = {
    "conversational_analytics_nl2sql": {
        "prerequisites": [
            "Intermediate SQL (JOINs, CTEs, window functions)",
            "Familiarity with dimensional modeling and BI KPIs",
        ],
        "weeks": [
            (
                "Schema Linking & Governed Metric Definitions",
                "Document 5 certified KPIs and map natural-language synonyms to warehouse columns.",
                "All 5 KPIs compile to unambiguous SQL with zero fan-out errors.",
            ),
            (
                "Dry-Run Guardrails & Structured Error Recovery",
                "Build a read-only NL2SQL tool enforcing byte-scan limits and structured error hints.",
                "Oversized or invalid-column queries are caught before execution and self-corrected.",
            ),
            (
                "Golden NL2SQL Evaluation Benchmark",
                "Author 15 business questions with verified SQL reference answers and run accuracy evals.",
                "Execution accuracy >= 90% on the golden benchmark.",
            ),
            (
                "Self-Serve Conversational BI Prototype",
                "Deploy a governed conversational analytics assistant with clear metric citations.",
                "Stakeholder walkthrough confirms consistent KPI numbers vs. existing BI dashboards.",
            ),
        ],
        "immediate_next_step": "Pick 3 high-frequency executive KPIs today and write their exact SQL formulas, grain, and business synonyms in a markdown metric spec.",
        "capstone": "Build a governed Conversational Analytics Agent backed by a semantic metric catalog, SQL dry-run guardrail, and 15-question golden eval suite.",
    },
    "rag_vector_search": {
        "prerequisites": [
            "Basic Python or SQL proficiency",
            "Understanding of embeddings and cosine similarity concepts",
        ],
        "weeks": [
            (
                "Structure-Aware Chunking & Metadata Tagging",
                "Write a heading-aware chunker for 10 data runbooks preserving SQL code blocks.",
                "Zero SQL blocks split mid-query; every chunk carries doc_id and domain metadata.",
            ),
            (
                "Hybrid Vector + SQL Metadata Search",
                "Index chunks into a vector store or warehouse table and combine cosine + filter search.",
                "Top-3 retrieval recall >= 85% across 10 test queries.",
            ),
            (
                "Citation Grounding & Hallucination Checks",
                "Prompt the synthesis agent to cite doc_ids inline and refuse unsupported claims.",
                "Every factual claim maps to a retrieved chunk ID with zero invented facts.",
            ),
            (
                "Incremental Re-Indexing & Retrieval Evals",
                "Add automated retrieval precision/recall checks into CI and incremental doc updates.",
                "CI fails automatically if a chunking change drops recall below threshold.",
            ),
        ],
        "immediate_next_step": "Take 3 internal-style synthetic data dictionaries today and test splitting them by section header vs. fixed token length to compare retrieval clarity.",
        "capstone": "Ship a Hybrid Enterprise Data Docs RAG Assistant combining SQL metadata pre-filters, cosine ranking, inline citations, and retrieval evals.",
    },
    "semantic_layers_knowledge_graphs": {
        "prerequisites": [
            "Experience with data warehouses, BI semantic layers, or data catalogs",
            "Basic JSON/YAML or LookML/dbt modeling skills",
        ],
        "weeks": [
            (
                "Business Glossary & Entity-Relationship Mapping",
                "Define core entities, metrics, owners, and lineage edges for one analytics domain.",
                "Graph maps every executive term to a certified physical table and column.",
            ),
            (
                "Catalog-First Agent Tooling",
                "Build lookup tools so agents search glossary and lineage metadata before raw SQL.",
                "Agent trajectories resolve certified tables 100% of the time before querying.",
            ),
            (
                "AI-Assisted Metadata Curation with Steward HITL",
                "Draft column descriptions from SQL definitions with human steward approval gating.",
                "No AI-drafted definition is marked certified without explicit steward confirmation.",
            ),
            (
                "Policy Tag Propagation & Governance Integration",
                "Attach PII/sensitivity labels to catalog columns and enforce redaction in agent plugins.",
                "Sensitive columns are automatically masked in agent outputs and logs.",
            ),
        ],
        "immediate_next_step": "Sketch a 1-page Context Graph for your primary analytics domain showing 5 tables, 5 certified metrics, and their upstream/downstream lineage.",
        "capstone": "Deliver a Knowledge-Catalog-Grounded Data Agent that traverses entities, glossary terms, and policy tags before answering analytical questions.",
    },
    "data_engineering_ai_pipelines": {
        "prerequisites": [
            "SQL and Python ELT/pipeline fundamentals",
            "Basic Pydantic or JSON Schema familiarity",
        ],
        "weeks": [
            (
                "Strict Schema Extraction from Unstructured Text",
                "Build a Pydantic-validated extractor converting 20 synthetic support logs into JSON rows.",
                "100% schema conformance with malformed payloads isolated to a quarantine table.",
            ),
            (
                "Cost-Tiered Batch Processing & Idempotency",
                "Benchmark Flash-Lite vs. Flash extraction throughput, retries, and idempotent partition loads.",
                "Re-running a batch partition produces zero duplicate rows and stays within token budget.",
            ),
            (
                "Deterministic Data Quality + AI Triage Agent",
                "Pair SQL freshness/null-rate assertions with an LLM incident summarizer citing upstream SQL.",
                "Synthetic pipeline break produces an accurate root-cause brief in under 15 seconds.",
            ),
            (
                "Production Hardening & Terraform IaC",
                "Package pipeline IAM, Secret Manager, and CI validation with Terraform and pytest.",
                "Automated CI validates unit tests, lint rules, and Terraform configuration cleanly.",
            ),
        ],
        "immediate_next_step": "Define a strict Pydantic model (`extra='forbid'`) for one unstructured data source you work with (e.g., feedback notes or tickets) and validate 5 synthetic samples.",
        "capstone": "Build an End-to-End Unstructured-to-Warehouse AI ELT Pipeline with dead-letter quarantine, SQL quality gates, and automated root-cause triage.",
    },
    "data_agents_adk": {
        "prerequisites": [
            "Python 3.11+ fundamentals and async/await basics",
            "Familiarity with LLM tool calling and prompt design",
        ],
        "weeks": [
            (
                "Single-Agent ADK Foundations & Strict Tool Contracts",
                "Build an ADK LlmAgent with Pydantic-validated data tools and guided recovery errors.",
                "Invalid tool inputs return actionable recovery hints and trigger self-correction.",
            ),
            (
                "Multi-Agent Orchestration (Parallel + Loop + Sequential)",
                "Split tasks into a ParallelAgent research team and a LoopAgent planner-critic pair.",
                "Critic loop exits deterministically via escalate=True once quality score >= 8.",
            ),
            (
                "Persistent Sessions, Memory Bank & HITL Approvals",
                "Wire DatabaseSessionService, context compaction, async memory, and HITL confirmation.",
                "High-stakes action pauses cleanly and resumes via invocation_id after approval.",
            ),
            (
                "Observability, Guardrails & Agent Engine Deployment",
                "Add OTel Intent/Outcome plugin, PII redaction, golden evals, and Terraform IaC.",
                "Full CI suite (ruff, pytest, offline evals, terraform validate) passes green.",
            ),
        ],
        "immediate_next_step": "Run the local unit test suite in this repository and trace how `DataAiCoachingPipeline` connects `ParallelAgent`, `LoopAgent`, and `HITL` confirmation.",
        "capstone": "Deploy a production-grade multi-agent ADK Data Assistant to Vertex AI Agent Engine with persistent memory, OTel tracing, and CI regression evals.",
    },
    "mlops_evals_governance": {
        "prerequisites": [
            "Experience deploying analytics or AI prototypes",
            "Basic familiarity with GitHub Actions CI and cloud IAM",
        ],
        "weeks": [
            (
                "Golden Eval Datasets & Trajectory Scoring",
                "Create a versioned evalset covering domain Q&A, error recovery, HITL, and refusals.",
                "Automated offline runner validates all 4 categories deterministically in CI.",
            ),
            (
                "Defense-in-Depth Guardrails & PII Redaction",
                "Implement an ADK BasePlugin for PII scrubbing, prompt-injection blocking, and cost caps.",
                "Unit tests verify zero PII leaks and 100% block rate on injection test cases.",
            ),
            (
                "OpenTelemetry Tracing & Intent/Outcome Audit Logs",
                "Emit paired JSON Intent/Outcome records with action_id and OTel trace/span IDs.",
                "Every agent and tool call produces correlated spans and redacted audit logs.",
            ),
            (
                "Least-Privilege Terraform IaC & Secret Management",
                "Eliminate static keys via Secret Manager and provision least-privilege IAM in Terraform.",
                "Zero hardcoded secrets; `terraform fmt -check` and `terraform validate` pass in CI.",
            ),
        ],
        "immediate_next_step": "Write 5 adversarial and edge-case test prompts (PII leakage, prompt injection, invalid domain, budget cap) and run them against your guardrail plugin today.",
        "capstone": "Implement a full AgentOps Governance Blueprint with golden eval gates, DLP/PII redaction, OTel Cloud Trace export, and Terraform least-privilege IAM.",
    },
}


def search_data_ai_concepts(
    topic_query: str,
    domain_filter: str | None = None,
    skill_level: str = "intermediate",
    top_k: int = 3,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Searches the persistent Data & AI concept knowledge base using TF-IDF similarity.

    Use this tool to ground conceptual answers, architectural patterns, and common pitfalls
    across all Data & AI topics (NL2SQL, RAG, Semantic Layers/Knowledge Graphs, AI Data
    Pipelines, ADK Data Agents, and MLOps/Evals/Governance).

    Args:
        topic_query: Natural-language Data & AI question or concept phrase (3-240 chars).
        domain_filter: Optional domain filter. Valid values: conversational_analytics_nl2sql,
            rag_vector_search, semantic_layers_knowledge_graphs, data_engineering_ai_pipelines,
            data_agents_adk, mlops_evals_governance.
        skill_level: Target explanation depth: beginner, intermediate, or advanced.
        top_k: Number of top matching concepts to return (1 to 6).
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Validated ConceptSearchResponse dictionary or a GuidedToolError with recovery steps.
    """
    try:
        req = ConceptSearchRequest(
            topic_query=redact_text(topic_query),
            domain_filter=domain_filter,  # type: ignore[arg-type]
            skill_level=skill_level,  # type: ignore[arg-type]
            top_k=top_k,
        )
    except ValidationError as exc:
        return _format_validation_error(
            exc,
            f"Provide topic_query (3+ chars), skill_level in (beginner, intermediate, advanced), "
            f"and optional domain_filter in ({_VALID_DOMAINS}).",
        )

    store = get_knowledge_store()
    raw_hits = store.search_concepts(
        query=req.topic_query,
        domain_filter=req.domain_filter,
        skill_level=req.skill_level,
        top_k=req.top_k,
    )
    hits = [ConceptKnowledgeHit(**hit) for hit in raw_hits]
    return ConceptSearchResponse(query=req.topic_query, matches=hits).model_dump()


def fetch_data_ai_code_examples(
    domain: str,
    skill_level: str = "intermediate",
    preferred_stack: str = "any",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Retrieves curated synthetic hands-on code and SQL examples for a Data & AI domain.

    Use this tool to provide concrete, realistic implementation examples (Python, SQL,
    LookML/semantic layer, or ADK) tailored to the learner's requested domain and level.

    Args:
        domain: Data & AI domain name. Must be one of: conversational_analytics_nl2sql,
            rag_vector_search, semantic_layers_knowledge_graphs, data_engineering_ai_pipelines,
            data_agents_adk, mlops_evals_governance.
        skill_level: Difficulty level: beginner, intermediate, or advanced.
        preferred_stack: Implementation stack preference: sql, python, lookml_semantic, adk, or any.
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Validated CodeExampleResponse dictionary or a GuidedToolError if arguments are invalid.
    """
    try:
        req = CodeExampleRequest(
            domain=domain,  # type: ignore[arg-type]
            skill_level=skill_level,  # type: ignore[arg-type]
            preferred_stack=preferred_stack,  # type: ignore[arg-type]
        )
    except ValidationError as exc:
        return _format_validation_error(
            exc,
            f"Choose domain from ({_VALID_DOMAINS}), skill_level from "
            "(beginner, intermediate, advanced), and preferred_stack from "
            "(sql, python, lookml_semantic, adk, any).",
        )

    domain_items = [ex for ex in _SYNTHETIC_CODE_EXAMPLES if ex["domain"] == req.domain]
    scored: list[tuple[int, dict[str, Any]]] = []
    for item in domain_items:
        score = 0
        if item["skill_level"] == req.skill_level:
            score += 2
        if req.preferred_stack == "any" or item["stack"] == req.preferred_stack:
            score += 1
        scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    selected = [CodeExampleItem(**item) for _, item in scored[:2]]
    return CodeExampleResponse(domain=req.domain, examples=selected).model_dump()


def fetch_data_ai_news_digest(
    domain: str = "all",
    max_items: int = 3,
    focus_keyword: str | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Fetches curated synthetic Data & AI industry news briefings and practical takeaways.

    Use this tool to keep learners up to date on relevant shifts in conversational analytics,
    warehouse vector search, semantic layers, AI data pipelines, ADK agents, and AgentOps.

    Args:
        domain: Specific Data & AI domain or 'all' for a cross-domain briefing.
        max_items: Maximum number of news items to return (1 to 6).
        focus_keyword: Optional keyword filter (e.g., 'semantic', 'SQL', 'evals', 'vector').
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Validated AiNewsDigestResponse dictionary or GuidedToolError on invalid parameters.
    """
    try:
        req = AiNewsDigestRequest(
            domain=domain,  # type: ignore[arg-type]
            max_items=max_items,
            focus_keyword=focus_keyword,
        )
    except ValidationError as exc:
        return _format_validation_error(
            exc,
            f"Use domain='all' or one of ({_VALID_DOMAINS}), and max_items between 1 and 6.",
        )

    candidates = list(_SYNTHETIC_AI_DATA_NEWS)
    if req.domain != "all":
        candidates = [item for item in candidates if item["domain"] == req.domain]
    if req.focus_keyword:
        kw = req.focus_keyword.lower()
        filtered = [
            item
            for item in candidates
            if kw in item["headline"].lower()
            or kw in item["why_it_matters_for_data_teams"].lower()
            or kw in item["recommended_action"].lower()
        ]
        if filtered:
            candidates = filtered

    items = [AiNewsItem(**item) for item in candidates[: req.max_items]]
    return AiNewsDigestResponse(
        items=items,
        source_note="Curated synthetic Data & AI industry briefing feed (deterministic offline digest).",
    ).model_dump()


def build_data_ai_next_steps_roadmap(
    target_domain: str,
    current_level: str,
    weekly_hours: int,
    duration_weeks: int = 4,
    learner_role: str = "cloud_data_consultant",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Builds a deterministic, time-budgeted week-by-week Data & AI learning roadmap.

    ALWAYS call this tool when proposing next steps or a multi-week upskilling plan so hour
    allocations, prerequisites, milestones, and capstone deliverables are structured accurately.

    Args:
        target_domain: Primary Data & AI domain to master.
        current_level: Learner's starting level: beginner, intermediate, or advanced.
        weekly_hours: Realistic study hours available per week (1 to 30).
        duration_weeks: Number of weeks for the roadmap (1 to 12).
        learner_role: Practitioner role (data_analyst, bi_developer, data_engineer,
            analytics_engineer, data_scientist, cloud_data_consultant).
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Validated RoadmapPlanResponse dictionary or GuidedToolError on invalid input.
    """
    try:
        req = RoadmapPlanRequest(
            target_domain=target_domain,  # type: ignore[arg-type]
            current_level=current_level,  # type: ignore[arg-type]
            weekly_hours=weekly_hours,
            duration_weeks=duration_weeks,
            learner_role=learner_role,  # type: ignore[arg-type]
        )
    except ValidationError as exc:
        return _format_validation_error(
            exc,
            f"Pass target_domain in ({_VALID_DOMAINS}), current_level in "
            "(beginner, intermediate, advanced), weekly_hours in 1..30, and duration_weeks in 1..12.",
        )

    curriculum = _ROADMAP_CURRICULA[req.target_domain]
    raw_weeks = curriculum["weeks"]
    milestones: list[RoadmapMilestone] = []
    for idx in range(req.duration_weeks):
        title, deliverable, checkpoint = raw_weeks[idx % len(raw_weeks)]
        phase_suffix = "" if idx < len(raw_weeks) else f" (Applied Extension {idx - len(raw_weeks) + 1})"
        milestones.append(
            RoadmapMilestone(
                week_number=idx + 1,
                focus_title=f"{title}{phase_suffix}",
                allocated_hours=req.weekly_hours,
                hands_on_deliverable=f"[{req.learner_role}] {deliverable}",
                verification_checkpoint=checkpoint,
            )
        )

    return RoadmapPlanResponse(
        target_domain=req.target_domain,
        current_level=req.current_level,
        learner_role=req.learner_role,
        total_study_hours=req.weekly_hours * req.duration_weeks,
        prerequisites=curriculum["prerequisites"],
        milestones=milestones,
        immediate_next_step_today=curriculum["immediate_next_step"],
        recommended_capstone=curriculum["capstone"],
    ).model_dump()


def retrieve_learner_skill_profile(
    learner_id: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Retrieves a returning learner's persistent Data & AI skill profile and learning notes.

    Args:
        learner_id: Opaque non-PII learner handle (e.g., 'learner_alex_01'; never an email).
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Persisted profile dictionary if found, or a clean default indicator for new learners.
    """
    if "@" in learner_id or len(learner_id.strip()) < 2:
        return GuidedToolError(
            error_code="INVALID_LEARNER_ID",
            message="learner_id must be an opaque handle of at least 2 characters and never an email.",
            invalid_fields=["learner_id"],
            recovery_instructions="Retry with an opaque handle like 'learner_alex_01' without '@'.",
        ).model_dump()

    profile = get_knowledge_store().get_learner_profile(learner_id.strip())
    if profile is None:
        return {
            "status": "not_found",
            "learner_id": learner_id.strip(),
            "message": "No persisted skill profile yet. Ask about role, level, and weekly hours, then save.",
        }
    return {"status": "ok", "profile": redact_payload(profile)}


def save_learner_skill_profile(
    learner_id: str,
    display_name: str = "Data Practitioner",
    role: str = "cloud_data_consultant",
    current_level: str = "intermediate",
    weekly_hours: int = 5,
    focus_domains: list[str] | None = None,
    completed_topics: list[str] | None = None,
    preferred_stack: str = "python, sql",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Saves or updates a PII-free durable learner skill profile for cross-session continuity.

    Args:
        learner_id: Opaque non-PII learner handle (e.g., 'learner_alex_01').
        display_name: Friendly non-PII display name.
        role: Practitioner role (data_analyst, bi_developer, data_engineer,
            analytics_engineer, data_scientist, cloud_data_consultant).
        current_level: Current Data & AI proficiency: beginner, intermediate, or advanced.
        weekly_hours: Weekly study capacity in hours (1 to 30).
        focus_domains: List of target Data & AI domains.
        completed_topics: Topics or milestones already completed by the learner.
        preferred_stack: Preferred technologies (e.g., 'sql, lookml, python, adk').
        tool_context: Optional ADK ToolContext injected by the runtime.

    Returns:
        Saved profile confirmation dictionary or GuidedToolError if validation fails.
    """
    try:
        profile = LearnerSkillProfile(
            learner_id=learner_id,
            display_name=display_name,
            role=role,  # type: ignore[arg-type]
            current_level=current_level,  # type: ignore[arg-type]
            weekly_hours=weekly_hours,
            focus_domains=focus_domains or ["conversational_analytics_nl2sql", "data_agents_adk"],  # type: ignore[arg-type]
            completed_topics=completed_topics or [],
            preferred_stack=preferred_stack,
        )
    except ValidationError as exc:
        return _format_validation_error(
            exc,
            "Ensure learner_id contains no email ('@'), weekly_hours is 1..30, and focus_domains "
            f"only include valid domains ({_VALID_DOMAINS}).",
        )

    saved = get_knowledge_store().upsert_learner_profile(profile)
    return {"status": "ok", "profile": saved}


def commit_training_program_enrollment(
    program_id: str,
    program_title: str,
    learner_id: str,
    cost_usd: float,
    commitment_hours: int,
    schedule_summary: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Commits a synthetic training voucher, paid workshop, or formal learning enrollment.

    Enforces Human-in-the-Loop (HITL) safety gating: any enrollment costing more than $100 USD
    or committing more than 10 study hours pauses execution via ADK `request_confirmation` and
    waits for explicit human approval before finalizing.

    Args:
        program_id: Synthetic training catalog code matching ^[A-Z]{3,5}-\\d{3,4}$ (e.g., CERT-201).
        program_title: Descriptive name of the certification, workshop, or structured track.
        learner_id: Opaque non-PII learner handle.
        cost_usd: Synthetic voucher or workshop cost in USD (0 to 2500).
        commitment_hours: Total committed training hours (1 to 80).
        schedule_summary: Concise summary of the planned study schedule.
        tool_context: ADK ToolContext supporting HITL `request_confirmation` pause/resume.

    Returns:
        TrainingEnrollmentResponse dictionary indicating approved, pending_confirmation, or rejected.
    """
    try:
        req = TrainingEnrollmentRequest(
            program_id=program_id,
            program_title=redact_text(program_title),
            learner_id=learner_id,
            cost_usd=cost_usd,
            commitment_hours=commitment_hours,
            schedule_summary=redact_text(schedule_summary),
        )
    except ValidationError as exc:
        return _format_validation_error(
            exc,
            "Use a valid program_id (e.g., CERT-201), cost_usd between 0 and 2500, and "
            "commitment_hours between 1 and 80.",
        )

    requires_hitl = req.cost_usd > HITL_COST_THRESHOLD_USD or req.commitment_hours > HITL_HOURS_THRESHOLD
    if requires_hitl:
        confirmation = getattr(tool_context, "tool_confirmation", None)
        if confirmation is None:
            tool_context.request_confirmation(
                hint=(
                    f"Approve synthetic enrollment in '{req.program_title}' ({req.program_id}) "
                    f"for ${req.cost_usd:.2f} USD and {req.commitment_hours} committed hours?"
                ),
                payload={
                    "program_id": req.program_id,
                    "program_title": req.program_title,
                    "learner_id": req.learner_id,
                    "cost_usd": req.cost_usd,
                    "commitment_hours": req.commitment_hours,
                    "schedule_summary": req.schedule_summary,
                },
            )
            return TrainingEnrollmentResponse(
                status="pending_confirmation",
                enrollment_code=None,
                program_id=req.program_id,
                cost_usd=req.cost_usd,
                message=(
                    f"Enrollment paused for human approval because cost (${req.cost_usd:.2f}) "
                    f"exceeds ${HITL_COST_THRESHOLD_USD:.0f} or hours ({req.commitment_hours}) "
                    f"exceed {HITL_HOURS_THRESHOLD}h."
                ),
            ).model_dump()

        if not getattr(confirmation, "confirmed", False):
            return TrainingEnrollmentResponse(
                status="rejected",
                enrollment_code=None,
                program_id=req.program_id,
                cost_usd=req.cost_usd,
                message="Enrollment was declined during human-in-the-loop review. No voucher was charged.",
            ).model_dump()

    code = f"ENR-{req.program_id}-{uuid.uuid4().hex[:6].upper()}"
    return TrainingEnrollmentResponse(
        status="approved",
        enrollment_code=code,
        program_id=req.program_id,
        cost_usd=req.cost_usd,
        message=(
            f"Synthetic enrollment confirmed ({code}) for '{req.program_title}' "
            f"({req.commitment_hours}h, ${req.cost_usd:.2f} USD)."
        ),
    ).model_dump()
