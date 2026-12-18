"""Persistent SQLite TF-IDF knowledge base and PII-scrubbed learner memory store."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data_ai_coach.observability.pii_redaction import redact_text
from data_ai_coach.schemas.models import LearnerSkillProfile

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")

SEED_DATA_AI_CONCEPTS: list[dict[str, Any]] = [
    {
        "doc_id": "DA-NL2SQL-01",
        "domain": "conversational_analytics_nl2sql",
        "title": "Governed Conversational Analytics & NL2SQL over Semantic Layers",
        "skill_level": "intermediate",
        "summary": (
            "Instead of prompting an LLM to generate raw SQL directly against hundreds of "
            "unnormalized warehouse tables, route business questions through a governed semantic "
            "layer (metrics, dimensions, join paths, row-level security). The model selects "
            "governed fields and filters while the semantic engine compiles deterministic SQL."
        ),
        "key_patterns": [
            "Bind natural-language terms to certified metrics and business glossaries",
            "Separate intent parsing from deterministic SQL compilation",
            "Validate generated SQL with EXPLAIN / dry-run before execution",
        ],
        "common_pitfalls": [
            "Fan-out join bugs when LLMs infer many-to-many joins without semantic metadata",
            "Inconsistent KPI definitions across ad-hoc SQL prompts (e.g., gross vs. net revenue)",
        ],
    },
    {
        "doc_id": "DA-NL2SQL-02",
        "domain": "conversational_analytics_nl2sql",
        "title": "Reducing SQL Hallucinations with Schema Linking & Few-Shot Golden Queries",
        "skill_level": "beginner",
        "summary": (
            "High-accuracy NL2SQL relies on retrieving only the relevant table DDLs, column "
            "descriptions, sample values, and 3-5 verified SQL examples matching the user's intent "
            "before generating a query, followed by automated syntax and cost dry-run checks."
        ),
        "key_patterns": [
            "Retrieve top-k relevant tables and column value samples via metadata search",
            "Enforce read-only execution and byte-scanned query limits on warehouse jobs",
            "Return structured error diagnostics so the agent can self-correct invalid columns",
        ],
        "common_pitfalls": [
            "Stuffing entire warehouse schemas into the prompt, causing context rot and higher cost",
            "Allowing unbounded SELECT * queries without partition filters or row limits",
        ],
    },
    {
        "doc_id": "DA-RAG-01",
        "domain": "rag_vector_search",
        "title": "Hybrid Vector & Structured SQL Retrieval for Enterprise Data",
        "skill_level": "intermediate",
        "summary": (
            "Enterprise analytics often blends unstructured text (support tickets, product docs, "
            "runbooks) with structured warehouse metrics. Hybrid retrieval combines vector cosine "
            "similarity with relational SQL filters (date range, region, product line) and "
            "Reciprocal Rank Fusion (RRF) for high precision."
        ),
        "key_patterns": [
            "Store embeddings alongside structured metadata columns for pre-filtering",
            "Combine dense vector similarity with keyword/BM25 lexical scoring via RRF",
            "Attach source document IDs and timestamps so answers include verifiable citations",
        ],
        "common_pitfalls": [
            "Vector-only search missing exact SKU codes, error IDs, or metric names",
            "Stale embeddings when source tables update without incremental re-indexing",
        ],
    },
    {
        "doc_id": "DA-RAG-02",
        "domain": "rag_vector_search",
        "title": "Chunking Strategies & Evaluation for Data Documentation RAG",
        "skill_level": "beginner",
        "summary": (
            "Effective RAG over data dictionaries, SQL runbooks, and BI guides uses structure-aware "
            "chunking (preserving table headers, markdown sections, and code blocks) with small "
            "overlap, measured continuously with retrieval recall@k and faithfulness metrics."
        ),
        "key_patterns": [
            "Split by logical section headings rather than arbitrary character boundaries",
            "Inject table/dataset title into every chunk header for self-contained retrieval",
            "Evaluate retrieval precision and answer groundedness separately",
        ],
        "common_pitfalls": [
            "Splitting SQL queries or schema tables mid-block so column meanings are lost",
            "Retrieving too many low-relevance chunks that dilute the model's reasoning window",
        ],
    },
    {
        "doc_id": "DA-SEM-01",
        "domain": "semantic_layers_knowledge_graphs",
        "title": "Knowledge Catalogs, Semantic Models & Context Graphs for AI Agents",
        "skill_level": "intermediate",
        "summary": (
            "A governed knowledge catalog links datasets, tables, glossary terms, business owners, "
            "and lineage edges into a traversable context graph. AI agents query this metadata "
            "graph first to discover authoritative tables and approved business definitions."
        ),
        "key_patterns": [
            "Model entities, metrics, synonyms, and lineage edges explicitly in a catalog",
            "Traverse catalog relationships before querying raw warehouse tables",
            "Propagate policy tags and data classification labels into agent guardrails",
        ],
        "common_pitfalls": [
            "Pointing agents at raw staging schemas instead of certified curated marts",
            "Leaving business glossary terms unlinked from physical columns",
        ],
    },
    {
        "doc_id": "DA-SEM-02",
        "domain": "semantic_layers_knowledge_graphs",
        "title": "AI-Assisted Metadata Curation & Data Lineage Enrichment",
        "skill_level": "advanced",
        "summary": (
            "LLMs accelerate catalog adoption by drafting table/column descriptions from SQL "
            "transformations and sample profiles, while keeping human data stewards in the loop "
            "to approve certified definitions before publishing."
        ),
        "key_patterns": [
            "Generate draft column descriptions from dbt/SQL lineage plus PII-scrubbed stats",
            "Require steward review (HITL) before marking metadata assets as certified",
            "Detect undocumented breaking schema changes automatically in CI",
        ],
        "common_pitfalls": [
            "Auto-publishing unverified LLM descriptions that fabricate business rules",
            "Sending raw PII row samples to external LLMs during metadata profiling",
        ],
    },
    {
        "doc_id": "DA-DE-01",
        "domain": "data_engineering_ai_pipelines",
        "title": "Unstructured-to-Structured Extraction in AI Data Pipelines",
        "skill_level": "intermediate",
        "summary": (
            "Modern ELT pipelines invoke LLMs with strict JSON/Pydantic output schemas to extract "
            "structured entities, sentiment, and classifications from PDFs, call transcripts, and "
            "logs directly into analytical warehouse tables at scale."
        ),
        "key_patterns": [
            "Enforce strict schema validation (Pydantic/JSON Schema) on every extracted record",
            "Use batch inference and fast-tier models (Flash-Lite) for high-volume row enrichment",
            "Route low-confidence or schema-failing rows to a dead-letter quarantine table",
        ],
        "common_pitfalls": [
            "Calling large reasoning models row-by-row synchronously, causing runaway cost",
            "Omitting idempotency keys or prompt versioning when backfilling warehouse partitions",
        ],
    },
    {
        "doc_id": "DA-DE-02",
        "domain": "data_engineering_ai_pipelines",
        "title": "AI-Powered Data Quality, Anomaly Detection & Pipeline Triage",
        "skill_level": "advanced",
        "summary": (
            "Combine deterministic statistical checks (freshness, null-rate, volume drift, "
            "uniqueness) with LLM root-cause agents that inspect upstream SQL diffs and lineage "
            "logs to draft incident summaries and remediation PRs."
        ),
        "key_patterns": [
            "Keep anomaly detection deterministic; use LLMs for root-cause synthesis and triage",
            "Correlate failing pipeline runs with recent git/SQL model commits and lineage",
            "Gate automated backfills or DDL repairs behind explicit human approval",
        ],
        "common_pitfalls": [
            "Replacing deterministic schema/contract tests with non-deterministic LLM checks",
            "Alert fatigue from unprioritized anomalies lacking downstream BI impact context",
        ],
    },
    {
        "doc_id": "DA-ADK-01",
        "domain": "data_agents_adk",
        "title": "Multi-Agent Orchestration Patterns for Data & Analytics Workflows (ADK)",
        "skill_level": "intermediate",
        "summary": (
            "Production data agents combine deterministic workflow orchestration with specialized "
            "LLM agents: ParallelAgent for concurrent metadata/SQL/news lookup, LoopAgent for "
            "planner-critic quality verification, and SequentialAgent for ordered execution."
        ),
        "key_patterns": [
            "Route cheap concurrent lookup tasks to Flash-Lite and deep critique/planning to Pro",
            "Pass typed outputs between stages via session state keys (output_key)",
            "Wrap high-stakes writes, cost commitments, or DDL changes in ADK HITL confirmation",
        ],
        "common_pitfalls": [
            "Building one monolithic prompt with 25 tools instead of focused specialist sub-agents",
            "Unbounded reflection loops without max_iterations or explicit escalation exit tools",
        ],
    },
    {
        "doc_id": "DA-ADK-02",
        "domain": "data_agents_adk",
        "title": "Session State, Context Compaction & Cross-Session Memory for Data Agents",
        "skill_level": "advanced",
        "summary": (
            "Long analytical sessions accumulate large query results and tool payloads. Pair "
            "persistent DatabaseSessionService with ADK EventsCompactionConfig, ContextCacheConfig, "
            "and async background memory consolidation so agents stay fast and remember user preferences."
        ),
        "key_patterns": [
            "Persist sessions in SQLite/PostgreSQL so pause/resume survives container restarts",
            "Compact older turns while retaining recent tool outputs verbatim",
            "Consolidate durable user facts asynchronously in after_agent_callback",
        ],
        "common_pitfalls": [
            "Returning raw 10,000-row query dumps into LLM context instead of bounded summaries",
            "Storing raw PII in long-term memory banks without redaction",
        ],
    },
    {
        "doc_id": "DA-GOV-01",
        "domain": "mlops_evals_governance",
        "title": "Golden Evaluation Suites & AgentOps CI/CD for Data AI Systems",
        "skill_level": "intermediate",
        "summary": (
            "Reliable Data & AI agents require versioned golden datasets testing both final "
            "answer quality and tool-call trajectory (did the agent check the semantic catalog "
            "first, handle errors gracefully, and respect HITL limits?) inside automated CI."
        ),
        "key_patterns": [
            "Track tool_trajectory_avg_score alongside response accuracy and latency budgets",
            "Run deterministic offline tool/guardrail/eval regression checks on every pull request",
            "Version prompts, model tiers, and golden eval sets together in Git",
        ],
        "common_pitfalls": [
            "Relying solely on manual 'vibe checks' before deploying prompt or model upgrades",
            "Testing only happy paths while ignoring invalid inputs, empty results, and injections",
        ],
    },
    {
        "doc_id": "DA-GOV-02",
        "domain": "mlops_evals_governance",
        "title": "Data Privacy, PII Redaction, Prompt-Injection Guardrails & OTel Tracing",
        "skill_level": "beginner",
        "summary": (
            "Enterprise Data AI systems enforce defense-in-depth via ADK plugins: scrub PII "
            "(emails, SSNs, cards, API keys) before logs or memory writes, block prompt injections "
            "and unsafe overrides before model calls, and emit correlated OpenTelemetry traces."
        ),
        "key_patterns": [
            "Log paired Intent and Outcome structured JSON records linked by action_id and trace_id",
            "Apply deterministic policy caps in before_tool_callback rather than relying on prompts",
            "Use Google Cloud Secret Manager and least-privilege IAM service accounts via Terraform",
        ],
        "common_pitfalls": [
            "Using bare print() statements that leak unredacted user parameters to stdout",
            "Hardcoding API keys or granting broad Owner/Editor roles to agent runtime identities",
        ],
    },
]


def _tokenize(text: str) -> list[str]:
    """Tokenizes lowercase alphanumeric/underscore terms for TF-IDF similarity."""
    return _TOKEN_RE.findall(text.lower())


class PersistentKnowledgeStore:
    """SQLite-backed vector knowledge store + cross-session learner profile/episodic DB."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or os.getenv("KNOWLEDGE_DB_PATH", "./data_ai_coach_knowledge.db")
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_concepts_if_empty()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS concept_knowledge (
                    doc_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    title TEXT NOT NULL,
                    skill_level TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    key_patterns_json TEXT NOT NULL,
                    common_pitfalls_json TEXT NOT NULL,
                    term_freq_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS learner_profiles (
                    learner_id TEXT PRIMARY KEY,
                    profile_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS episodic_learning_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    learner_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    memory_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def _seed_concepts_if_empty(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM concept_knowledge").fetchone()[0]
            if count > 0:
                return
            for doc in SEED_DATA_AI_CONCEPTS:
                corpus_text = " ".join(
                    [
                        doc["domain"].replace("_", " "),
                        doc["title"],
                        doc["skill_level"],
                        doc["summary"],
                        " ".join(doc["key_patterns"]),
                        " ".join(doc["common_pitfalls"]),
                    ]
                )
                tf = dict(Counter(_tokenize(corpus_text)))
                conn.execute(
                    """
                    INSERT INTO concept_knowledge (
                        doc_id, domain, title, skill_level, summary,
                        key_patterns_json, common_pitfalls_json, term_freq_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc["doc_id"],
                        doc["domain"],
                        doc["title"],
                        doc["skill_level"],
                        doc["summary"],
                        json.dumps(doc["key_patterns"]),
                        json.dumps(doc["common_pitfalls"]),
                        json.dumps(tf),
                    ),
                )

    def search_concepts(
        self,
        query: str,
        domain_filter: str | None = None,
        skill_level: str | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Performs persistent TF-IDF cosine-similarity search across Data & AI concepts."""
        with self._connect() as conn:
            if domain_filter:
                rows = conn.execute(
                    "SELECT * FROM concept_knowledge WHERE domain = ?",
                    (domain_filter,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM concept_knowledge").fetchall()

        if not rows:
            return []

        docs_tf = [json.loads(row["term_freq_json"]) for row in rows]
        doc_count = len(rows)
        df: Counter[str] = Counter()
        for tf in docs_tf:
            for term in tf:
                df[term] += 1

        def _idf(term: str) -> float:
            return math.log((1 + doc_count) / (1 + df.get(term, 0))) + 1.0

        query_terms = _tokenize(query)
        if domain_filter:
            query_terms.extend(_tokenize(domain_filter.replace("_", " ")))
        query_tf = Counter(query_terms)
        query_vec = {t: cnt * _idf(t) for t, cnt in query_tf.items()}
        query_norm = math.sqrt(sum(v * v for v in query_vec.values())) or 1.0

        scored: list[tuple[float, sqlite3.Row]] = []
        for row, tf in zip(rows, docs_tf):
            doc_vec = {t: cnt * _idf(t) for t, cnt in tf.items()}
            doc_norm = math.sqrt(sum(v * v for v in doc_vec.values())) or 1.0
            dot = sum(query_vec.get(t, 0.0) * val for t, val in doc_vec.items())
            cosine = dot / (query_norm * doc_norm)
            level_bonus = 0.08 if skill_level and row["skill_level"] == skill_level else 0.0
            score = min(1.0, round(cosine + level_bonus, 4))
            scored.append((score, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[dict[str, Any]] = []
        for score, row in scored[:top_k]:
            results.append(
                {
                    "doc_id": row["doc_id"],
                    "domain": row["domain"],
                    "title": row["title"],
                    "skill_level": row["skill_level"],
                    "summary": row["summary"],
                    "key_patterns": json.loads(row["key_patterns_json"]),
                    "common_pitfalls": json.loads(row["common_pitfalls_json"]),
                    "similarity_score": score,
                }
            )
        return results

    def upsert_learner_profile(self, profile: LearnerSkillProfile) -> dict[str, Any]:
        """Persists a PII-scrubbed learner skill profile across sessions."""
        now = datetime.now(timezone.utc).isoformat()
        clean_profile = profile.model_copy(
            update={
                "display_name": redact_text(profile.display_name),
                "completed_topics": [redact_text(t) for t in profile.completed_topics],
                "preferred_stack": redact_text(profile.preferred_stack),
            }
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO learner_profiles (learner_id, profile_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(learner_id) DO UPDATE SET
                    profile_json = excluded.profile_json,
                    updated_at = excluded.updated_at
                """,
                (clean_profile.learner_id, clean_profile.model_dump_json(), now),
            )
        return clean_profile.model_dump()

    def get_learner_profile(self, learner_id: str) -> dict[str, Any] | None:
        """Retrieves a persisted learner skill profile plus recent episodic learning logs."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT profile_json, updated_at FROM learner_profiles WHERE learner_id = ?",
                (learner_id,),
            ).fetchone()
            memories = conn.execute(
                """
                SELECT session_id, memory_summary, created_at
                FROM episodic_learning_memories
                WHERE learner_id = ?
                ORDER BY id DESC
                LIMIT 5
                """,
                (learner_id,),
            ).fetchall()

        if row is None:
            return None

        data = json.loads(row["profile_json"])
        data["updated_at"] = row["updated_at"]
        data["recent_learning_notes"] = [
            {
                "session_id": m["session_id"],
                "summary": m["memory_summary"],
                "created_at": m["created_at"],
            }
            for m in memories
        ]
        return data

    def append_episodic_memory(
        self,
        learner_id: str,
        session_id: str,
        summary: str,
    ) -> None:
        """Appends a PII-redacted episodic learning note extracted asynchronously."""
        now = datetime.now(timezone.utc).isoformat()
        scrubbed = redact_text(summary)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodic_learning_memories (
                    learner_id, session_id, memory_summary, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (learner_id, session_id, scrubbed, now),
            )
