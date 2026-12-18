# Data & AI Skills Coach Agent (Google ADK)

A production-patterned, **strictly synthetic** multi-agent **Data & AI Skills Coach** built with the [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/). It helps data practitioners (Data Analysts, BI Developers, Analytics Engineers, Data Engineers, Data Scientists, and Cloud Data Consultants) build practical AI skills across all Data domains by delivering:

1. **Grounded Answers** — conceptual explanations, patterns, and pitfalls retrieved via a persistent SQLite TF-IDF knowledge base.
2. **Hands-On Examples** — curated SQL, Python, LookML/semantic-layer, and ADK code snippets tailored to role and skill level.
3. **Curated Data & AI News** — concise industry updates with practical takeaways for data teams.
4. **Actionable Next Steps** — deterministic, time-budgeted weekly roadmaps verified by an independent Pedagogy Critic loop, plus **Human-in-the-Loop (HITL)** confirmation gates for formal training/voucher enrollments.

---

## Covered Data & AI Domains

| Domain Key | Scope |
| --- | --- |
| `conversational_analytics_nl2sql` | Governed NL2SQL, BI semantic layers, SQL dry-run cost guardrails, schema linking |
| `rag_vector_search` | Hybrid warehouse vector + SQL search, structure-aware chunking, citation grounding |
| `semantic_layers_knowledge_graphs` | Data catalogs, business glossaries, context graphs, lineage-aware metadata curation |
| `data_engineering_ai_pipelines` | Unstructured-to-structured Pydantic ELT, Flash-Lite batch extraction, data quality triage |
| `data_agents_adk` | Multi-agent ADK orchestration (`ParallelAgent`, `LoopAgent`, `SequentialAgent`), HITL & memory |
| `mlops_evals_governance` | Golden trajectory evals, PII/DLP redaction, prompt-injection defense, OTel tracing & IaC |

---

## Multi-Agent Architecture

```mermaid
flowchart TD
    U[Data Practitioner] -->|User Turn| P1[CoachSafetyGuardrailPlugin\nPII Scrub + Prompt Injection + Compaction]
    P1 --> P2[ObservabilityTelemetryPlugin\nOTel Spans + Paired Intent/Outcome JSON Logs]
    P2 --> C[DataAiCoachCoordinator\ngemini-2.5-flash\nPreloadMemoryTool + Profile Tools]
    C -.->|after_agent_callback\nNon-blocking asyncio task| MC[(AsyncMemoryConsolidator\nSQLite + Vertex Memory Bank)]
    C -->|AgentTool| PIPE[DataAiCoachingPipeline\nSequentialAgent]

    subgraph PIPE[DataAiCoachingPipeline]
        direction TB
        PAR[DataAiResearchTeam\nParallelAgent · gemini-2.5-flash-lite]
        PAR --> A1[ConceptExplainerAgent\nsearch_data_ai_concepts]
        PAR --> A2[PracticalExamplesAgent\nfetch_data_ai_code_examples]
        PAR --> A3[AiNewsBriefingAgent\nfetch_data_ai_news_digest]

        A1 & A2 & A3 --> LOOP[RoadmapRefinementLoop\nLoopAgent max_iterations=3 · gemini-2.5-pro]
        LOOP --> B1[NextStepsArchitectAgent\nbuild_data_ai_next_steps_roadmap]
        B1 --> B2[PedagogyCriticAgent\nSelf-Eval + exit_roadmap_refinement_loop]
        B2 -->|score < 8: revise| B1

        LOOP -->|escalate=True| ENR[EnrollmentExecutionAgent\ngemini-2.5-flash\ncommit_training_program_enrollment]
        ENR -->|cost > $100 or hours > 10| HITL{ADK HITL Pause\nrequest_confirmation}
        HITL -->|Human Approves/Rejects| RES[Resume via invocation_id]
    end
```

---

## Quick Start

### 1. Local Setup (with `uv`)
```bash
cp .env.example .env
# Set GEMINI_API_KEY in .env (or configure Vertex AI ADC via GOOGLE_GENAI_USE_VERTEXAI=TRUE)
uv sync --extra dev
```

### 2. Run Linting, Unit Tests & Offline Golden Evals
```bash
uv run ruff check data_ai_coach evals tests
uv run pytest -v
uv run python -m evals.run_evals
```

### 3. Run Interactively with ADK / `agents-cli`
```bash
# Local ADK Web UI
uv run adk web .

# Resumable Python workflow runner with persistent SQLite sessions & HITL
uv run python -m data_ai_coach.workflow_runner

# Optional live ADK golden evals (requires GEMINI_API_KEY or Vertex ADC)
uv run python -m evals.run_evals --live
```

### 4. Provision Cloud Infrastructure & Deploy
```bash
cd infra/terraform
terraform init
terraform plan -var="project_id=<YOUR_GCP_PROJECT_ID>"
terraform apply -var="project_id=<YOUR_GCP_PROJECT_ID>"
```
Deployment configuration is declaratively specified in `agents-cli-manifest.yaml` (pointing to `data_ai_coach.agent:app`, the Terraform-provisioned least-privilege service account, Secret Manager secret, and GCS staging bucket).

---

## Rubric Architecture & Evidence Map (19 Criteria)

| Category | Capability | Implementation Evidence |
| --- | --- | --- |
| **1. Tool & Interface Design** | Rich Google-style tool docstrings & clear contracts | `data_ai_coach/tools/coach_tools.py`, `data_ai_coach/tools/loop_tools.py` |
| | Strict Pydantic v2 input/output validation (`extra="forbid"`) | `data_ai_coach/schemas/models.py` |
| | Guided recovery errors (`GuidedToolError` + `recovery_instructions`) | `_format_validation_error()` in `data_ai_coach/tools/coach_tools.py` |
| | Human-in-the-Loop (HITL) pause/resume for high-impact actions | `commit_training_program_enrollment()` (`request_confirmation`), `ResumabilityConfig(is_resumable=True)`, `data_ai_coach/workflow_runner.py` |
| **2. Context & Memory** | Persistent session storage (SQLite/PostgreSQL) | `build_session_service()` (`DatabaseSessionService`) in `data_ai_coach/memory/session_store.py` |
| | Long-term cross-session memory & `PreloadMemoryTool` | `PreloadMemoryTool()`, `VertexAiMemoryBankService` factory, `PersistentKnowledgeStore` learner profiles |
| | Persistent vector/TF-IDF RAG knowledge store | `PersistentKnowledgeStore` (SQLite TF-IDF over all 6 Data & AI domains) in `data_ai_coach/memory/knowledge_store.py` |
| | Context compaction, prompt caching & async consolidation | `EventsCompactionConfig`, `ContextCacheConfig`, `compact_llm_request_contents()`, `AsyncMemoryConsolidator` (`after_agent_callback`) |
| **3. Orchestration & Logic** | Multi-agent separation (`ParallelAgent`, `SequentialAgent`, `AgentTool`) | `DataAiResearchTeam`, `DataAiCoachingPipeline`, `DataAiCoachCoordinator` in `data_ai_coach/agent.py` |
| | Self-evaluation critic loop with deterministic exit | `RoadmapRefinementLoop` (`LoopAgent`, `max_iterations=3`) + `PedagogyCriticAgent` + `exit_roadmap_refinement_loop` (`escalate=True`) |
| | Cost- and latency-aware model routing + HTTP retries | `ModelRouter` (`flash-lite` / `flash` / `pro`) + `HttpRetryOptions` in `data_ai_coach/config/models.py` |
| | Safety guardrails & domain constitution | `CoachSafetyGuardrailPlugin` (PII scrub, prompt-injection + optional Model Armor, $2,500 hard cap) in `data_ai_coach/guardrails/safety_plugin.py` |
| **4. Observability & Tracing** | Structured JSON logging (zero bare `print()`) | `StructuredJsonFormatter` with trace correlation in `data_ai_coach/observability/logging_config.py` |
| | Paired Intent & Outcome audit logs (`action_id`) | `ObservabilityTelemetryPlugin` in `data_ai_coach/observability/telemetry_plugin.py` |
| | OpenTelemetry tracing (+ optional Cloud Trace export) | `configure_tracing()` in `data_ai_coach/observability/tracing.py` |
| | PII scrubbing (regex + optional Google Cloud DLP) & golden evals | `PiiRedactor` in `data_ai_coach/observability/pii_redaction.py`; `evals/data_ai_coach.evalset.json` & `evals/run_evals.py` |
| **5. Infrastructure & CI/CD** | Terraform IaC with least-privilege IAM & API enablement | `infra/terraform/main.tf`, `variables.tf`, `outputs.tf`, `versions.tf` |
| | Zero hardcoded secrets (Secret Manager + `.env.example`) | `SecretProvider` in `data_ai_coach/config/secrets.py`, `.env.example`, `.gitignore` |
| | Automated CI/CD (lint, tests, golden evals, Terraform validate) | `.github/workflows/ci.yml`, `agents-cli-manifest.yaml` |
