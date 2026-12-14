# RemNote Graph RAG Project Overview

This document is a concise overview of the current project architecture. It
reflects the current configuration and separates offline preparation, runtime
serving, and evaluation evidence.

For operational commands to run the full parser, LLM post-processing, and final
storage build, see `docs/optimized_pipeline_runbook.md`.

## Purpose

RemNote Graph RAG is a personal learning and technical-interview preparation
system built around a RemNote knowledge base. It turns exported notes and
external artifacts into searchable retrieval chunks, a concept graph, and
interactive graph visualizations, then exposes them through a multi-agent chat
interface.

The application supports five main user experiences:

- Answering questions from the personal knowledge base.
- Falling back to web research when local notes are insufficient.
- Producing structured technical explanations through an Analyst agent.
- Generating focused knowledge-graph visualizations through a Visualizer agent.
- Running interview-style practice through a Mentor agent.

## Architecture At A Glance

```text
RemNote exports + external artifacts
        |
        v
Optimized parser IR + retrieval chunks
        |
        v
LLM post-processing sidecars
  - quality decisions
  - graph extraction
  - concept registry
  - graph projection
        |
        v
Final LlamaIndex storage
  - docstore
  - index store
  - vector store with embedding passages
  - property graph store
        |
        v
LangGraph learner workflow
  - Retriever
  - Researcher
  - Analyst
  - Mentor
  - Visualizer
        |
        v
Reflex web application
```

The project deliberately separates offline data preparation from online user
serving. Expensive parsing, OCR, LLM post-processing, and graph materialization
are run ahead of time. The application runtime loads prepared storage and uses
the configured Analyst and Visualizer retrieval modes to ground agent responses.

## Main Components

| Area | Current modules |
| --- | --- |
| Web UI | `app/app.py`, `app/state.py`, `app/components.py` |
| Workflow orchestration | `backend/workflows/learner.py`, `backend/workflows/learner_reflex.py` |
| Agent models/tools | `backend/workflows/agents/factory.py`, `tools.py`, `schemas.py` |
| Optimized retrieval | `analyst_retrieval.py`, `visualizer_retrieval.py`, `retrieval_access.py` |
| Storage/index access | `backend/knowledge_graph/storage.py`, `indexer.py` |
| Optimized data pipeline | `parser_optimized.py`, `llm_postprocess.py`, `llm_postprocess_runner.py`, `concept_registry.py` |
| Final storage build | `scripts/build_postprocessed_graph_storage.py` |
| Deployment | `deploy/Dockerfile`, `deploy/Dockerfile.frontend`, `.github/workflows/deploy.yml` |

The older parser and graph-index scripts still exist, but the production
optimized path is the parser IR plus LLM sidecar flow documented in the runbook.

## Data And Knowledge Pipeline

The optimized pipeline starts from RemNote Markdown exports under
`data/raw/AI Research`. `RemNoteParserOptimized` converts the notes and parsed
external artifacts into a typed intermediate representation:

- `SourceDocument`
- `RemNoteBlock`
- `ExternalResource`
- `ParsedArtifact`
- `ArtifactGateDecision`
- `RetrievalChunk`

The parser preserves provenance while emitting coherent retrieval chunks. It can
prepare external artifacts through network/OCR work, or reuse reviewed cached
Markdown artifacts when requested.

LLM post-processing then writes sidecar files instead of mutating storage
directly. The current production prompt version is `v1`, using separate quality
and graph passes plus concept resolution. Concept resolution uses a controlled
type set:

```text
CONCEPT, METHOD, MODEL, COMPONENT, FORMULA, PARAMETER,
METRIC, DATASET, TASK, PROBLEM, TOOL, PAPER
```

The final storage builder consumes the optimized IR and sidecars, materializes
postprocessed retrieval chunks, imports concept nodes and semantic relations into
the property graph, creates embedding-sized passage children for retrieval
chunks, embeds those passages and concept nodes, and persists the storage used
by the app. Parent retrieval chunks remain the evidence units shown to agents;
passage nodes are internal vector-search records mapped back to stable parent
chunk IDs.

## Runtime Retrieval

Runtime retrieval is split by user-facing task.

The Analyst tool defaults to `legacy_vector_context`. It uses LlamaIndex's
`VectorContextRetriever` with source text, vector similarity, and bounded graph
traversal, then normalizes and formats the returned evidence for the Analyst
agent. The source-first `AnalystRetrievalPipeline` remains available by setting
`KG_SEARCH_ANALYST_RETRIEVAL_MODE=optimized`; that mode adds passage-to-parent
mapping, quarantine filtering, global source dedupe, reranking, and
source-grounded relation selection.

The Visualizer tool defaults to `VisualizerRetrievalPipeline`. It is
concept-first: it resolves query anchors, retrieves supporting source chunks and
concept candidates, uses passage-aware source support, expands semantic graph
edges, filters noisy or ungrounded relations, and returns the structured result
consumed by the Visualizer node. The application also supports the legacy
vector-context mode, which retains canonical identities and stored evidence
when the retriever provides them. The prepared-retrieval benchmark uses its
independent tuple projection.

The WP4 final-panel configuration opts into source-linked focus after graph
selection. It uses sourced relations to retain named topic branches and keeps
synthetic links within those branches. Ambiguous focus or unresolved comparisons
keep the existing selection. The application default leaves this option disabled.

The optimized pipelines share low-level store access through
`RetrievalStoreAccess`, which centralizes vector-store fallback, graph relation
fallback, docstore lookup, and retrieval health events.

The deterministic retrieval benchmark uses `legacy_vector_context` as the
configured Analyst baseline because that is the application default. Optimized
Analyst retrieval remains an explicit comparison variant. The runner can score
either retrieval implementation against the same reviewed evidence contract;
it records the resolved variant in every case result and run manifest.

## Agent Workflow

The online workflow is a LangGraph `StateGraph` with a central Orchestrator and
five worker agents:

- `Retriever`: decides whether to call knowledge-base search or graph
  visualization retrieval.
- `Researcher`: performs Tavily web research and synthesizes structured findings
  when local retrieval is empty or insufficient.
- `Analyst`: writes grounded technical explanations from retrieved context.
- `Mentor`: conducts interview-style practice using retrieved context as ground
  truth.
- `Visualizer`: emits versioned graph artifacts from retrieved concepts and directed relations.

All worker nodes return to the Orchestrator. The Orchestrator uses deterministic
fast paths when context already implies the next step, and falls back to one
structured-output LLM call for initial routing and broad request-scope
classification. Clearly unrelated requests terminate at the existing end path;
AI/ML-adjacent mathematics, statistics, data, programming, and systems requests
remain in scope. When a validated route marks a request ambiguous and proposes
local or web lookup, the turn ends with a question about the intended technical
context. This includes a Visualizer route that would need to fetch graph evidence.
Routing prompt `v6`
explicitly prioritizes continuing an active Mentor quiz for an answer, hint, or
explanation while allowing the latest request to override stale tutoring context.
This prompt contract does not guarantee a model follows it.

Retriever accepts one validated local tool call. For knowledge searches,
Retriever v7 requires an explicit topic policy. Named searches use one to
three nonempty alias groups with up to three aliases each. Broad searches use
no alias groups and require validated in-scope routing. The named-topic check
uses source text, paths and relations and excludes query and result headers.

Turn-scoped retrieval status distinguishes missing calls, invalid selections
and unusable tool output from completed lookups. A completed text miss can
route to Researcher when the latest user message permits web access. Explicit
local-only instructions gate both model-directed Researcher routes and
post-lookup fallback. Conditional local preferences leave permitted fallback
available. An in-scope, local-only turn directed to Researcher gets one local
lookup. After a completed local-only miss, the learner reports
that adequate local evidence was unavailable. Researcher v6 still receives
the recent conversation and older summary for permitted research.

An explicit visualization request requires the graph tool if the turn reaches
Retriever. A failed graph lookup or a valid structured result with no graph
delivers a map limitation and a next step. Visualizer delivers a structured
artifact when present. A failed Retriever selection or execution carries its
bounded status through completion and is counted as a service failure even
when its notice is delivered. A completed evidence gap retains the excluded
outcome. The Reflex wrapper resets retrieval flags for each submit and uses
the same fallback text for invoke and both streaming paths.
Researcher findings that are blank or marked no relevant information still
set sources exhausted and terminate before Analyst.

## Frontend And Session Experience

The Reflex UI opens on Welcome and switches to Study when a conversation begins.
Study keeps the composer below an independently scrolling reading pane and uses
native drawers for session history and Sources & concepts below 960 px.
The interface supports both themes, streaming responses, real agent status,
Markdown, LaTeX, and Mermaid. Sources & concepts follows the selected response.
Graph renders structured artifacts in the local React Balanced workspace. It
keeps the selected map mounted when the user returns to Study. Graph has its
own session map selector when multiple maps exist. Map view shows the selected
artifact's compact title, which is generated from retrieval queries. Relations
uses “Relations in this map” as its heading. Hovering over or focusing the
subtitle in Map view or the graph result in Study
shows the full query phrases passed to the Visualizer's retrieval tool when the
artifact includes them.
Older maps can open from their compact title. Clear session is available from
Map controls when maps exist and from the session history panel in Study.

The [UI redesign handoff](ui_redesign_handoff.md) records the Reflex–React
boundary, response evidence and execution contracts, cache and snapshot
compatibility, and remaining browser and service-backed verification. The
[Reflex browser checks](../tests/browser/README.md) run the compiled app with
disposable dependencies and deterministic workflow events.

`ReflexLearnerWorkflow` lazily initializes the workflow singleton and streams
events to `AppState`. MongoDB session snapshots restore the current tab's
messages, execution reports, and retained maps. Quick-action cache replay
assigns fresh presentation IDs to the receiving session. Sources & concepts
shows answer-scoped context, while execution details shows the turn's observed
agent invocations and outcome. The live renderer uses structured graph
artifacts. Plotly remains available for offline exports and historical trace
decoding.

The Reflex backend lifespan starts metrics export when `CHAT_METRICS_ENABLED=true`
and the optional `metrics` extra and an explicit `CHAT_METRICS_ENDPOINT` are
available. It defaults to one cumulative OTLP/HTTP metrics export per minute.
Server delivery and execution events can be correlated by opaque turn ID in
structured logs. Sampled, sanitized LangSmith diagnostics require a separate
`WP2_LANGSMITH_ENABLED=true` opt-in and valid settings, with a default 5% root
sample rate when enabled. Both exporters default to off. The devcontainer's
optional `monitoring` profile runs the local Prometheus receiver and Grafana.
[Chat observability runbook](chat_observability.md)

Anonymous browser identity and chat admission are deliberately separate from a
conversation. Reflex stores an opaque UUID `visitor_id` in browser LocalStorage
and a replaceable `session_id` in session storage. Clearing a conversation
rotates the session ID and preserves visitor usage counters. The app invalidates
the active request, drains in-flight writes, and replaces the old snapshot
with a content-free retirement marker that expires on the snapshot TTL.
The marker blocks stale MongoDB upserts for that ID. A browser reload can
restore a turn that finishes while the socket is disconnected. A failed
snapshot read leaves the conversation usable in memory and preserves any
existing snapshot. Anonymous visitor quotas are a cost control. Clearing site
storage creates a new anonymous visitor and bypasses prior visitor quotas.

When `CHAT_LIMITS_SHARED_QUOTAS_ENABLED=true`, MongoDB coordinates admission
across Cloud Run instances. A visitor lease enforces one active turn and a
ten-second cooldown, while two fixed global lease slots bound expensive graph
workflows without reducing Cloud Run's WebSocket concurrency. Provider-backed
turns and provider attempts use atomic, UTC-period-qualified counters. Quick
action cache hits still observe the visitor lease and cooldown but do not charge
visitor daily, global-workflow, Ollama, or Tavily quotas.

Each accepted turn has a request-scoped context carried through LangGraph with
`contextvars`. It bounds logical LLM calls, provider attempts, retries, Tavily
searches, and content sizes without putting mutable counters on the shared
workflow singleton. Content-free usage events retain IDs, timestamps, status,
routes, attempt counts, and token totals for 35 days; prompts, retrieved text,
answers, secrets, and raw provider errors are excluded.

Shared enforcement fails closed when MongoDB is unavailable. The application
exposes `/healthz`, which reports healthy only after the workflow singleton has
initialized and, when shared quotas are enabled, the quota collection is
reachable. Local development leaves shared MongoDB enforcement disabled by
default while retaining per-turn input, workflow, tool, retry, and context
bounds.

## Storage Model

The project uses LlamaIndex storage abstractions with local and remote
implementations:

| Store | Purpose | Code default | Other supported options |
| --- | --- | --- | --- |
| Document store | Retrieval chunks and metadata | Local `SimpleDocumentStore` under `storage` | Redis |
| Index store | LlamaIndex index metadata | Redis | Local `SimpleIndexStore` |
| Vector store | Chunk and concept embeddings | Pinecone | Local `SimpleVectorStore` or Redis |
| Property graph | Concepts, relations, chunk links | Local `SimplePropertyGraphStore` under `storage` | Memgraph or Neo4j |
| Checkpoints/session memory/chat limits | Workflow state, UI memory, atomic counters, leases, and usage telemetry | MongoDB | Process-memory fallback for checkpoints only |

`CustomMemgraphPropertyGraphStore` and `CustomNeo4jPropertyGraphStore` extend
LlamaIndex behavior so graph traversal can include chunk nodes as well as entity
nodes.

The default `StorageSettings()` are mixed: local document storage, Redis index
storage, Pinecone vector storage, local property-graph storage, and MongoDB
checkpoint storage. Environment-backed settings can change connection details,
while entry points and scripts can construct different backend selections
explicitly. Runtime serving is load-only: storage migration, index construction,
and embedding backfill belong to offline scripts.

## Models, Prompts, And Configuration

Model configuration is centralized in `backend/configs/models.py`.

- Default selector: `LLM_PIPELINE=ollama`, retained as a compatibility alias.
  Its active provider is **OpenRouter**, with `openrouter/free` for Orchestrator,
  Retriever, both Researcher stages, Analyst, and Mentor.
- `openrouter/free` selects models automatically; it is not a fixed model
  identity. A configured route and an observed response model are separate
  provenance. Missing observed identities remain unknown.
- OpenRouter role limits are Orchestrator 2,048, Retriever 512, Researcher
  tools 1,024 / structured synthesis 4,096, Analyst 8,192, and Mentor 4,096
  output tokens, with a 120-second request timeout. Analyst and Mentor request
  reasoning effort `low`; provider behavior can depend on the routed model.
- Optional pipeline: `LLM_PIPELINE=vllm`, using OpenAI-compatible endpoints with
  Google Cloud Run ID-token authentication.
- Embedder: local HuggingFace model configured by `EMBEDDER_MODEL_PATH`.
- Optimized Analyst reranker: local Qwen reranker configured by
  `RERANKER_MODEL_PATH` and used through `sentence-transformers` CrossEncoder
  when optimized Analyst retrieval is selected.

Current prompt selections:

| Role / purpose | Default OpenRouter (`ollama` selector) | Optional `vllm` pipeline |
| --- | --- | --- |
| Orchestrator routing | `v6` | `v6` |
| Orchestrator offline/legacy graph indexing | `v2` | `v2` |
| Retriever | `v7` | `v7` |
| Researcher | `v6` | `v6` |
| Analyst | `v6` | `v4` |
| Mentor | `v4` | `v4` |
| LLM postprocess quality/graph | `v1` | `v1` |
| Concept resolution | `v1` | `v1` |

Analyst `v7` and `v8` remain in the prompt registry for reproducibility. The
guarded application comparison of `v6` and `v7` was inconclusive for both
latency adoption decisions. The fixed-input `v8` candidate missed a technical
accuracy safeguard. The owner also preferred the educational depth of `v6`
during manual use.

Search behavior is configured in `backend/configs/search.py`. The Analyst
defaults to `legacy_vector_context`, while the Visualizer defaults to
`optimized`. The optimized Analyst mode is opt-in. When it is enabled, its
reranker defaults to `sentence_transformers` and can be disabled or switched to
an Ollama LLM rerank mode through configuration.

## Deployment

The main deployment path is Google Cloud Run:

- Backend image: Reflex backend-only service on port `8000`.
- Frontend image: static Reflex export served by Caddy on port `8080`.
- GitHub Actions builds both images and deploys them to Cloud Run.
- Retrieval models are downloaded from a Cloud Storage bucket into the Docker
  build context and copied into `/app/models`.

The backend container sets offline HuggingFace flags and default model paths:

```text
EMBEDDER_MODEL_PATH=/app/models/all-MiniLM-L6-v2
RERANKER_MODEL_PATH=/app/models/Qwen3-Reranker-0.6B
```

Cloud runtime secrets and environment variables configure Redis, Pinecone,
Memgraph, MongoDB, OpenRouter, Tavily, and LangSmith. Ollama remains available
for explicitly selected offline post-processing and reranking paths.

The deployment definitions are [the standard Cloud Run workflow](../.github/workflows/deploy.yml)
and [the optional vLLM workflow](../.github/workflows/deploy-vllm.yml). Provision an
Artifact Registry repository, Workload Identity Federation, build/runtime service
accounts, and the credentials/environment variables referenced by those workflows.
The standard workflow deploys the backend and static frontend separately; the
vLLM workflow additionally hosts a model service with the necessary invoker role.
Selected databases must already contain the migrated data. Cloud deployments do
not require a remote graph or document database when the corresponding local
adapters are selected. Deployment is separate from the offline quality workflow.

## Setup And Offline Checks

Use Python 3.11 (the dependency contract supports `>=3.11,<3.14`) and uv
**0.12.3**, pinned by `pyproject.toml`. Provision the locked dependencies before
running the checks; installation downloads packages and is separate from offline
test execution:

```bash
uv sync --locked --group dev --group evaluation
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync python scripts/check_offline.py
```

Run these from a clean checkout without a `.env`, credentials, `data/`,
`storage/`, or downloaded `models/`. The default suite uses synthetic chunks,
graphs, traces, and provider responses. Retrieval/storage tests replace embeddings
with mocks or in-memory implementations; model factory and provenance tests use
fake providers and never assess live answer quality. The offline harness clears
inherited environment and credentials, isolates user/model caches, disables
tracing and model downloads, and denies and records Python socket attempts
before imports, including child Python processes.
`--no-sync` prevents uv from resolving or downloading dependencies during checks.
Hosted CI additionally uses an isolated network namespace for system-wide denial;
a local harness run establishes Python socket denial. Hosted CI results remain
unverified until an actual workflow run is inspected.

Generated Reflex evaluation persists its selected suite and uses v5 for the
Mamba map follow-up by default. Approved private case review can retain
retrieval diagnostics and make exact saved Analyst context eligible for a
declared judgment. The scripted task default remains v3.
[Runtime evaluation guide](runtime_evaluation.md#private-application-evidence)

The prepared-storage smoke tests are a separate integration boundary: they need
a compatible final storage snapshot and a local embedding model, and are marked
`local_assets`. The default harness skips them with explicit reasons. After
separately provisioning the required local assets and integration configuration,
run them directly outside the offline harness:

```bash
uv run --no-sync pytest -q -ra tests/test_retrieval_storage_smoke.py --run-local-assets
```

The offline harness blocks private assets and clears integration configuration,
so passing `--run-local-assets` to it cannot run these integration checks.
Real Redis, Pinecone, MongoDB, Neo4j/Memgraph, OpenRouter, and Tavily behavior is
not established by the offline suite. Starting the app or running a
prepared-storage benchmark requires those selected dependencies; the basic
application is not a zero-setup fixture demo.

For application use, provision the selected stores and model credentials, then
follow [the pipeline runbook](optimized_pipeline_runbook.md#running-the-app-locally).
The default runtime needs `OPENROUTER_API_KEY`, prepared local document/property
graph files, Redis index storage, Pinecone vectors, and MongoDB for checkpoint
and session services. Tavily credentials are needed for web fallback.
Remote document and graph databases are optional adapter choices; local/Redis
vector storage and local index storage are also supported by explicit settings.
Runtime serving does not build or migrate storage.

## Testing And Evaluation

The project now has a focused regression suite covering the optimized parser,
LLM post-processing, concept resolution, final storage materialization, Analyst
retrieval, Visualizer retrieval, retrieval evidence formatting, model settings,
workflow routing, and storage smoke behavior.

Notable test areas:

- Parser chunking, external artifact handling, and three-source parser
  regression.
- LLM postprocess defaults, sidecar writing, prompt contracts, concept
  canonicalization, alias hygiene, cluster bounds, and concept-resolution-only
  reruns.
- Final storage metadata, graph import, and vector metadata safety.
- Embedding passage splitting and parent-chunk mapping for retrieval.
- Analyst and Visualizer retrieval scoring, grounding, dedupe, budgets, and
  fallback behavior.
- Workflow scope routing, named-topic adequacy, web exhaustion, fallback
  priority, and optimized-vs-legacy retrieval selection.

Graph RAG evaluation preserves two specialized executors. The retrieval
runner in `scripts/evaluate_retrieval_pipeline.py` scores prepared-storage
chunks, concepts, relations, forbidden evidence, and Visualizer graph shape.
Optional storage-versioned human labels add deterministic Analyst Context
Precision@10 and Context Recall; missing labels remain `N/A`. Its default
baseline is `legacy_vector_context` for Analyst and `optimized` for
Visualizer, while optimized Analyst is an explicit comparison.

The trace-first runtime evaluator in
`backend/evaluation/runtime_evaluation.py`, with the controlled headless
adapter in `backend/evaluation/runtime_live.py`, normalizes exported LangSmith
traces or live workflow events into bounded records. It checks routing, tools,
fallback, modality, graph validity, termination, classified failures, loops,
tokens, provider attempts, and latency. Functional gates remain separate from
report-only efficiency limits and optional semantic judges.
Unmet semantic prerequisites are skipped/N/A; provider/parser/schema failures
remain execution errors. Claim faithfulness uses a compact 4,096-token
structured contract while Boolean judges use 512 tokens. Judge provider/model
selection is explicit and separate from runtime Analyst configuration. Live and
judge evaluation use a separate persistent request guard shared across worktrees.
It enforces an operator-supplied daily ceiling, current quota observation,
headroom and per-invocation limits before dispatch. See the
[evaluation request guard](runtime_evaluation.md#evaluation-request-guard).
The historical accounting remains separate. Production index storage defaults
to Redis; the evaluation runbook describes the explicit local index option.

Use `scripts/evaluate.py` to select prepared retrieval, offline trace replay,
controlled live, or saved-input judging. Each executor writes canonical results
and commits one manifest under `data/evaluation` by default. Snapshot-bound
retrieval metrics require a match with the selected prepared-storage manifest.
The offline `scripts/build_evaluation_report.py` command reads one or two
explicit runs and writes a compact JSON and Markdown view. Failed and
interrupted runs remain inspectable. See [the evaluation guide](runtime_evaluation.md),
[generated runtime scenario review](../backend/evaluation/cases/runtime/scenarios_review.md), and
[retrieval contract](../backend/evaluation/cases/retrieval/benchmark_cases.jsonl).

The [published evidence](../reports/evaluation/README.md) is historical and
incomplete. It is retained for inspection, not as a current answer-quality
baseline or a measured graph advantage. Historical semantic errors and skips
remain visible; unmeasured dimensions are unavailable.

## Current Design Boundaries

The project is strongest when expensive data processing is treated as offline
work and the online application only loads prepared storage. The runtime agent
workflow expects that final storage already contains postprocessed retrieval
chunks, concept nodes, semantic relations, and embeddings.

Important boundaries to preserve:

- Parser/data-processing code should produce auditable IR and sidecars, not
  directly decide online retrieval behavior.
- Concept resolution should be conservative; false merges are more damaging than
  duplicate concepts.
- Analyst retrieval should stay source-grounded and relation expansion should
  require evidence from retrieved chunks.
- Parent retrieval chunks should remain the displayed evidence units. Passage
  nodes are an embedding/search implementation detail.
- Visualizer retrieval should produce readable focused graphs, not hide bad
  registry data through aggressive label dedupe.
- Workflow agents should consume formatted context, while retrieval modules own
  store access, reranking, and evidence selection.

## Known Limitations

- The workflow still passes retrieval evidence to generation primarily as
  formatted text, not as a fully typed evidence object.
- Default storage is mixed across local, Redis, Pinecone, and MongoDB backends,
  so every application environment must provide the prepared dependencies selected
  by its effective settings.
- Production-mode secret validation is still limited; some settings have
  development defaults.
- The legacy graph-indexing path remains available to explicit offline scripts,
  but runtime startup fails closed when prepared index storage is missing or
  invalid.
- Scope classification and creation of named-topic requirements rely on the
  existing Orchestrator and Retriever model calls. Their prompt contracts are
  tested and trace-backed runtime scenarios now measure representative behavior,
  but broader stochastic baselines still require reviewed, quota-aware live runs.
- Exact-token adequacy checks intentionally do not infer synonyms. They can only
  enforce aliases supplied by the Retriever and do not establish semantic
  relevance for explicit broad queries with an empty `required_topics` list.
- Long-form Analyst and Mentor calls remain the most latency-sensitive runtime
  components.
- Web research improves the current turn but is not persisted back into the
  knowledge graph.

## Where To Look Next

- `docs/optimized_pipeline_runbook.md`: how to run processing and build final
  storage.
- `docs/runtime_evaluation.md`: offline, live, framework, judge, reliability,
  and scenario-maintenance guidance.
- `tests/`: executable examples of the main current contracts.
