# RemNote Graph RAG | AI Practice System

[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%E2%80%933.13-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-7DBCFF.svg)](https://github.com/langchain-ai/langgraph)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Knowledge_Graph-FF8DF2.svg)](https://developers.llamaindex.ai/python/framework/)
[![Reflex](https://img.shields.io/badge/Reflex-Web_Framework-6A5ACD.svg)](https://reflex.dev/)
[![Google Cloud Run](https://img.shields.io/badge/Google_Cloud_Run-Deployment-1A73E8.svg)](https://cloud.google.com/run)

A learning and technical interview practice app for developers working with a personal [RemNote](https://www.remnote.com) knowledge base. It turns exported notes into searchable evidence and a concept graph, then supports explanations, web research, guided practice, and interactive graph exploration through chat.

## [Try the live demo ↗](https://remnote-graph-rag-frontend-et6s3zquja-ew.a.run.app/)

Start with a sample prompt, then explore a concept map and inspect its sources.

![Chat welcome screen](app/assets/welcome_screen.png)

The backend uses Python, [LangGraph](https://github.com/langchain-ai/langgraph), and [LlamaIndex](https://developers.llamaindex.ai/python/framework/). The web interface uses [Reflex](https://github.com/reflex-dev/reflex) and a local [React](https://react.dev/) workspace for interactive concept maps. [Plotly](https://plotly.com/) remains available for offline graph exports and historical trace decoding. Storage adapters support local files, [Redis](https://redis.io/), [Pinecone](https://www.pinecone.io/), [MongoDB](https://www.mongodb.com/), [Neo4j](https://neo4j.com/), and [Memgraph](https://memgraph.com/). Deployment uses [Google Cloud Run](https://cloud.google.com/run).

The default LLM pipeline uses [OpenRouter](https://openrouter.ai/) `openrouter/free` automatic routing; the pipeline selector retains [Ollama](https://ollama.com/library?sort=newest) `ollama` as a compatibility alias.

```mermaid
flowchart LR
    A[RemNote exports and artifacts] --> B[Offline parsing and graph preparation]
    B --> C[Prepared evidence and graph stores]
    D[Reflex chat] --> E[LangGraph agents]
    E --> C
    E --> F[Tavily web research]
    E --> G[Answers, Mentor practice, interactive concept maps]
    G --> D
```

Preparation runs ahead of serving; application startup loads prepared storage. Analyst retrieval defaults to `legacy_vector_context`; Visualizer retrieval uses `optimized`. The default stores combine local files, Redis, Pinecone, and MongoDB. See the [architecture and configuration](docs/project_overview.md) for decisions, active prompts, optional backends, and limitations. Knowledge searches use explicit named-topic or in-scope broad policies; broad mode does not guarantee that every retrieved result is relevant. The assistant asks for clarification when the router marks a request ambiguous and proposes an automatic lookup.


<details>
<summary><strong>View additional interface examples</strong></summary>

![Knowledge graph](app/assets/visualization.png)
![Research response](app/assets/research.png)
![Practice session](app/assets/mentor.png)

</details>

## Running locally

Install the project dependencies using [uv](https://docs.astral.sh/uv/) and configure the required environment variables as described in the [project documentation](docs/project_overview.md).

```bash
uv sync --locked --group dev --group evaluation
```

Ensure that the configured services are running and accessible, including the required databases, knowledge stores, and LLM provider. The application expects prepared knowledge-graph and retrieval data.

Start the application:

```bash
uv run reflex run
```

The frontend is typically available at `http://localhost:3000`, with the backend at `http://localhost:8000`.

Chat metrics and sampled LangSmith diagnostics are off by default. The optional
devcontainer `monitoring` profile provides local Prometheus and Grafana on
`http://127.0.0.1:3002`. See the [chat observability runbook](docs/chat_observability.md)
for setup, the dashboard and alert, and a synthetic smoke test.

**Optional — run offline regression checks:**

```bash
uv run --no-sync python scripts/check_offline.py
```

Run these checks from a checkout without a `.env` file. They use synthetic data and mocked model calls without requiring external services or provider API requests.

For detailed setup instructions, service configuration, and available testing options, see the [project documentation](docs/project_overview.md).


## Evaluation results

Open the [standalone evaluation dashboard](reports/evaluation/evaluation-report.html) in a browser to explore saved application trials, case timelines, and component studies offline. The [evaluation overview](reports/evaluation/README.md) links to the [dated reports](reports/evaluation/index.md) and the [dashboard regeneration workflow](docs/full_evaluation_report_runbook.md#regenerate-the-evaluation-dashboard).

The August and October 2026 reports describe their recorded versions. August recorded 6 / 12 imported-trace passes and 10 / 15 live passes. October recorded 10 / 12 completed live passes, two failures, and three interrupted executions out of 15 planned. These are deterministic contract results, not answer-quality scores. October judge quality is unavailable after one HTTP 429; three other eligible assessments were unstarted.

The [separate optimization experiment](reports/evaluation/experiments/README.md) compares retrieval variants and does not supply system-evaluation scores.

WP4 qualified direct Groq controller calls in an opt-in evaluation path. The mixed-provider panel improved matched median response time but missed the useful-delivery and answer-tail safeguards. The default pipeline remains OpenRouter with Analyst v6. [Runtime evaluation](docs/runtime_evaluation.md#wp4-mixed-provider-evaluation)

Run a suite with `python scripts/evaluate.py {retrieval,offline,live,judge,tasks}`.
The full WP3D learner baseline has a separate guarded launcher at
`python -m scripts.run_wp3d_baseline`. Its offline preview constructs no
requests. Collection requires a reviewed v5 benchmark, exact owner grant,
fresh key-scoped free-request evidence and a verified fixed serving route.
A separate, opt-in metadata helper can populate the approved quota slots.
An independently approved same-day trial plan and each one-use grant can bind
a daily ceiling of 360 while keeping 120 reservations per run. Historical
unmarked approvals retain both ceilings at 120.
The guarded adapter verifies the outgoing fixed route, stops on a positive
serving contradiction or explicit HTTP/SSE 429, and retains provider reservations.
Hosted deployment metadata is optional for the WP3D fixed-route evidence policy.
A reviewed private transfer-policy digest binds the same exact model-input
masking to the application baseline and subsequent WP4 comparisons.
Retrospective semantic assessment uses saved application artifacts and
`python -m backend.evaluation.semantic_pilot`. The command supports local
fixture replay and a separately approved hosted pilot for the ten pinned
Trial 2 selections. The hosted pilot uses its own private resumable ledger.
[Full baseline and replay](docs/full_evaluation_report_runbook.md#full-wp3d-learner-baseline) ·
[Offline candidate preparation and pairing](docs/full_evaluation_report_runbook.md#prepare-an-analyst-retrieval-candidate-offline)
The `tasks` command runs the 12-task, 20-submit scripted learner suite without
provider calls. Learner fallback checks distinguish verified empty results from
reviewed inadequate evidence. Use `python scripts/evaluate.py tasks --read-run RUN_DIR`
to verify and rebuild a saved learner-task report.
[Learner task review](backend/evaluation/cases/tasks/tasks_review.md)

Explicit local-only instructions keep the current turn on the local path.
Conditional source preferences allow web fallback after a completed local
miss. A failed local lookup can deliver a technical notice while counting as
a service failure and failing the learner task delivery check.
[Runtime routing and delivery](docs/runtime_evaluation.md#runtime-routing-and-knowledge-search-boundaries)

Generated application runs save their selected task suite. The default generated
suite uses the delivered Mamba map to select the architectural follow-up.
Dedicated evaluations capture private retrieval diagnostics by default for
approved review turns. Declared saved judgments can use verified Analyst inputs
within an approved context budget.
[Generated runs and private review](docs/full_evaluation_report_runbook.md#review-one-case-privately)

For saved retrieval, runtime, and judge comparisons, use
`python scripts/build_evaluation_report.py RUN_A [RUN_B] --output-dir REPORT_DIR`
after collection writes the manifests. That command accepts run directories or
exact manifest paths. Prepared retrieval uses the selected storage manifest to verify
reviewed relevance labels. Use `--declaration DECLARATION.json` to evaluate an
explicit, verified treatment in a prepared retrieval, runtime, or judge pair.
The V2 declaration can reuse a registered full baseline for a predeclared
candidate subset with matched controls.
[Offline fixture and archive recipes](docs/full_evaluation_report_runbook.md)

Controlled live evaluations use a fresh output directory and keep a private checkpoint of completed observations if a batch stops. Cases requiring web research need `--allow-tavily` and a positive `--max-web-attempts`. [Runtime evaluation guide](docs/runtime_evaluation.md#commands)

| Documentation | Purpose |
| --- | --- |
| [Project overview](docs/project_overview.md) | Architecture, configuration and offline checks |
| [Data pipeline runbook](docs/optimized_pipeline_runbook.md) | Preparing storage and starting the app |
| [Evaluation evidence](reports/evaluation/README.md) | Dashboard, historical results and methodology |
