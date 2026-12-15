# RemNote Graph RAG | AI Practice System

[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%E2%80%933.13-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-7DBCFF.svg)](https://github.com/langchain-ai/langgraph)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Knowledge_Graph-FF8DF2.svg)](https://developers.llamaindex.ai/python/framework/)
[![Reflex](https://img.shields.io/badge/Reflex-Web_Framework-6A5ACD.svg)](https://reflex.dev/)
[![Google Cloud Run](https://img.shields.io/badge/Google_Cloud_Run-Deployment-1A73E8.svg)](https://cloud.google.com/run)

A learning and technical interview practice app for developers working with a personal [RemNote](https://www.remnote.com) knowledge base. It turns exported notes into searchable evidence and a concept graph, then supports explanations, web research, guided practice, and interactive graph exploration through chat.

## [Live Demo](https://remnote-graph-rag-frontend-et6s3zquja-ew.a.run.app/) · [Evaluation Dashboard](https://kseniagu.github.io/remnote-graph-rag/)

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

Preparation runs ahead of serving; application startup loads prepared storage. Analyst retrieval defaults to `legacy_vector_context`; Visualizer retrieval uses `optimized`. The default stores combine local files, Redis, Pinecone, and MongoDB. See the [architecture and configuration](docs/project_overview.md) for decisions, active prompts, optional backends, and limitations. Knowledge searches use explicit named-topic or in-scope broad policies; broad mode does not guarantee that every retrieved result is relevant.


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

**Optional — run offline regression checks:**

```bash
uv run --no-sync python scripts/check_offline.py
```

Run these checks from a checkout without a `.env` file. They use synthetic data and mocked model calls without requiring external services or provider API requests.

For detailed setup instructions, service configuration, and available testing options, see the [project documentation](docs/project_overview.md).


## Evaluation and optimization

The evaluation program uses versioned retrieval benchmarks, multi-turn learner
tasks, and registered runs to measure grounding, agent behavior, answer quality,
and delivery. Its controlled comparisons show where better retrieval coverage or
a faster first useful response came with quality or reliability trade-offs.

Browse the [application comparison](https://kseniagu.github.io/remnote-graph-rag/#assessment)
in the hosted dashboard, or download the
[standalone HTML](reports/evaluation/evaluation-report.html) to explore it offline.
See the [evaluation overview](reports/evaluation/README.md) for methodology and
the [historical reports](reports/evaluation/index.md) for earlier results.

The evaluation implementation, observability tooling, and application
experiments are maintained on
[`evaluation-observability`](https://github.com/KseniaGu/remnote-graph-rag/tree/evaluation-observability).
The dashboard describes the configurations studied on that branch. The live
demo follows the application's own release history.

| Documentation | Purpose |
| --- | --- |
| [Project overview](docs/project_overview.md) | Architecture, configuration and offline checks |
| [Data pipeline runbook](docs/optimized_pipeline_runbook.md) | Preparing storage and starting the app |
| [Evaluation evidence](reports/evaluation/README.md) | Dashboard, findings, methodology and historical results |
