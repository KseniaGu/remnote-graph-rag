# Evaluation runbook

Select a suite with `scripts/evaluate.py`. Retrieve from prepared local storage,
replay saved traces, run explicitly authorized live cases, or judge explicitly
selected saved observations. Once a run is saved, build the report offline from
its directory or `manifest.json`. Each report can show one run or two arms.

Use the repository's installed Python environment. The
[runtime guide](runtime_evaluation.md) covers the named scenarios, current
defaults, and live and judge quota requirements. The
[published evidence](../reports/evaluation/index.md) describes historical runs.

## Offline fixtures

Create a synthetic trace and scenario using the checked-in test fixtures.

```bash
export FIXTURE="$(mktemp -d)"
PYTHONPATH=tests python - <<'PY'
import json
import os
from pathlib import Path

from synthetic_runtime import make_scenario, root_run

out = Path(os.environ["FIXTURE"])
(out / "scenarios.json").write_text(json.dumps([make_scenario().model_dump(mode="json")]))
(out / "trace.json").write_text(json.dumps(root_run()))
PY
python scripts/evaluate.py offline --scenarios "$FIXTURE/scenarios.json" \
  --trace-export "$FIXTURE/trace.json" --output-dir "$FIXTURE/replay"
python scripts/build_evaluation_report.py "$FIXTURE/replay" \
  --output-dir "$FIXTURE/report"
```

For a two-arm example under the socket-denied test runner, use a source-only
checkout without dotenv, private storage, or model assets. Run this command with
the installed project Python.

```bash
export FIXTURE="$(mktemp -d)"
python scripts/check_offline.py -p no:cacheprovider --basetemp "$FIXTURE/results" \
  tests/test_evaluation_pipeline.py -k 'offline_replay or matching'
find "$FIXTURE/results" -path '*/comparison/comparison.json'
```

The matching fixture supplies an alternate prepared-storage manifest and
in-memory retrieval inputs. It runs the normal dispatcher, benchmark scorer,
registration, and report path. The source-only arm has a failed source check,
a measured Precision@10 of zero, and unavailable concept recall. The optimized
arm has a measured Precision@10 of 0.1. The two-arm report records a +0.1 delta.
The matching embedder fixture uses identical files at different paths. The
other fixture arms cover mismatched and missing storage or embedder identities.
Fixture scores demonstrate the reporting contract.

### Scripted learner tasks

Use the installed locked environment in a source-only checkout without `.env`.
Keep the observation bundle and test directories under ignored evaluation
storage or a private temporary directory. A run directory must be fresh.

```bash
ROOT="$PWD"
TASK_EVIDENCE=$(mktemp -d)
export PYTHONPATH="$ROOT/tests/offline_guard:$ROOT"
export OFFLINE_REPOSITORY_ROOT="$ROOT" OFFLINE_NETWORK_LOG="$TASK_EVIDENCE/network.log"
export PYTHON_DOTENV_DISABLED=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python scripts/evaluate.py tasks --output-dir "$TASK_EVIDENCE/scripted" > "$TASK_EVIDENCE/collected.json"
python scripts/evaluate.py tasks --read-run "$TASK_EVIDENCE/scripted" > "$TASK_EVIDENCE/reread.json"
cmp "$TASK_EVIDENCE/collected.json" "$TASK_EVIDENCE/reread.json"
test ! -e "$OFFLINE_NETWORK_LOG"
python scripts/check_offline.py -p no:cacheprovider tests/test_learner_tasks.py
uv lock --offline --check
```

The full scripted run plans 12 tasks and 20 submits across eight standalone
turns and four episodes. Compare the saved population and planned/scored counts
before interpreting any verdict. The dedicated tests inject faults separately
and replay the partial checkpoint and synthetic request ledger. Learner fallback
checks preserve separate observations for verified zero results and reviewed
inadequate results after a successful lookup. Newly required web evidence is
checked against the captured result of the qualified Researcher call and the
delivered response. A registered reread verifies persisted observation and
summary digests as well as deterministic summary regeneration. The browser
episode uses the saved artifact and a loopback-only fixture. [Task and branch review](../backend/evaluation/cases/tasks/tasks_review.md) · [Browser recipe](../tests/browser/README.md#learner-task-map-episode)

## Prepared retrieval

Use an existing prepared directory and local embedder. Reference validation can
run before index initialization.

```bash
python scripts/evaluate.py retrieval --storage-dir "$PREPARED_STORAGE" \
  --validate-references-only

python scripts/evaluate.py retrieval --storage-dir "$PREPARED_STORAGE" \
  --embedder-model-path "$LOCAL_EMBEDDER" --mode both \
  --analyst-variant legacy_vector_context --visualizer-variant optimized \
  --analyst-reranker-mode disabled --no-render-html --output-dir "$RUN_DIRECTORY"
```

Use `--write-relevance-review` to generate a private worksheet for Analyst.
It shows the observed storage manifest identity and the reviewed identity.
Reviewers label returned top-ten evidence and identify which evidence IDs
support each required answer point. They synchronize approved changes into the
benchmark JSONL and its review view. Unreviewed or incomplete labels, missing
snapshot identity, and mismatched snapshot identity withhold the affected
metrics. The observed identity uses the selected storage manifest bytes,
including when `--storage-dir` differs from the default. A local manifest does
not establish parity with an unverified remote store.

Independent references, graph checks, Analyst and Visualizer variants, and
reranker observations retain their native contracts. For the historical
prepared-storage arms and their distinct timing boundaries, see the
[retrieval experiment](../reports/evaluation/experiments/retrieval-comparison/report.md).

## Collection and incomplete runs

The completed manifest commits a run after canonical files are written.
Runtime runs save `runtime_records.jsonl` and `case_results.jsonl`. Retrieval
runs save `case_results.jsonl` and `actual_evidence.jsonl`. A completed judge
run adds `judge_results.jsonl` with the source observation identities. The
manifest records the executor settings and artifact names. It also binds judge
results to the selected runtime records with the SHA-256 of each saved file. Collection ends
without rebuilding a scorecard.

Controlled live and judge require separate authorization and current quota
inputs. Follow the [runtime commands](runtime_evaluation.md#commands). Keep
the evaluation directory private. The live runner reserves attempts before
dispatch and atomically saves each completed observation to
`partial_runtime_records.jsonl` before starting the next. A failure or hard
stop can leave a checkpoint, a failed manifest, or canonical files without a
completed manifest. Inspect the checkpoint offline with
`load_runtime_records(Path("path/to/run/partial_runtime_records.jsonl"))`.
Run spending can include attempts without a saved observation. A retained
checkpoint alongside a completed manifest contributes no duplicate results.
Use a fresh output directory for another authorized collection.

A judge HTTP 429 stops that batch. The private `partial_judge_results.jsonl`
may contain the stop and any earlier completed judge results. It stays outside
completed judge totals. For saved-input judging, prefer an exact runtime run ID
or an explicitly reviewed records file.

## Report one run or compare two

```bash
python scripts/build_evaluation_report.py "$RUN_A" --output-dir "$REPORT_DIR"
python scripts/build_evaluation_report.py "$RUN_A/manifest.json" "$RUN_B" \
  --output-dir "$PAIR_REPORT_DIR"
```

`comparison.json` uses schema `evaluation-comparison-v1`. `comparison.md`
summarizes its arms, failure locations, and comparison status. The report reads
the selected artifacts without changing them. Build it again from the same
inputs after a report failure. Keep the destination outside the source runs.

Each arm identifies its stored fingerprint, contract and storage identity where
available. Case and observation identifiers are opaque hashes, with the source
artifact and line recorded for local lookup. Arbitrary provider model labels
are hashed. An observed provider identity is distinct from the configured
routing policy. The report excludes raw answers, prompts, evidence, exception
bodies, trace contents, and local paths. A JSON metric contains a value or a
null and its availability reason. Zero is a measured value. Unscored cases,
failed runs, interrupted checkpoints, and measured failures have distinct
representations. Token usage per observation and run-level attempt reservations
are separate.

Two-arm pairing requires matching retrieval content identity, storage snapshot,
benchmark contract, case mode, and verified embedder identity. The private
retrieval manifest records the selected local model path and a SHA-256 over its
file names and contents, including configuration, weights, and tokenizer files
when present. Keep the model directory immutable during collection. This method
requires a readable Hugging Face model tree with a configuration and standard
PyTorch or safetensors weights. The report exposes the method and digest. A
missing or different identity yields an exploratory side-by-side report with
an explicit reason. Relevant scores also require matching label
snapshot evidence. Known invalid reranker observations suppress deltas. Latency
deltas require the same reported timing boundary. Right minus left is the
reported direction. Runtime, judge, and unresolved historical populations are
exploratory side-by-side views with a recorded limitation. Claims about
retrieval sufficiency, answer completeness, faithfulness, conversation
relevance, and pedagogy require their own evidence or rubric. The saved judge
metric `conversational_continuity` retains its original rubric key.

## Historical controlled live storage configuration

Production `StorageSettings.index_storage` still defaults to Redis. Deployment
copies of `docstore.json` and `property_graph_store.json` establish local document
and graph data; they do not select local index storage. For the separately
approved evaluation configuration, the existing BaseSettings JSON override is:

```bash
export INDEX_STORAGE='{"storage_type":"local","storage_path":"/absolute/preserved/storage"}'
export DOCUMENT_STORAGE='{"storage_type":"local","storage_path":"/absolute/preserved/storage"}'
export PROPERTY_GRAPH_STORAGE='{"storage_type":"local","storage_path":"/absolute/preserved/storage"}'
export LOCAL_STORAGE_DIR=/absolute/preserved/storage
```

Replace the path with the actual preserved directory containing
`index_store.json`; `storage_path` belongs inside the `INDEX_STORAGE` JSON.
The preparation owner verified actual `StorageSettings()` selection and local
`KnowledgeGraphStorage.get_index_storage()` loading as `SimpleIndexStore` with
`IndexLPG`, under kernel network denial, without models or database connections.
This verifies local index loading only, not a complete live workflow.

For relocated preparation, bind `LOCAL_STORAGE_DIR` to that same directory and
record the effective `PathSettings` inputs: `RAW_DATA_DIR`, `PARSED_PDFS_DIR`,
`PARSED_IMAGES_DIR`, `PARSED_TEXTS_DIR`, and `PROMPTS_DIR`. They must point to the
preserved raw/parsed assets and selected source prompt tree, not stale original
checkout locations. `EMBEDDER_MODEL_PATH` selects the preserved
`models/all-MiniLM-L6-v2`; `RERANKER_MODEL_PATH` selects preserved
`models/Qwen3-Reranker-0.6B`. The preparation owner's private
`planned_collection_environment.json` records the exact verified paths; preserve
these values with the collection conditions. Do not copy a credential environment
file into the snapshot.

The explicit configuration uses local document/index/graph storage, Pinecone
vectors and MongoDB checkpoints. It removes Redis as a prerequisite for that
evaluation configuration; production remains unchanged. Preserve original
production settings and the effective evaluation override separately in
provenance, including actual document, graph, index and `PathSettings` paths.
Do not use `init_from_local` or vector overwrite to seed remote stores during
evaluation. Pinecone/MongoDB and remaining live prerequisites still apply.
OpenRouter remains the current runtime provider; this storage choice neither
substitutes Ollama nor authorizes collection.

Record downloaded document/graph file comparisons and exact hashes privately;
filesystem timestamps are not cloud object versions.

Local all-store retrieval, the configured headless hybrid workflow, and the
deployed demo are different measurement conditions. File-level document/graph
parity, when verified, does not establish Pinecone vector/namespace parity,
deployed credential identity, or cloud deployment equivalence. Preserve selected
remote index/namespace and data identities, mark unavailable parity explicitly,
and compare returned evidence with the preserved corpus only within authorized
collection. Without cloud/deployed-key verification, observations cannot establish
exact demo quality, production-traffic reliability/latency, or a fully frozen
remote-storage comparison.

Keep retrieval repeatability diagnostics bounded and private: record source,
settings, hash seeds, ordered evidence IDs/scores, missing labels, and per-case
metric availability. Different available-case denominators must remain visible;
seed-dependent pass/rank variation is a comparison limitation, not evidence of
restoration improvement or isolated cause. No ranking changes, full benchmark
reruns, or extra collection follow automatically from these diagnostics.

## Archived editions

The old scorecards, controlled-observation editions, October system edition,
August references, and publication indexes remain under
`reports/evaluation`. The ordinary report command replaces the prior history
scan and campaign publication command for current runs. Historical aggregate
editions can be rerendered at the recorded revision with their original inputs.

This example reproduces the consolidated controlled-observation edition at
`5d941b9`. Use the installed project Python and an isolated export and output
directory.

```bash
ARCHIVE="$(mktemp -d)"
git archive 5d941b9 | tar -xf - -C "$ARCHIVE"
cd "$ARCHIVE"
HISTORY=reports/evaluation/history
python scripts/build_evaluation_report.py --publish --reports-root "$ARCHIVE/rendered" \
  --system-reference-scorecard "$HISTORY/2026-08-22_f8d6f3b6f3e0/scorecard.json" \
  --system-reference-provenance "$HISTORY/2026-08-22_f8d6f3b6f3e0/provenance.json" \
  --system-runtime "$HISTORY/controlled-observations/runtime.json" \
  --system-metrics reports/evaluation/inputs/runtime-metrics.json \
  --system-judge reports/evaluation/inputs/system-judge-status.json
```

The archived revision's `docs/runtime_evaluation.md` records the historical
derivation inputs. Original private observations are required only
to reproduce the historical metrics derivation. The published metrics and
provenance are sufficient for this rerender.
