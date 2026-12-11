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

## Full WP3D learner baseline

`python -m scripts.run_wp3d_baseline preview --help` and
`python -m scripts.run_wp3d_baseline collect --help` describe the dedicated
source-archive entry points. The preview builds a draft from the approved
local pilot setup and prepared bytes using a dummy key and an inert index
facade. Run it with the local socket-denial and test audit guards. Preview
creates zero dispatch reservations. Use a fresh archive, output and scratch
directory for each rehearsal.

Collection is gated by a reviewed plan, the approved v5 suite digest, exact
source and installed environment, named resource and transfer scope, current
route and price evidence, and a separate one-run grant. The launcher pins
the fixed upstream and disables fallback. An owner-reviewed quota
observation supplies the free request count, UTC observation/reset and
same-scope identity. Allocate any refresh slots in the original grant.
When independently approved, three sequential trials on one UTC day use
three one-use grants and a shared daily ceiling of 360. Each grant permits
120 attempts, uses its own fresh initial and scheduled quota slots, and
requires distinct run and output identities. The existing same-day ledger
ceiling can tighten. When headroom is insufficient, seek a grant on a
later UTC day. Keep each registered run or interrupted trial separate.
The opt-in `scripts.wp3d_quota_metadata` helper uses a separate digest-pinned
approval, credential file descriptor and a bounded GET to the key endpoint.
It can populate the initial slot and supervise the application child while
supplying updates eight and seventeen minutes after the initial observation.
The worker consumes the same grant-pinned local files. Quota metadata reads
are distinct from application reservations and submit latency. A detected
serving contradiction on JSON or SSE stops the current submit at the
transport boundary and is saved in the private checkpoint. An explicit SSE
error code 429 follows the same stop and reservation handling as HTTP 429.
Published capabilities and documented limits are reviewed evidence in the
grant. Earlier hosted serving observations may be unavailable at entry.

Apply the documented CPU/memory/scratch controls and outer interrupt timeout.
A stale grant, missing refresh, reduced capacity, provider stop or accounting
gap remains visible in the saved checkpoint and ledger.

Private exact input, delivered prior history, outputs and evidence are enabled
for every selected turn. Detailed retrieval diagnostics apply only to the
approved case IDs and form a distinct timing stratum. Record application,
prepared component and optional model-only measurements under their own
boundaries. The retrospective path uses the registered run plus private
case locators. Use `python -m backend.evaluation.semantic_pilot --help` for
local replay and the separately approved Trial 2 hosted assessment. Hosted
admission requires the sealed approval, exact payload index, private account
ledger and evaluation key descriptor. Resume with the same approval and
account while the original deadline and quota observation are usable. The
ledger preserves prior reservations, charges and any unresolved attempt. See
the [semantic pilot worksheet](work_packages/wp3d_semantic_pilot_worksheet.md)
for the selected deliveries and transfer scope.

## Report one run or compare two

```bash
python scripts/build_evaluation_report.py "$RUN_A" --output-dir "$REPORT_DIR"
python scripts/build_evaluation_report.py "$RUN_A/manifest.json" "$RUN_B" \
  --output-dir "$PAIR_REPORT_DIR"
python scripts/build_evaluation_report.py "$RUN_A" "$RUN_B" \
  --declaration "$DECLARATION" --output-dir "$PAIR_REPORT_DIR"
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

Historical retrieval pairing requires matching content identity, storage snapshot,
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
reported direction. Without a declaration, runtime, judge, and unresolved historical populations are
exploratory side-by-side views with a recorded limitation. Claims about
retrieval sufficiency, answer completeness, faithfulness, conversation
relevance, and pedagogy require their own evidence or rubric. The saved judge
metric `conversational_continuity` retains its original rubric key.

### Declare a controlled comparison

The `evaluation-comparison-declaration-v2` input can reuse a completed
immutable full baseline for a workflow-code or retrieval-configuration
experiment. Keep the same report JSON schema and case locator CLI. Include
`kind`, `question`, the common `contract_sha256`, the planned ordered
`candidate_task_ids` for a runtime pair or `candidate_cases` as ordered
`[mode, case_id]` pairs for a prepared comparison, and a named `treatment`
with left/right control digests. The `baseline` and `candidate` fields each
contain `manifest_sha256` and the canonical `artifacts` map. Before the
candidate runs, hash the declaration without the `candidate` field using
`content_sha256` and store that value in its `comparison_plan_sha256`.
The registered baseline keeps its original identities and plan.

Runtime subset selection uses whole tasks. Both arms record their planned and
observed turns and any unsubmitted episode suffix whose stop agrees with the
saved prior delivery and branch policy. Reports distinguish deliberate subset
omissions, missing baseline observations, missing candidate observations and
incompatible branches. They recompute matched summaries on eligible
observations, check verified outgoing serving controls and accounting for every
reserved attempt, and permit a verified zero-attempt path. New WP3D manifests
declare `serving_evidence_policy: fixed_route_v1` on both arms. Match configured
role/model/provider, disabled fallback and applicable strict parameter controls.
Missing hosted observations remain visible in response model/provider/fingerprint
coverage and can pair under this policy. Positive contradictions, incompatible
known deployments, unverified configured controls and unreconciled dispatches
withhold affected deltas. Hosted internal variability remains uncontrolled.
Unmarked V2 manifests retain their strict serving requirements. For the
transfer-scoped WP3D baseline and WP4 candidate, match **transfer_policy_sha256**
on both registered arms. This digest identifies the private versioned exact
substitutions used before capture and validated again before dispatch. A
mismatch, missing counterpart or invalid digest withholds controlled deltas.
Raw policy values and paths stay out of public projections. For timing,
keep ordinary and detailed retrieval-capture strata separate. A change in
effective model/admission settings, assets, workflow, tools, or other held
controls requires its own treatment or withholds pairing. An active application
reranker requires verified loaded artifact and settings receipts before pairing.

Scored prepared retrieval can produce the same-index controls with
`--comparison-setup` using `schema_version` set to
`evaluation-prepared-retrieval-setup-v2`. It takes the verified source
archive, CPU encoder identity and effective parameters, immutable snapshot
and sidecar identities, observed cache state, and optional review-bound
labels. Pass the candidate's `plan_sha256` before collection. A full baseline
may omit that digest. The label review binds the benchmark SHA-256, the
selected manifest hashes and the snapshot asset digest. Reviewed rank labels
stay snapshot-bound and unavailable deltas remain unavailable. This
same-index route preserves the historical build-attestation gap. Index,
corpus or encoder changes retain the stricter requirements below.

The V1 declaration and saved artifacts remain replayable.

Before collecting either arm, save a private plan with `schema_version` set
to `evaluation-comparison-declaration-v1`, `kind` set to `runtime`, `retrieval`,
or `judge`, an explicit `question`, and a `treatment` containing `field`,
`left`, and `right`. Supply distinct expected SHA-256 identities for the
treatment. Hash the plan using `content_sha256` from
`backend.evaluation.evaluation_reporting` and record it as
`comparison_plan_sha256` in each arm when it is collected. After registration
add the ordered `arms` list to the declaration. Each entry contains
`manifest_sha256` and the `artifacts` map of canonical filenames to SHA-256
byte digests. An explicit one-arm report emits both digests.

| Pair | Supported treatment fields | Required controls |
| --- | --- | --- |
| Generated runtime | `prompts`, `serving_identity`, `routing_policy` | Match contract, case set, environment, effective settings, fixture tools, branch policy, evidence semantics and selected storage. This V1 declaration requires configured and observed serving identities for fixed routes with fallbacks disabled. `openrouter/free` is eligible for routing-policy comparisons only and needs observed routing. |
| Prepared retrieval | `embedder_identity` | Match contract, case set, environment, effective retrieval and reranker settings, corpus and index generation procedure. Verify query/index compatibility for each arm. A changed snapshot needs reviewed label correspondence. |
| Saved judge | `judge_model`, `judge_settings`, or app `prompts` | Match app controls, rubric for the reported dimension, judge settings and identity unless treated, and reviewed human labels. Judge treatments require identical saved source executions. App treatment judgments bind to their own execution, final delivery and admitted evidence. |

For retrieval, the private `--comparison-setup` JSON supplies `plan_sha256`,
`environment`, `corpus`, `index_generation`, `index_manifest` and
`cache_state`. The selected snapshot manifest records the verified
`embedder_identity`, `corpus_sha256` and `index_generation_sha256`. The
collector checks those values against the selected snapshot and query encoder
outside the timed calls. Label-dependent deltas also require a detached
`label_review` in the setup for each arm. Record `status` as `reviewed`,
`benchmark_sha256` for the selected case file, and the sorted
`storage_manifest_sha256` list. The pairing digest preserves case definitions
and scoring rules while allowing separately reviewed ranked labels per snapshot.

For a declared saved-output judge run, `--comparison-setup` takes
`plan_sha256`, `source_manifest_sha256`, and `human_labels_sha256`. The
collector requires the selected registered source bytes and proof that the
saved evaluator evidence matches the delivered evidence. The judge run records
the effective settings and observed serving identities. Existing explicit
legacy paths remain readable for archival review.

Select a registered learner turn with `judge --source-run RUN_ID --case-id TURN_ID`
or its original `--records` file. The registered learner suite supplies the
allowed dimensions. Legacy runtime records continue to use `--scenarios`.
Application judge output requires a fresh directory under Git-excluded
`data/evaluation` or under the owner-only temporary directory identified by
`--private-scratch`. This applies to explicit and default destinations.

For a new registered Analyst input reference, include an approved
`application_context_max_bytes` integer in the declared setup. Choose the
UTF-8 budget for the approved judge and anticipated input within the
128,000-byte private review limit. `claim_faithfulness` sends the complete
verified context, submitted question and delivered answer. A stable context ID
and the admitted source IDs identify the supplied evidence. `analyst_usefulness`
keeps its existing inputs after eligibility verification. Preflight reports
actual and approved bytes when the verified context exceeds its grant, or the
private capture limit when a required field could not be retained. The separate
judge call grant, output token limits and request budget still apply.

The in-process application runner is
`backend.evaluation.application_delivery.run_reflex_task_benchmark`. It
uses Reflex submit, admission, final presentation and persistence with isolated
session memory and a bypassed quick-action cache. Its workflow factory builds
the normal learner nodes from explicitly approved model settings, local
prepared storage and a versioned web fixture under the active zero-search
request guard. `prepared_application_controls` computes the loaded prompt,
settings, tool and storage identities. A mismatch fails before model dispatch.
The runner uses actual application turn and graph thread identities for
follow-ups. Its timings describe the application boundary. The browser receipt
describes the separate scripted browser boundary.

Generated runs write their checkpoints and canonical files under
`data/evaluation` or an explicitly approved private scratch directory. An
approved scratch parent must already exist under `/tmp`, be outside the source
tree, and restrict access to its owner. The rule applies with detailed
capture disabled.

An evaluation guard with an explicit `fixed_provider` adds a single-provider
restriction and disables provider fallback. Fixed-route comparison requires
the effective request controls and agreeing response identities for each role
and reserved attempt. The guarded JSON response capture establishes this
association by response ID. Missing or conflicting evidence withholds the
affected comparison. Stream bodies are left unread by the capture hook.

The report emits differing controls, unmatched counts, pair locators, and
the right-minus-left delta or availability reason for each metric. Use
`metric_pairs` for each denominator. Row identity includes the case or task
turn, revision, execution mode and repetition. Follow-up text may vary
under the same response-dependent branch and scoring intent. Scripted and
injected-fault observations remain visible outside empirical denominators. A
flattened scripted record may have unresolved population. The
`fixture_rehearsal` scope identifies synthetic comparisons.

### Rehearse with the saved fixture offline

Render the sanitized JSON from a saved synthetic comparison with the locked
project environment.

```bash
python scripts/render_evaluation_report.py "$PAIR_REPORT_DIR/comparison.json" \
  --output "$PAIR_REPORT_DIR/rehearsal.html"
```

Choose a fresh HTML path in Git-excluded evaluation storage. Open the file
directly in a browser. Copy the locator from the matching arm of the case table
to follow the private review steps below.

### Review one case privately

1. Select the private registered run and a row locator from
   `comparison.json`. Keep the exact benchmark definition, approved
   references, snapshot and rubric version beside the run. For learner
   tasks, check the consolidated review and the saved branch, referent and
   preceding delivery ID.
2. In a local Python session call `review_saved_case(Path(RUN_DIR), LOCATOR)`
   from `backend.evaluation.saved_run_report`. Inspect the returned execution
   and associated judgment. Use the presentation identifiers in
   `task_observations.json` when present. Follow the actual submitted input,
   effective settings, decisions, tool arguments and available results,
   admitted evidence and final delivery. Inspect exact application-side
   prompt and evaluator payloads where an approved capture retained them.
   Application-visible records leave provider-internal templates unavailable.
   For a retrospective judge locator, pass the original registered source as
   `source_run=Path(ORIGINAL_RUN_DIR)`. The reader verifies the original
   manifest, runtime records and linked observation.
3. Record an independent assessment in a versioned local sheet before
   revealing the judgment. Record the delivery and evidence identities,
   rubric, eligibility and reason. Inspect evaluator settings, input, raw
   and parsed output where available, rationale, threshold and aggregation
   denominator. Use `scripts/evaluate.py tasks --read-run RUN_DIR` to verify
   and recompute native task checks from applicable saved inputs. Give an
   edited rubric or assessment a fresh identity and destination.

The default generated suite uses `prior-delivery-v5` for
`explain-to-map.t3`. A private v5 suite can supply reviewed
`mamba_concept_ids` by architecture role and a `mamba_concept_snapshot`
matching the approved storage snapshot. Keep those IDs in the private saved
suite. The CLI reader uses the suite saved in the selected directory, including
on an interrupted run. An explicit suite must match the saved contract.
Scripted runs continue to use v3. The original pilot replays with its saved v4
suite and retains its original judge eligibility.

Set `GeneratedTaskSetup.approved_review_turn_ids` to the approved turn IDs.
Detailed retrieval capture defaults on for those turns in dedicated evaluation.
Set `capture_retrieval_diagnostics=False` to disable it while retaining the
approved exact model and delivery evidence. The manifest records the effective
mode and enabled turn IDs. In the private lookup, read
`task_observation["private_review"]["retrieval_diagnostics"]`. Use the recorded
tool invocation ID to find the tool event in `private_review["events"]` and
the query ordinal to distinguish queries. Match the context-cap digest to the
exact tool content and then inspect the saved Analyst input, answer and native
checks. The snapshot identity binds raw-hit text locators for any later
approved local inspection. Flat graph expansion leaves per-seed traversal
unavailable. The optimized Visualizer leaves text-formatter stages unavailable.
The existing private payload gives exact input, output and delivery fields
priority over diagnostics. Disable detailed retrieval capture for headline
timing unless both arms deliberately use the same mode for the same turns.

Use Git-excluded evaluation storage for private review. Keep source text,
agent context and the displayed preview distinct. Lookup and report rebuild
make zero provider, search, judge or embedder calls. Run
`tests/test_declared_comparison.py` with a fresh `--basetemp` to retain
synthetic artifacts. Its judge test follows the right-arm locator to the
execution and grading rationale and checks that fixture sentinels stay private.
The in-process runner captures exact application fields only for explicitly
approved `approved_review_turn_ids`. The private `application-case-review-v1`
record distinguishes model messages, bound tools, intermediate tool results,
admitted evidence and delivered presentation. Field availability identifies
omitted secrets, non-visible blocks and size limits. The report carries only an
opaque locator. `tests/test_application_delivery.py` exercises this path with
capture enabled and disabled, as well as an interrupted episode.

The local human-assessment sheet can use this header. Keep the scorer, rubric
and assessment revisions explicit so they can be joined to the saved execution
without replacing it.

```csv
assessment_version,locator,delivery_sha256,admitted_evidence_sha256,scorer_version,rubric_version,criterion,eligibility,verdict,rationale
```

### Measurement dictionary

| Boundary | Seconds and denominator | Interpretation |
| --- | --- | --- |
| Browser | Browser monotonic time per submit | Stage 5 starts on the submit keystroke and observes visible answer content on an animation frame. A usable map requires visible expected nodes and edges after the fixture opens it. The interval includes that interaction. The terminal DOM and unlocked composer identify delivery, with map usability also required for the map case. Failure, disconnect and timeout are distinct. |
| Reflex application | Handler monotonic time per submit | Save history and summary load, admission, workflow start, first useful output, terminal decision and persistence handling. Agent and tool spans use workflow start. Cached turns have no workflow stages. Repeated worker time sums repeated invocation durations. Spans may overlap. |
| Compiled workflow | Monotonic elapsed time per graph invocation | Save each observed agent and tool invocation. A started invocation without a terminal event has an unavailable end. This boundary excludes browser delivery and admission. |
| Model client | Monotonic elapsed time per fixed short or long prompt | Save first visible chunk and inter-chunk gaps. TTFT requires a verified visible-token boundary. TPOT also needs at least two visible tokens. Exclude hidden reasoning and tool-only content. |
| Inference engine | Native queue, prefill, decode, cache and ITL signals | Use engine-native measurements with known semantics. Client latency includes transport and provider waits. Engine timings and GPU utilization stay unavailable without native signals. |
| Bounded load and cost | Turns or observed output tokens per second per load window | Keep offered, admitted, completed, rejected, failed and timed-out counts with their coverage. Separate app, judge, search and compute. Record observed charges or a dated estimate with stated rates and assumptions. Keep partial usage and unknown charges visible. |

Match timing boundary, warmup/cache state, offered concurrency and environment
before computing latency deltas. Use identical fixed input text for model-only
arms. Record collection order, interleave comparable arms where feasible and
document hardware or temporal drift. For sparse observations give sample size,
median and range.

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
