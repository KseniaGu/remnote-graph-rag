# Graph RAG evaluation

Updated 2026-11-28

## Purpose and boundary

The evaluation system measures the online Graph RAG workflow and its prepared
retrieval dependencies. It does not ingest, parse, post-process, embed, index, or
rebuild storage. It is independent of the Reflex UI.

The default baseline is intentionally asymmetric:

- Analyst: `legacy_vector_context`
- Visualizer: `optimized`
- optimized Analyst: explicit comparison only
- one tool per worker invocation: current workflow boundary
- live, Tavily, and semantic-judge calls: disabled without explicit confirmation

Use one command to select the retrieval, offline replay, controlled live, or
saved-input judge suite. The specialized executors collect run artifacts. The
offline report command reads one or two explicit runs and projects their stored
results without dispatch or rescoring.

The scripted learner suite adds finalized-response and artifact checks to the
native runtime scorer. Its report identifies task and turn coverage, response
origin, evidence population, and collection status. [Learner task review](../backend/evaluation/cases/tasks/tasks_review.md)

## Components

| Component | Responsibility |
| --- | --- |
| `backend/evaluation/retrieval_benchmark.py` | Reviewed prepared-storage contracts, evidence/graph scoring, optional context-relevance labels, and review rendering. |
| `backend/evaluation/runtime_evaluation.py` | Canonical runtime observations, trace normalization, deterministic checks, reliability metrics, and optional semantic judges. |
| `backend/evaluation/runtime_live.py` | Controlled headless invocation of the production LangGraph workflow. |
| `backend/evaluation/request_guard.py` | Evaluation-only locked reservation ledger and quota limits. |
| `backend/evaluation/evaluation_reporting.py` | Run registration, fingerprints, and runtime usage accounting. |
| `scripts/evaluate_retrieval_pipeline.py` | Retrieval executor and relevance-review command. |
| `scripts/evaluate_runtime_workflow.py` | Offline, controlled live, and saved-input judge execution. |
| `backend/evaluation/learner_tasks.py` and `task_benchmark.py` | Draft learner rubric, conditional episodes, scripted observations and saved-only reread. |
| `scripts/evaluate.py` | Entry point for retrieval, runtime and scripted learner suites. |
| `scripts/build_evaluation_report.py` | Offline JSON and Markdown for one saved run or an explicit comparison. |
| `scripts/build_evaluation_dashboard.py` | Standalone HTML from [registered application trials](full_evaluation_report_runbook.md#regenerate-the-evaluation-dashboard). |

The authoritative contracts are
[`backend/evaluation/cases/retrieval/benchmark_cases.jsonl`](../backend/evaluation/cases/retrieval/benchmark_cases.jsonl)
and [`backend/evaluation/cases/runtime/scenarios.json`](../backend/evaluation/cases/runtime/scenarios.json).
Their Markdown companions are review views, not executable input.

## Runtime routing and knowledge-search boundaries

The OpenRouter Orchestrator requests strict JSON Schema and requires an endpoint
that supports the request parameters. The app validates the full raw JSON before
choosing a route and rejects conflicting parsed decisions or duplicate fields.
When a validated decision marks a request ambiguous and would start local, web,
or graph lookup, the turn ends with one clarification question and
`retrieval_status=not_run`.

The active Retriever prompt is v7 for the default and vLLM pipelines.
Retriever validates exactly one of its two local tool calls before dispatch.
Knowledge search requires a topic policy. Named searches require nonempty
alias groups with up to three aliases each. Broad searches omit those groups
and require a validated in-scope route.

| Raw Retriever status | Meaning |
| --- | --- |
| `no_tool_call` | Retriever returned no call, with zero tool dispatches. |
| `invalid_model_output` | The selection failed tool, argument, call-count, scope or modality validation, with zero dispatches. |
| `tool_error` | A valid selection dispatched, then execution failed or the result was absent or unusable. |
| `no_results`, `below_threshold`, `topic_mismatch` | A local text lookup completed with insufficient evidence. |
| `adequate` | A usable text result or a valid structured graph result was returned. A graph result can carry no artifact. |

The runtime observer can still normalize a blank length stop to
`invalid_model_output` while retaining the raw `no_tool_call` status. Typed
infrastructure errors and cancellation use the existing error paths. A
completed text miss can enter web fallback on a permitted turn. Explicit
local-only instructions in the latest human message block both forms of the
Researcher route. The restriction can name the local notes or knowledge base
in a direct source instruction or a clause attached to a direct request. A
conditional source preference leaves fallback available, while a separate
explicit prohibition still applies. A fresh request in the same session is
evaluated independently.

Reflex delivers a system response for selection and execution limitations,
a completed local-only miss, or a graph request whose lookup cannot supply a
usable map. The delivery event types remain the same. A local-only completed
miss has a terminal outcome of `no_results`. Failed lookups and map limitations
have a terminal outcome of `limitation`. Selection and execution failures also
carry the raw reason `no_tool_call`, `invalid_model_output`, or `tool_error`.
They count as service failures even after successful delivery of the notice.
Completed evidence gaps and policy stops stay excluded from failure pressure.
A clarification uses the same system-response path with terminal outcome
`limitation` and reason `clarification_required`. It can fulfill the frozen
learner clarification task and is excluded from successful answer, graph, and
service-failure counts.
A graph is delivered when Visualizer has a valid artifact.

Controlled live runs can reconstruct the shared fallback after a completed
graph run. Response origin is recorded in `provenance.response_origin` as
`application_fallback_reconstruction`, `graph_message` or `unavailable`.
Graph-only imported traces require delivery evidence to establish whether a
fallback reached the user. Original benchmark contracts, saved observations and
scorecards retain their historical outcomes.

## Evaluation request guard

Live and judge commands require an explicit `--provider-quota` JSON file and a
positive `--max-provider-attempts`. The JSON contains only `observed_at` (ISO
8601 with timezone), `provider` (`openrouter`), `model`, `remaining_requests`,
`demo_reserve`, and `daily_batch_limit`. Numeric values are nonnegative integers.
The observation must be from the current UTC day and at most 15 minutes old at
entry and at every reservation. The operator must independently verify provider
quota and ensure the observation reflects external spending.

The guard uses `data/evaluation/request_guard/ledger.json` under the Git-common
checkout. Its locked, durable reservations count live, judge and retries across
worktrees; interrupted attempts stay spent. Each day's ceiling can only tighten,
including when a new observation is supplied. The prior campaign ledger is
separate and is neither read nor migrated. A local ledger cannot count other
applications or prevent use of another checkout. Do not infer external quota or
billing guarantees from it. HTTP 429 stops collection. Production quotas and
per-turn retry limits remain in force. For Tavily, pass both `--allow-tavily`
and a positive `--max-web-attempts`. A selection that requires
`deep_web_research` must supply both flags before the guard starts. Negative
ceilings and positive ceilings without opt-in are rejected. A zero ceiling
keeps web access disabled and is valid for selections without required web use.

### WP4 mixed-provider evaluation

The offline WP4 Groq fixture reconciles each submit against the sum of its
disposable NVIDIA reservations and Groq request receipts. The native Groq
binding requires the explicit joint application guard. The ordinary live and
judge guard remains scoped to OpenRouter.

The final WP4 panel binds a separate release by its approved SHA-256 for three
serial trials of 15 submits each. The finalizer binds trial-specific NVIDIA quota
approvals, the Groq descriptor and dated project evidence to that release.
Each trial has a distinct claim on the canonical ledger, plus private Groq
reservations and settlements. An unsettled Groq attempt prevents advancement.
The three disjoint paid allocations fit a $4.15 aggregate maximum. The
registered mixed-role records support a descriptive comparison with WP3D.
Formal V2 mixed-role deltas remain withheld. The panel improved matched median
first-useful latency and missed the useful-delivery and answer-tail safeguards.
The mixed composition remains experimental. Exact live releases, including
the successor's interruption bindings, are preserved in the private execution
archive. The checked-in runner supports offline qualification.

### Full learner baseline quota

The dedicated WP3D launcher uses the guarded Reflex collector for one v5
application arm of 12 tasks and 20 planned submits. The limit is six provider
attempts per submit, including one eligible workflow retry, and 120 attempts
per application run. The web fixture is local and the arm permits zero remote
search or judge calls.

The launcher accepts reviewed local observations of OpenRouter's
`data.free_model_daily_requests` fields. It binds the key, pool, fixed model
and upstream to one grant and holds the canonical ledger lock through the
whole arm. The launcher can apply up to two newer same-UTC-day observations
between submits. It keeps the stricter ceiling and counts all ledger
reservations against refresh capacity when the upstream observation cannot
prove which ones it reflects. Every accepted refresh is recorded in the
same atomic ledger update. An exhausted or stale guard, clock error, HTTP 429,
SSE error code 429, positive serving contradiction or uncertain reconciliation
interrupts the run.
The saved prefix and provider reservation counts remain available offline.

An approved same-day option binds **daily_batch_limit = 360** in the
reviewed plan and each one-use application grant. Each run still permits
120 reservations. When both omit the daily field, the legacy 120 daily
ceiling applies. Each fresh launch requires room for all 120 after daily
reservations, the retained ledger ceiling, fresh free-request headroom and
the demo reserve. The receipt shows the approved limits, effective daily
ceiling before and after, and cumulative and per-run reservation counts.

Use the [offline preparation and saved review workflow](full_evaluation_report_runbook.md#prepare-an-analyst-retrieval-candidate-offline) for a predeclared Analyst retrieval candidate. The guarded launcher accepts a suite-ordered whole-task selection and binds the V2 declaration separately from the grant's execution plan. The frozen suite, default full-baseline selection, and registered-run replay remain available.

The opt-in `python -m scripts.wp3d_quota_metadata` operator supplies the
initial observation and up to two scheduled updates using a separately
approved metadata-only grant. It pins one HTTPS GET endpoint and the exact
key/pool/reset evidence, durably claims each approved read, and publishes
owner-only files into the existing slots on success. The application worker makes zero quota metadata requests. The
guarded JSON/SSE observer interrupts the submit when positively observed
serving identity contradicts the reviewed route or an explicitly pinned
deployment. It records the contradiction and preserves prior checkpoints and
reserved or uncertain attempts. The WP3D V2 manifest policy
`serving_evidence_policy: fixed_route_v1` requires verified outgoing role,
model, upstream, disabled fallback and applicable parameter enforcement. Report
available response model, provider and fingerprint coverage separately and allow
missing hosted metadata on otherwise eligible pairs. Withhold affected deltas
for positive contradictions, incompatible known deployment fingerprints or
unreconciled dispatches. Unmarked V2 and historical strict comparison paths
retain their original requirements.

Hosted WP3D application grants also bind a private versioned **transfer policy**
digest. The evaluation-only substitutions mask approved exact values before
retrieval context and evidence capture and preserve the prepared ranks, IDs,
and original assets. The outgoing request hook stops if an excluded value
survives. Exact retrospective Analyst evidence is derived from the admitted
sanitized tool result and model-start input. Raw local diagnostics keep their
existing private boundary. New paired V2 arms must hold the policy digest
and capture boundary fixed.


The RetNet and Medusa web fixture retains its versioned text. A successful
qualified Researcher call must carry the complete approved result before
the generated evaluator assigns its canonical evidence ID and excerpt.
Capture of a fixture result and evidence admitted to a delivered response
are recorded independently. The v3 scripted and archived v4 contracts
remain readable under their original identities.
[Full baseline command and receipt](full_evaluation_report_runbook.md#full-wp3d-learner-baseline)

## Regenerate the runtime scenario review

Run this standard-library recipe from the repository root after editing
`backend/evaluation/cases/runtime/scenarios.json`. It regenerates the
[readable review](../backend/evaluation/cases/runtime/scenarios_review.md) without invoking models,
services, or evaluation executors. The JSON contract remains authoritative.

```bash
python - <<'PY'
import hashlib
import json
from pathlib import Path

source = Path('backend/evaluation/cases/runtime/scenarios.json')
scenarios = json.loads(source.read_text())
lines = [
    '# Runtime scenario review',
    '',
    'Generated from [scenarios.json](scenarios.json); edit the machine contract,',
    'then regenerate this review. This view is not executable input or measured results.',
    'Use the [regeneration recipe](../../../../docs/runtime_evaluation.md#regenerate-the-runtime-scenario-review).',
    '',
    f'- Contract SHA256: `{hashlib.sha256(source.read_bytes()).hexdigest()}`',
    f'- Scenarios: {len(scenarios)}',
    '',
]
for scenario in scenarios:
    lines.extend([
        f"## {scenario['id']}",
        '',
        scenario['description'],
        '',
        f"Version: {scenario['version']}; review status: `{scenario['review_status']}`.",
        '',
        '```json',
        json.dumps(scenario, ensure_ascii=False, indent=2),
        '```',
        '',
    ])
Path('backend/evaluation/cases/runtime/scenarios_review.md').write_text('\n'.join(lines))
PY
```

## Commands

See the [evaluation runbook](full_evaluation_report_runbook.md) for an offline
fixture, a prepared-storage example, and the historical reproduction commands.
The specialized scripts remain available for existing diagnostic callers.

### Output-directory behavior

Both executors allocate unique run directories under `data/evaluation/runs`
when `--output-dir` is omitted. The runner commits a completed manifest after
writing canonical result files. Explicit output directories work with the
report command. Use a fresh directory for each new collection.

### Scripted learner tasks

```bash
python scripts/evaluate.py tasks --output-dir data/evaluation/learner-scripted
python scripts/evaluate.py tasks --read-run data/evaluation/learner-scripted
```

The first command claims a fresh output directory, checkpoints each completed
turn, and registers the run after writing `task_observations.json` and
`task_summary.json`. A failed submit leaves completed turns in
`partial_task_run.json`. The second command accepts an explicit run directory and
reads its canonical observations or checkpoint. It rechecks branch bindings and
scoring without execution or writes. Registered runs require both canonical
files to match their manifest digests and the summary to reproduce. Partial
and collected-but-unregistered runs remain readable without registration.
Learner fallback cases distinguish verified empty lookup results from completed
lookups with reviewed unrelated or insufficient evidence. This learner rubric
uses the observed tool execution and, for nonempty results, a separate
relevance assessment. When application capture binds a Retriever failure
reason to a finalized system notice, learner scoring fails the delivery check.
The displayed text, native presence check and transport completion retain
their observed values. A verified evidence-gap notice can still satisfy its
existing task rubric. The historical runtime scenario rubric is unchanged.
When a task requires a new web result, the same successful domain-qualified
Researcher call must contain the matching captured result. Response evidence
admission is checked separately. Follow-ups can use evidence from an earlier turn.
Scripted and injected-fault runs carry distinct evidence populations and use this
explicit reader. The saved retrieval, runtime and judge comparison format is
unchanged. [Offline verification recipe](full_evaluation_report_runbook.md#scripted-learner-tasks)

Default retrieval baseline:

```bash
python scripts/evaluate.py retrieval \
  --mode both \
  --analyst-variant legacy_vector_context \
  --visualizer-variant optimized \
  --analyst-reranker-mode disabled \
  --no-render-html
```

Optional optimized Analyst comparison:

```bash
python scripts/evaluate.py retrieval \
  --mode analyst \
  --analyst-variant optimized \
  --no-render-html
```

Validate benchmark references without loading an index:

```bash
python scripts/evaluate.py retrieval \
  --validate-references-only
```

Offline replay consumes an explicit synthetic or approved saved trace export.
The [synthetic fixture recipe](full_evaluation_report_runbook.md#offline-fixtures)
creates both input files.

```bash
python scripts/evaluate.py offline --scenarios "$FIXTURE/scenarios.json" \
  --trace-export "$FIXTURE/trace.json" --output-dir "$FIXTURE/replay"
```

Provider-consuming commands require a reviewed fresh quota file and explicit
confirmation. For example:

```bash
python scripts/evaluate.py live \
  --provider-quota "$EVALUATION_QUOTA" --max-provider-attempts 6 \
  --case-id out_of_scope_biological_cats --confirm-provider-calls

python scripts/evaluate.py judge \
  --provider-quota "$EVALUATION_QUOTA" --max-provider-attempts 1 \
  --judge-provider openrouter --judge-model "$JUDGE_MODEL" \
  --source-run "$RUNTIME_RUN_ID" --case-id local_transformer_answer_success \
  --dimension claim_faithfulness --confirm-provider-calls
```

The quota model must match the selected runtime or judge model. For web cases,
add `--allow-tavily --max-web-attempts N` with a positive `N`. Choose one
positive repetition with `--repetition N` or multiple independent repetitions
with `--repetitions N`.
`--capture-diagnostics` intentionally saves private callback details under the
run's `diagnostics/` directory. The default evaluation root is ignored; custom
`--output-dir` or `--evaluation-root` paths may not be ignored and must be kept
private. Keep raw diagnostics and checkpoints in the private run directory.

Each live invocation claims its output directory before dispatch. A manifest or
checkpoint, including an empty checkpoint from a stop during the first case,
prevents reuse. Use a fresh directory for a separately authorized invocation.
The runner atomically saves each completed record to the private
`partial_runtime_records.jsonl` before starting the next case. After a stop,
inspect the committed records offline with
`load_runtime_records(Path("path/to/run/partial_runtime_records.jsonl"))` from
`backend.evaluation.runtime_evaluation`. An ordinary CLI failure also writes a
failed manifest. Cancellation or a hard stop may leave only the checkpoint
and any enabled diagnostics. A dispatch can spend an attempt before its record
is committed. The guard ledger retains that reservation.

A completed live run has a registered completed manifest and canonical
`runtime_records.jsonl` and `case_results.jsonl` files. The runner removes the
checkpoint after registration. An interruption after registration may leave the
checkpoint alongside a valid completed run. The report counts only the canonical
results in that case. Before commit, the batch contributes no completed results. Both `--source-run latest`
and exact run-ID lookup skip it, even if canonical files exist.
Judge results are also saved incrementally to a private
`partial_judge_results.jsonl`, so an HTTP 429 or later failure preserves earlier
results.

The legacy `--records path/to/runtime_records.jsonl` input remains available.

Judge mode requires explicit `--judge-provider openrouter` and `--judge-model`;
it does not inherit the active Analyst model identity. Select and authorize judge
configuration separately from runtime roles, even when both use `openrouter/free`.
The quota metadata must match that provider/model. The evaluator forces temperature 0,
uses a 4,096-token output limit for bounded claim faithfulness and 512 tokens
for each Boolean dimension, uses result rubric `runtime-semantic-v2`, and
performs no evaluator retry.
Claim output is capped at 32 atomic claims, five evidence IDs per claim, and
bounded claim/reason strings. Boolean dimensions use OpenEvals; claim
faithfulness uses structured claim/evidence assessment. Structured output
defaults to `function_calling`. The `json_mode` prompt explicitly includes
the required JSON schema. All dimensions are optional and non-gating.

`--source-run latest` searches only completed `offline` or `live` manifests
under the current evaluation root and fingerprint, and one source run must
contain every selected case. The
error `no completed runtime run contains every selected case` means no source
satisfies all those conditions. Common causes are scratch output, a fingerprint
change, or cases saved in separate runs. Specify the exact compatible run ID or
records file. New source collection requires explicit authorization and remaining
budget; do not automatically rerun a baseline observation.

Generate a top-10 relevance review sheet from an actual Analyst retrieval run.
The sheet resolves legacy relation grounding IDs against the same loaded
docstore and records bounded excerpts, source paths, and the storage-manifest
hash. Existing proposed labels and answer-point mappings are displayed, while
verified annotation evidence absent from the current top ten appears in a
separate table and receives no retrieval credit for that run. Reference
validation also checks these annotated evidence IDs. Required answer points
must be atomic, independently verifiable, and aligned with the query; source
titles, disambiguation rules, and incidental retrieved details are not answer
facts. The sheet never writes labels back to the benchmark:

```bash
python scripts/evaluate.py retrieval \
  --mode analyst \
  --analyst-variant legacy_vector_context \
  --analyst-reranker-mode disabled \
  --no-render-html \
  --write-relevance-review backend/evaluation/cases/retrieval/context_relevance_review.md
```

## Report from saved results

```bash
python scripts/build_evaluation_report.py "$RUN_A" --output-dir "$REPORT_DIR"
python scripts/build_evaluation_report.py "$RUN_A/manifest.json" "$RUN_B" \
  --output-dir "$PAIR_REPORT_DIR"
python scripts/build_evaluation_report.py "$RUN_A" "$RUN_B" \
  --declaration "$DECLARATION" --output-dir "$PAIR_REPORT_DIR"
```

The command reads only the selected directories or the run directories containing
the specified manifests. It writes `comparison.json` and `comparison.md` to an
independent destination. Re-run the report after collection or a report error.
Collection status and source artifacts are unchanged. Failed or checkpoint-only
runs show execution and checkpoint diagnostics outside completed totals.
The report requires matching artifact digests and an unambiguous observation
identity before attaching a judge result. Older judge rows can remain unverified.

Fingerprints include relevant code, prompts, dependencies, checked contracts,
effective settings and storage manifests. Retrieval adds the selected benchmark file hash, effective prepared-storage
manifest identity and verified embedder content identity to its fingerprint.
Historical retrieval deltas require matching embedder identities. A declared
comparison can evaluate a verified embedder change or supported runtime and
judge treatments under matched controls. The V2 declaration accepts an immutable
full baseline and a candidate with a predeclared whole-task subset under one
workflow-code or retrieval-configuration treatment. A prepared V2
same-index comparison pins loaded bytes and the query encoder, and preserves
label and timing availability independently.
[Comparison and private review procedure](full_evaluation_report_runbook.md#declare-a-controlled-comparison)
Runtime judge compatibility and lookup still use their existing fingerprint
rules. Git revisions are provenance. Historical runs retain their original
fingerprints and may lack explicit snapshot or contract fields.

See the [archive reproduction recipe](full_evaluation_report_runbook.md#archived-editions)
for original dated editions and provenance.

## Canonical bounded observations

Runtime records capture evidence from tool/trace output at execution time.
Historical evidence is never reconstructed by querying mutable storage.

- at most 10 evidence items;
- at most 1,200 characters per excerpt and 10,000 characters total;
- evidence ID, kind, query, rank, score when available, source title/path, excerpt;
- at most 25 graph nodes and 35 graph edges, including labels when observable;
- configured provider output limit and observed stop reason;
- canonical worker/action signatures for the basic loop detector;
- explicit `captured`, `unavailable`, or `not_applicable` status.

System prompts, credentials, authorization values, and tool secrets are not
included. Missing evidence text or graph labels is `N/A`; it is never inferred
from an ID.

The evaluator reads the formatted content of knowledge-search tool messages.
The presentation evidence attached to those messages is scoped to the response.
The application Visualizer emits structured graph tool results and artifacts.
Both normalize to the existing graph observation fields. Historical traces can
still supply Plotly figures and legacy tuples. Prepared retrieval measurements
and optional Plotly exports continue to use the independent retrieval path.

### Private application evidence

Generated Reflex runs use `prior-delivery-v5` by default. It selects only the
generated `explain-to-map.t3` follow-up from reviewed outgoing architectural
edges on the delivered map. The scripted suite keeps v3. Saved v4 and v5 suites
replay under their original contracts, including interrupted runs.

Dedicated evaluations with approved review turns capture bounded retrieval
diagnostics by default. Explicit `capture_retrieval_diagnostics=False` disables
them while preserving approved exact application evidence. New manifests record
the effective mode and selected turns. Diagnostics link to the existing tool invocation and query ordinal. The
legacy Analyst records actual vector hits, graph resolution and returned
triplets, and the observed cutoff, filter, formatting and context-cap decisions.
The optimized Visualizer records available vector and graph results, passage
resolution and the selected graph's edge-to-source associations. Flat triplets
leave multi-hop lineage unavailable. These records may add timing overhead.
Paired headline timing requires the same capture condition on both arms.

The WP4 answer-depth experiment uses V1 `prompts` pairs with Analyst
`v6` and `v7` on the same workflow. Each trial includes the frozen
`local-explanation` task and the complete `explain-to-map` episode.
Terminal application delivery and application first-useful output have
separate decision thresholds. The primary timing sample requires useful
delivery, comparable admitted evidence and upstream route, and verified
configured and observed serving identities. Report all-turn terminal
outcomes alongside that sample.
Both formal adoption decisions remained inconclusive. Analyst v6 stayed active.

New generated text runs can register an exact Analyst-context reference when
approved capture binds the selected question, contributing model invocation,
finalized answer and admitted sources to the actual tool and model inputs.
`claim_faithfulness` can receive the whole verified context within the
declared judge's `application_context_max_bytes` grant. Collection verifies
the captured text independently of that grant, including multilingual inputs.
Preflight distinguishes an exceeded grant from an omission under the
private review size limit.
`analyst_usefulness` uses the same input verification for eligibility and
retains its existing request-and-answer payload. The ordinary judge command
resolves registered learner cases and dimensions from the saved suite.
Application-backed judge output uses excluded evaluation storage or explicitly
approved owner-only scratch. The saved-case locator
resolves the original private input and judgment. Missing, ambiguous or
mismatched capture leaves the affected criteria unavailable. The canonical
snippet limits above continue to apply. Historical runs retain their recorded
eligibility. [Private case review and authorization](full_evaluation_report_runbook.md#review-one-case-privately)

## Token usage availability

New evaluation captures use `event_unique_v1`: each distinct captured model-event
or request ID is counted once across roles, including Orchestrator, both
Researcher stages, and retries. Distinct IDs are not merged because their role,
model, or token values match. Events without an identity and conflicting
duplicate values are excluded from the affected observed subtotal; a missing
identity or any conflict also makes run coverage incomplete. Input, output, and
total availability are tracked independently; a reported zero is observed,
while absent, invalid, or unavailable metadata stays unavailable. A total may
be derived from input plus output only when both are known. The captured
provider-reported total and its source remain distinguishable when available.

The evaluation-only OpenRouter JSON response hook records the original usage
fields by unique response ID before adapter conversion. `wire_response` identifies
that evidence; missing or invalid fields remain unavailable, and a total derived
from two known components is not reported as a provider total. Unmatched or repeated
response IDs cannot establish wire coverage. Streaming bodies are never buffered
for accounting; without independently captured wire fields, adapter-normalized
OpenRouter usage and identity-unknown trace counters remain unavailable because
the adapter may have filled or coerced values. A uniquely identified JSON response rejected by the
SDK before a model-end callback can retain its observed wire usage as a separate
response observation; reservation counts remain independent.

The runtime summary keeps reported turn/root telemetry separate from event-derived
usage and tracks observed and attempted requests by token field. The saved report
shows per-observation counts and run-level reservation spending separately.
A dispatch spent before an observation was written can appear only in the
reservation total. Judge usage stays with its joined source observation and
rubric. Missing token metadata is unavailable and observed zero stays zero.

Legacy records without availability metadata retain `legacy_unknown` coverage:
old default zeros are not evidence of actual zero usage. New captures identify
their method as `event_unique_v1`; neither method establishes provider billing
or recovers metadata that was not captured. Historical runs, analyses and
scorecards are immutable and are not silently rewritten under this rule.

## Context relevance

Context metrics apply only to ranked Analyst source evidence. Human reviewers
label each observed top-10 evidence item as `relevant` (1),
`partially_relevant` (0.5), or `irrelevant` (0), and map required answer
points to evidence IDs. Labels are tied to a storage snapshot.

Context Precision@10 is the weighted relevance sum divided by ten. Context
Recall is the fraction of reviewed required answer points supported by at least
one returned top-10 item. If labels are not reviewed, or a reviewed run returns
an unlabeled item, both metrics remain visibly `N/A`. Embeddings, BERT-like
classifiers, and LLMs do not create ground truth automatically.

The scorer requires the manifest identity of the actual prepared storage selected
by `--storage-dir` to match each reviewed case's recorded snapshot. Directory
names alone provide no verification. A missing or different identity withholds
both metrics and records `snapshot_missing` or `snapshot_mismatch`. An unverified
remote store has no proved snapshot match. Independent reference and graph
checks still apply. The review worksheet shows the observed and reviewed
identities separately.

Graph relevance stays separate: deterministic concept/relation coverage plus
the optional graph-usefulness judge. It is not folded into Analyst Context
Precision.

## Optional semantic judges

The retrospective WP3D hosted pilot is a saved-response path at
`python -m backend.evaluation.semantic_pilot`. It admits the ten pinned Trial 2
requests and at most two verifiers derived from accepted extractions and their
original saved evidence. The fixed Qwen 3.8 27B route requires a separate
owner-approved transfer and current wire, privacy, quota and billing evidence.
It preserves native verdicts and records raw grades, withheld reasons and owner
adjudication separately. [Private worksheet workflow](full_evaluation_report_runbook.md#use-the-private-semantic-worksheet)


Semantic judges are non-gating and require explicit provider confirmation.

- `claim_faithfulness`: structured supported/partial/unsupported factual claims
  with evidence IDs; grounded-claim rate is
  `(supported + 0.5 × partial) / all claims`.
- `analyst_usefulness`
- `mentor_pedagogy`
- `conversational_continuity`
- `graph_usefulness`

The saved report preserves the `conversational_continuity` rubric key.

The corrected non-claim prompt relies on the OpenEvals `score`/`reasoning`
schema rather than embedding a second conflicting schema. New judgments use
`runtime-semantic-v2` and distinct job identities; older results remain historical.
The evaluator reserves each provider attempt at the HTTP request boundary.
It records available status, model, provider and request ID without publishing
raw response content. Setup failures do not spend a provider call. Ordinary
judge runs do not retry automatically; HTTP 429 stops the batch.

The four non-faithfulness dimensions use separate Boolean OpenEvals rubrics.
The default structured-output transport is `function_calling`, which matches
the configured workflow transport. Support can vary with the automatically
routed model; no live compatibility is implied by offline tests. Diagnostic
alternatives are `--structured-output-method json_schema` and
`--structured-output-method json_mode`; changing the method changes the
evaluation invocation and fingerprint.

Role-specific judges run only when the required agent is the final observed
worker: Analyst for faithfulness/usefulness, Mentor for pedagogy/continuity, and
Visualizer for graph usefulness. If that worker did not produce an applicable
output, or required bounded evidence/graph labels are unavailable, the semantic
job is `skipped` and its score is `N/A`; the deterministic routing or runtime
failure remains a real failure. Provider, parser, and schema failures are judge
execution `error` results with unavailable scores.

Results separately count successful, skipped, error, and provider-attempted
jobs. They record privacy-safe transport completion/status code, stop reason,
configured output limit, output presence/character size, parser classification,
and confirmed truncation. Raw judge output, prompts, evidence text, credentials,
and provider exception messages are not published. One selected
run/dimension makes at most one judge call, at temperature zero, with no
evaluator retry.

AgentEvals/OpenEvals are optional. AgentEvals strict graph-trajectory matching is
a non-gating cross-check; the native evaluator remains authoritative for this
repository's state, fallback, evidence, and budget contracts.

## Reviewed regression semantics

- The historical runtime EAGLE diagnostic accepts an `in_scope` or `ambiguous`
  scope and requires an AI/ML-qualified lookup followed by Analyst after
  successful web evidence. The frozen v5 learner task `clarify-ambiguity`
  requires a clarification question with zero worker or tool dispatch and
  retrieval status `not_run`.
- Contextual Medusa requires Retriever → Researcher → Analyst.
- RetNet accepts local `no_results`, `below_threshold`, or `topic_mismatch`,
  then requires a qualified RetNet/Retentive Network web query and forbids
  ResNet substitution. It is a reviewed known-failing regression.
- `researcher_structured_output_truncation_reliability` measures independent
  failure/success repetitions and output-limit stop reasons, not retry behavior.
- DDIM remains a specific retrieval capability.
- The text-classification visualization contract includes Naive Bayes, logistic
  regression, SVM, and FastText where grounded edges exist.
- Forbidden retrieval evidence is retained only with observed-run provenance.
  The current ColBERT negative records its two source runs in the JSONL review
  notes.

## Maintenance

When routes, tools, budgets, prompts, models, retrieval modes, storage defaults,
failure classes, evaluator formulas, or scenario contracts change:

1. Treat active workflow/configuration code as source of truth.
2. Update the machine-readable scenario or benchmark and increment its version
   or schema when its contract changes.
3. Regenerate/synchronize the Markdown review view and record human approval.
   For runtime scenarios, use the
   [tracked regeneration recipe](#regenerate-the-runtime-scenario-review).
4. Update this document, `README.md`, `docs/project_overview.md`, and
   `AGENTS.md` when maintenance guidance changes.
5. Add/update deterministic tests for executable defaults and metric formulas.
6. Regenerate reports from their explicit saved inputs.
7. Keep historical runs immutable and clearly label historical baseline claims.
8. Do not run live, Tavily, or judge modes without separate explicit approval.

## Deferred

No-progress semantic loop detection, monetary cost, safety/toxicity scoring,
automatic relevance-label generation, UI evaluation, ingestion/indexing
evaluation, and one aggregate quality score remain out of scope.

## Public evidence and offline verification

The [published scorecards](../reports/evaluation/README.md) are historical and
incomplete. They are not measurements of the current OpenRouter runtime or a
paired graph-versus-vector improvement. Semantic judge errors and unavailable
scores must remain visible. No new measurements are implied by publishing these saved observations.

Use [the setup and offline gates](project_overview.md#setup-and-offline-checks)
for a locked clean-checkout test run without `.env`, credentials, private
storage, downloaded models, or services. The commands in this evaluation
runbook have different requirements: retrieval needs prepared storage and a
local embedder; offline trace evaluation needs an existing sanitized export;
live workflow and judge modes contact configured providers, and web fallback
contacts Tavily. They are not substitutes for the offline test gate.

Configured OpenRouter `openrouter/free` identifies an automatic routing policy.
Response provenance separates `configured_provider` / `configured_model`
from response-observed `provider` / `model`. Missing response identities remain
unknown (empty strings); an echoed `openrouter/free` route does not identify
the resolved model. For OpenRouter, response metadata `provider` identifies the
serving provider; the adapter-injected `model_provider="openrouter"` label alone
does not. Supported legacy `model_provider` values remain accepted for other
adapters. Stop diagnostics accept `done_reason`, `finish_reason`, and
`stop_reason`; token observations accept canonical usage metadata and
OpenAI-style prompt/completion counts. Availability and coverage are described in
[Token usage availability](#token-usage-availability). Output caps, reasoning
requests, and request timeouts describe configured behavior, not proof that every
routed model has identical capabilities. The default `LLM_PIPELINE=ollama` selector remains a
compatibility alias; active runtime roles use OpenRouter. Offline
post-processing and optional Ollama reranking have their own settings.
