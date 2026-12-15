# Chat observability runbook

The optional devcontainer monitoring profile receives Reflex backend metrics in
Prometheus and provisions the **Chat observability** dashboard and **Sustained
chat delivery failures** rule in Grafana. The backend's metrics and sampled
LangSmith diagnostics each require explicit opt-in.

## Local setup

Use a Docker-capable host with Bash 3.2 or later and Python 3.8 or later.
Run the host commands in Bash to preserve the Compose command array. Find
the running ordinary (`app`) or Design (`design`) Dev Container by its
Compose labels. Both use the same base monitoring definition.

```bash
docker ps --filter label=com.docker.compose.service=app \
  --format '{{.Names}} {{.Label "com.docker.compose.project"}}'
docker ps --filter label=com.docker.compose.service=design \
  --format '{{.Names}} {{.Label "com.docker.compose.project"}}'
app_container='replace-with-running-container-name'
project=$(docker inspect --format '{{index .Config.Labels "com.docker.compose.project"}}' "$app_container")
```

Reuse an existing scratch Compose configuration for that project, or prepare
one from the repository root. The dummy environment satisfies the base
file's relative `env_file` without opening the workspace `.env`.

```bash
smoke_dir=$(mktemp -d)
mkdir "$smoke_dir/.devcontainer"
cp .devcontainer/docker-compose.yml "$smoke_dir/.devcontainer/"
cp -R .devcontainer/monitoring "$smoke_dir/.devcontainer/"
printf 'CHAT_METRICS_ENABLED=false\nWP2_LANGSMITH_ENABLED=false\n' > "$smoke_dir/.env"
cat > "$smoke_dir/grafana-smoke.override.yml" <<'YAML'
services:
  grafana:
    environment:
      GF_ANALYTICS_REPORTING_ENABLED: "false"
      GF_ANALYTICS_CHECK_FOR_UPDATES: "false"
      GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES: "false"
      GF_PLUGINS_PREINSTALL_DISABLED: "true"
      GF_SECURITY_DISABLE_GRAVATAR: "true"
      GF_SMTP_ENABLED: "false"
YAML
compose=(docker compose -p "$project" --env-file "$smoke_dir/.env" \
  -f "$smoke_dir/.devcontainer/docker-compose.yml" \
  -f "$smoke_dir/grafana-smoke.override.yml")
monitoring=("${compose[@]}" --profile monitoring)
"${compose[@]}" config --quiet
"${compose[@]}" config --services
"${monitoring[@]}" config --quiet
"${monitoring[@]}" config --services
"${monitoring[@]}" ps --all prometheus grafana
```

The profile adds only Prometheus and Grafana. The scratch override disables
the listed Grafana features at the application level. Network egress remains
governed by Docker and the host. Prometheus is internal to Compose. Grafana
publishes only at `127.0.0.1:3002`. On a fresh volume, sign in with the
initial local admin account and change the password when prompted. The two
named volumes retain stored metrics and locally saved Grafana settings,
including temporary rules, across container stops.

The images are pinned by multi-architecture manifest digest. Compressed
downloads depend on architecture and cached layers. `docker image inspect`
reports image size. Actual disk use depends on layer sharing, storage
overhead, container writes and volumes.

| Pinned image | Compressed ARM64 | Compressed AMD64 | Reported Linux ARM64 image size |
| --- | ---: | ---: | ---: |
| `prom/prometheus:v3.13.5` | 93.75 MiB | 101.89 MiB | 338,984,391 bytes |
| `grafana/grafana:13.3.2` | 446.11 MiB | 484.86 MiB | 1,885,652,796 bytes |

```bash
prometheus_image=$(awk '$1 == "image:" && $2 ~ /^prom\/prometheus:/ { print $2 }' .devcontainer/docker-compose.yml)
grafana_image=$(awk '$1 == "image:" && $2 ~ /^grafana\/grafana:/ { print $2 }' .devcontainer/docker-compose.yml)
docker image inspect "$prometheus_image" "$grafana_image" \
  --format '{{json .RepoDigests}} {{.Architecture}} {{.Size}}'
docker system df -v
```

Check native architecture, cached images and disk headroom. A missing image
requires separate pull authorization. Allow **15 minutes, 2 vCPU, 1 GiB RAM
and 3 GiB of additional monitoring disk**. Compose sets CPU and memory limits.
Check `docker system df -v` and `docker stats --no-stream` during the smoke.
Prometheus has three-day retention and a 256 MiB retention size setting.
Leave headroom for its write-ahead log and Grafana's SQLite database.
[Compose profiles](https://docs.docker.com/compose/how-tos/profiles/) · [Prometheus retention](https://prometheus.io/docs/prometheus/3.13/storage/) · [Prometheus release](https://github.com/prometheus/prometheus/releases/tag/v3.13.5) · [Grafana release](https://grafana.com/grafana/download/13.3.2?edition=oss)

### Optional backend startup outside the synthetic smoke

For a deliberately enabled backend in the app container, use an environment
that already has the locked `metrics` extra. An approved install would use
`uv sync --locked --extra metrics` with any development groups you need.
Start the backend from the app container as follows.

```bash
CHAT_METRICS_ENABLED=true \
CHAT_METRICS_ENDPOINT=http://prometheus:9090/api/v1/otlp/v1/metrics \
WP2_LANGSMITH_ENABLED=false \
uv run --no-sync reflex run --backend-only
```

`CHAT_METRICS_INTERVAL_SECONDS` defaults to 60. Leave
`CHAT_METRICS_HEADERS` unset for local Prometheus. Header-bearing endpoints
require HTTPS. The setting takes comma-separated `name=value` pairs with
optional URL-escaped values.
A later approved image build would add `--extra metrics` to its existing locked
dependency sync. The app selects cumulative temporality and passes the full
signal URL to the Python OTLP/HTTP metrics exporter. The generic
`OTEL_EXPORTER_OTLP_ENDPOINT` is a base
URL, while a signal-specific variable or explicit constructor URL includes
`/v1/metrics`. Prometheus 3.13.5 enables the receiver with
`--web.enable-otlp-receiver` and registers `/otlp/v1/metrics` under `/api/v1`.
OTel traces and logs are disabled on this path.
[OTLP exporter endpoint rules](https://opentelemetry.io/docs/specs/otel/protocol/exporter/) · [Python exporter 1.45.2](https://github.com/open-telemetry/opentelemetry-python/blob/v1.45.2/exporter/opentelemetry-exporter-otlp-proto-http/src/opentelemetry/exporter/otlp/proto/http/metric_exporter/__init__.py) · [Prometheus receiver](https://prometheus.io/docs/guides/opentelemetry/) · [Pinned receiver source](https://github.com/prometheus/prometheus/blob/v3.13.5/web/api/v1/api.go)

For a separately approved LangSmith project, set `WP2_LANGSMITH_ENABLED=true`
with `LANGSMITH_API_KEY`, `LANGSMITH_ENDPOINT`, and `LANGSMITH_PROJECT` as
appropriate. `WP2_LANGSMITH_SAMPLE_RATE` defaults to `0.05` once enabled.
Sampled diagnostics carry bounded workflow, agent, model and tool spans and
an opaque turn UUID. The workflow trace can close with a different outcome
from the delivery log if the handler rejects an output. The automated SDK
tracing flags do not enable sampled serving traces. At startup Reflex removes
the deprecated LangChain v1 switches `LANGCHAIN_TRACING` and `LANGCHAIN_HANDLER`.
Each chat still suppresses inherited automatic tracing and restores the calling
context when the workflow exits. Keep hosted tracing disabled in the local smoke.

## Metrics and panel interpretation

Prometheus uses `UnderscoreEscapingWithSuffixes` and classic histograms. The
receiver adds `job` and `instance` from the writer resource. `instance` is
stable for that process. Apply `rate()` or `increase()` to each writer before
summing. `increase()` extrapolates to the edges of the range, so estimates
can be fractional even when counts are integers. A new or sparse series
needs at least two usable samples. Use raw cumulative samples and terminal
logs to reconcile exact counts.

`histogram_quantile()` estimates p50 and p95 within recorded buckets. Read
the estimate alongside its sample count. A rare slow invocation may barely
affect p95 in a busier window. Inspect its correlated stage logs or select a
narrower window. An empty panel can mean no qualifying event, unavailable
usage or too few samples. Check the panel's population and time range.
[Prometheus OTLP translation](https://prometheus.io/docs/guides/opentelemetry/) · [PromQL functions](https://prometheus.io/docs/prometheus/latest/querying/functions/)

| Prometheus series | Instrument, unit | Labels beyond writer | Population and aggregation |
| --- | --- | --- | --- |
| `chat_turns_total` | Counter, turns | `origin,outcome,eligibility` | One terminal event per nonempty submit. Useful deliveries are `answer` and `graph`. Service failures include `empty`, `error`, `interrupted`, `incomplete`, `timeout`, and `limitation` with a Retriever failure reason. Policy stops, cancellation, and completed evidence-gap notices are excluded from alert eligibility. The dashboard's useful share divides useful deliveries by all terminal nonempty submits. |
| `chat_admission_duration_seconds_{bucket,count,sum}` | Histogram, seconds | `result` | Actual admission attempts including waits, rejections and failures. Use observations and p50/p95 by result. |
| `chat_first_useful_duration_seconds_{bucket,count,sum}` | Histogram, seconds | `origin` | Handler entry to first applied useful text or graph, including direct final output. Status, reasoning, whitespace and notices produce no first-useful sample. |
| `chat_delivery_duration_seconds_{bucket,count,sum}` | Histogram, seconds | `origin` | Handler entry to terminal decision for nonempty submits. Includes pre-admission handling and the ensuing wait. Lease release and persistence after the decision are outside the measure. |
| `chat_stage_duration_seconds_{bucket,count,sum}` | Histogram, seconds | `kind,stage,outcome` | Each closed observed agent or tool invocation contributes once. Stage counts show repeats. Inclusive timings can overlap and cannot be added to reconstruct wall time. |
| `chat_provider_attempts_total` | Counter, attempts | `kind,provider,role,result,attempt` | Application dispatch after reservation, including `initial` or `retry` and outcomes success, failed or cancelled. Provider-internal retries are outside this boundary. |
| `chat_reservations_rejected_total` | Counter, reservations | `kind,provider,role` | Rejected requests for a provider dispatch. These have no corresponding attempt. |
| `chat_fallbacks_total` | Counter, transitions | `cause` | Observed routing to the researcher after an unsuccessful retrieval, or back to retrieval when graph data is missing. Routing to the researcher can end without a web dispatch. |
| `chat_length_stops_total` | Counter, responses | `provider,role` | Observed response metadata declaring a length stop, including Gemini `MAX_TOKENS`. |
| `chat_token_coverage_total` | Counter, turn-field observations | `field,coverage` | One input, output and total coverage classification per turn, based on reserved model dispatches. Known zero is `observed`. Mixed known and missing attempts are `partial`, entirely missing usage is `unknown`, and zero-model turns are `not_applicable`. |
| `chat_tokens_total` | Counter, tokens | `field` | Sum of fully observed turn totals per field. Partial subtotals are excluded. Inspect coverage before using totals and keep input, output and total separate. |

A system notice for `no_tool_call`, `invalid_model_output`, or `tool_error`
keeps the terminal outcome `limitation` and contributes to service-failure
pressure. A completed local-only miss or valid empty map stays excluded. An
intentional clarification records `limitation` with reason
`clarification_required` and is also excluded. These notices contribute
terminal delivery duration. First-useful and useful-delivery credit require a
delivered answer or graph.

Usage coverage depends on the provider evidence that reaches the app.
OpenAI-compatible paths use the provider usage mapping when the adapter
retains it. An explicit zero in that mapping is observed. Gemini normalizes
absent fields to zero, so a normalized zero is unknown. Positive Gemini input
and total counts remain usable. Reasoning-only output leaves candidate usage
unknown. OpenRouter serving coverage stays conservative and the scoped WP1
wire capture still applies to controlled evaluation.

Metric recording is best-effort. Recording failures emit
`chat_metrics_record_failed` with no SDK exception text. A failed recording
can leave a gap in the dashboard while the turn still delivers or completes
cancellation and cleanup.

Timing starts on the backend monotonic clock. The delivery histograms measure
when the server applies output, independently of browser paint and model-native
time to first token. A deadline can cancel a still-running stage at the graph
boundary while the submit handler classifies the turn as a timeout. If output is withdrawn, the terminal outcome still
reflects the failure. The finite histogram bounds are 0.05, 0.1, 0.25, 0.5, 1,
2, 5, 10, 20, 30, 60 and 120 seconds.

## Alert investigation

The default rule checks each minute for at least three service delivery failures
and at least 20% failures among eligible turns over the trailing ten minutes.
Both conditions must hold for five minutes. For example, four failures among
twenty eligible turns meet the threshold. Three failures among twenty do not.
Empty query results map to Normal. Query execution failures enter Error.
These starting values are for local diagnosis. The rule uses no external contact.
[Grafana file provisioning](https://grafana.com/docs/grafana/latest/alerting/set-up/provision-alerting-resources/file-provisioning/)

1. Start with the dashboard's **Delivery-failure alert inputs** panel. Use
   Grafana Explore to slice the same rolling counts by outcome and origin.

   ```promql
   sum by (origin, outcome) (
     increase(chat_turns_total{eligibility="service_failure"}[10m])
   )
   ```

2. Set the log viewer to that UTC window. In Cloud Logging, select the Reflex
   backend service and filter
   `jsonPayload.event="chat_turn_terminal"` and
   `jsonPayload.eligibility="service_failure"`. Locally, filter the structured
   backend logs with `jq -Rrc 'fromjson? | select(.event == "chat_turn_terminal" and .eligibility == "service_failure")'`.
3. Copy an affected `turn_id`. In the same window filter
   `jsonPayload.turn_id="<opaque-id>"` and inspect `chat_stage_closed` for
   stage timing, outcome and repeated invocations. Compare its closed stages
   with the stage p50/p95 and sample counts. If a `chat_trace_sampled` event is
   present, use its root run ID (`trace_id`) in the approved LangSmith project,
   or match it to the local sanitized transport fixture in the smoke.

## Locked dependency preflight

Reuse `harness_dir` and the verified disposable `app_python` if they are
available inside the chosen container and match the current source and lock.
The same interpreter can also run a fresh source copy. From the repository
root, use Python's streaming tar support on macOS or Linux to copy Git-listed
source paths. This keeps the workspace `.env` outside the copy.

```bash
harness_dir=$(docker exec "$app_container" mktemp -d /tmp/wp2-chat.XXXXXX)
python3 - <<'PY' | docker exec -i -w "$harness_dir" "$app_container" tar -xf -
import os
import subprocess
import sys
import tarfile

paths = subprocess.check_output([
    "git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
    "app", "backend", "scripts", "tests", ".python-version", "pyproject.toml",
    "uv.lock", "README.md", "rxconfig.py",
])
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
    for raw in sorted(set(paths.split(b"\0")) - {b""}):
        archive.add(os.fsdecode(raw), recursive=False)
PY
```

Point `app_python` to the verified interpreter. If a replacement is needed,
sync a fresh scratch venv from the container's dependency cache.

```bash
app_python="$harness_dir/venv/bin/python"
docker exec -w "$harness_dir" -e UV_PROJECT_ENVIRONMENT="$harness_dir/venv" \
  "$app_container" uv sync --locked --offline --extra metrics --group dev --group evaluation
```

Obtain separate authorization for any missing locked artifact. If protobuf
is the only cache miss, reuse an authorized wheel for the target
architecture after verifying its size and SHA-256 against `uv.lock`. Repeat
the offline sync with `--no-install-package protobuf` and install that wheel
inside the container using `uv pip install --offline --no-deps --python
"$app_python" /path/to/verified/protobuf-wheel.whl`. Run `uv pip check --python
"$app_python"`. Preserve the working venv and lockfile. Verify the imported
versions and run the focused offline checks before starting monitoring.

```bash
docker exec -i -w "$harness_dir" "$app_container" env -i PATH=/usr/local/bin:/usr/bin:/bin \
  "$app_python" - <<'PY'
from importlib.metadata import version

import google.protobuf
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

expected = {
    "protobuf": "7.35.1",
    "opentelemetry-sdk": "1.45.2",
    "opentelemetry-exporter-otlp-proto-http": "1.45.2",
    "reflex": "0.8.28.post1",
    "langsmith": "0.7.38",
}
actual = {name: version(name) for name in expected}
assert actual == expected, actual
assert google.protobuf.__version__ == expected["protobuf"]
print(actual)
PY
docker exec -w "$harness_dir" "$app_container" env -i PATH=/usr/local/bin:/usr/bin:/bin \
  "$app_python" scripts/check_offline.py \
  tests/test_chat_metrics.py tests/test_chat_observations.py tests/test_chat_tracing.py
```

## Authorized synthetic smoke

### Prepare the temporary alert

Reuse the saved **Synthetic chat delivery smoke** rule. If it needs creating,
an authorized setup launch can use
`"${monitoring[@]}" up -d --no-deps --no-build --pull never prometheus grafana`.
Validate the configuration with
`"${monitoring[@]}" exec -T prometheus /bin/promtool check config /etc/prometheus/prometheus.yml`.
In Grafana use a separate Grafana-managed rule and evaluation group with a
**10-second** interval, a **30-second** pending period and an empty contact
point with no notification destinations. Query A is an instant Prometheus
query with a two-minute relative range.

```promql
(
  sum(increase(chat_turns_total{eligibility="service_failure"}[2m]))
  or (0 * sum(increase(chat_turns_total{eligibility=~"eligible_success|service_failure"}[2m])))
)
>= bool clamp_min(
  0.2 * sum(increase(chat_turns_total{eligibility=~"eligible_success|service_failure"}[2m])),
  3
)
```

Set expression B to a **Threshold** on A with **Is above 0** and use B as
the condition. Set no data to Normal and execution errors to Error. Save
the rule and stop the two monitoring services before the timed run.
The provisioned default keeps its original semantics.
[Provisioned default](../.devcontainer/monitoring/grafana/provisioning/alerting/delivery.yml)

### Timed execution

Run the helper from the repository root in the prepared host Bash session
after authorization for the launch and outage. It reuses `monitoring`,
`app_container`, `app_python`, `harness_dir` and `smoke_dir`. Start with
Prometheus and Grafana stopped and the development container running.
The helper uses `--no-deps --no-build --pull never` and creates a new sibling
evidence directory for each attempt. Keep other chat traffic and monitoring
controls idle while it runs.

```bash
( source scripts/wp2_recovery_smoke.sh )
```

The helper checks readiness, lets old alert data age out, and runs 90
synthetic turns in rounds with 15-second holds. The harness uses fake
model, tool, storage and LangSmith boundaries. The helper identifies the
new writer and polls for live, nonempty snapshots with matching collection
timestamps. It stops Prometheus for 20 seconds, restarts it, and reconciles
fresh cumulative counts from the same writer with terminal logs. It requires
a turn during the outage. Missing, stale or ambiguous samples fail the
attempt and retain diagnostics. Host and container clocks must agree.

Open the temporary rule detail when the helper reports that Grafana is
ready. Use the rule's state history if available, or refresh every 5–10
seconds and take timestamped screenshots or a short screen recording.
Capture Pending before Firing. An Error during the stop reflects query
unavailability. Capture the return to Normal once the data window clears.
The helper leaves Grafana up for 145 seconds after the writer exits. The
alert observation does not control outage timing.

### Prove cumulative recovery

Keep `before-outage.json`, `after-outage.json`, `writer.txt`, the outage
timestamps, `synthetic.log`, `events.log`, `exit-status.txt` and `recovery.json` from the
printed attempt directory. The helper verifies both raw increments against
the terminal turns between exports. Rerun this check offline with the
same parser.

```bash
bash scripts/wp2_recovery_smoke.sh --reconcile /path/to/attempt-directory
```

Use `synthetic_trace_payload` to link the delayed tool, enclosing Analyst
stage and terminal event by `turn_id`. Keep the alert state captures,
image identities, sanitized dashboard/query evidence and resource use
with the attempt. Preserve earlier evidence when retrying.

### Teardown

The helper stops its synthetic writer and only Prometheus and Grafana on
exit, failure or interruption. If teardown reports an error, use
`"${monitoring[@]}" ps --all prometheus grafana` and stop only those
services. Keep the named volumes, preflighted Python environment and
host evidence. Remove the temporary rule after review or retain it for a
repeat.

## Cloud Run feasibility

For a separately authorized synthetic staging trial, keep Cloud Monitoring
infrastructure metrics and Cloud Logging. The checked-in backend deployment
uses 2 vCPU, 4 GiB, a 300-second request timeout, minimum 1 and maximum 10
instances, and the app uses Reflex WebSockets. Confirm the actual region,
revision settings, billing mode, WebSocket timeout and regional CPU and
memory quotas before a trial. [Backend deployment](../.github/workflows/deploy.yml) · [Cloud Run quotas](https://docs.cloud.google.com/run/quotas)

Start with a direct OTLP/HTTP metrics push over TLS to the stack-specific
Grafana Cloud metrics signal URL. Supply a metrics-write-only credential
through a secret store. Keep endpoint and token details out of diagnostics
and shared artifacts. Use at most two staging instances total, no warm minimum,
30 minutes wall time, at most 100 synthetic submits, zero provider and web
calls, and at most 50 MiB of outbound telemetry. Start at 60 seconds per
export. Record series continuity and resets, samples per minute, batch errors,
CPU/RSS and server delivery latency for disabled and enabled runs. Compare
idle instances without WebSockets, open WebSockets, and graceful and forced
termination with at most two concurrent writers. Request-based CPU allocation
can miss background exports when no request is active. Cloud Run sends SIGTERM
and gives the container 10 seconds before SIGKILL. Confirm the actual Reflex
shutdown invokes bounded export shutdown and record any loss after graceful
and forced stops. Keep production CPU allocation as configured. Prefer push
to relying on one public scrape URL for all replicas. Revisit a sidecar only
if testing finds a specific, reproducible exporter problem it can fix.
[Grafana Cloud OTLP](https://grafana.com/docs/grafana-cloud/send-data/otlp/send-data-otlp/) · [Cloud Run billing modes](https://docs.cloud.google.com/run/docs/configuring/billing-settings) · [Container shutdown contract](https://docs.cloud.google.com/run/docs/container-contract) · [Cloud Run WebSockets](https://docs.cloud.google.com/run/docs/triggering/websockets)

Budget series per instrument as active writers × observed label combinations ×
series per combination. Each classic histogram uses 15 series per label
combination, accounting for 12 finite buckets, overflow, sum and count.
Add resource and infrastructure series
and headroom for overlapping writer lifetimes during rolls. The Grafana Cloud
Free pricing page lists 10,000 active series and 14-day retention. A 60-second
interval is about 1 DPM per active series. Check the actual included DPM in the
stack usage source and the plan's query allowance. The published general
defaults include 10,000 samples/s for ingestion, a 200,000-sample burst and
two million fetched chunks per query. Query fair use is listed as 20 billion
MQU per 1,000 billable series per month. Check the stack's applicable Free
limits and existing usage and keep headroom under each limit before sending
data. [Grafana Cloud pricing](https://grafana.com/pricing/) · [Metric usage and query allowance](https://grafana.com/docs/grafana-cloud/platform/pricing-and-usage/metrics/) · [Usage limits](https://grafana.com/docs/grafana-cloud/platform/pricing-and-usage/usage-limits/)

Official cloud sources were checked on 29 November 2026. In `us-central1`
(Iowa, Tier 1), two fully active 2-vCPU, 4-GiB instances for 30 minutes use
7,200 vCPU-s and 14,400 GiB-s. Public on-demand rates give about **$0.21**
gross compute at active request-based rates or **$0.16** at instance-based
rates. Add request, egress, image/build/registry and logging costs, and
account for existing usage separately. Reforecast for the authorized region
and settings. A suggested stop threshold is **$1 forecast gross** for the
trial. Estimates do not constrain billing. End traffic, delete the trial
service or revision and any trial-only image and access bindings, revoke the
temporary metrics token, and confirm staging resources and ingest have
stopped. [Cloud Run regional pricing](https://cloud.google.com/run/pricing)
