#!/usr/bin/env bash
# Run from the prepared host Bash session: ( source scripts/wp2_recovery_smoke.sh )

(
set -euo pipefail

evidence() {
    python3 -I - "$@" <<'PY'
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

TURNS = "chat_turns_total"
LATENCY = "chat_delivery_duration_seconds_count"


class Pending(Exception):
    pass


def matrix(path):
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError(f"{path.name}: expected promtool JSON array")
    return rows


def timestamp_value(series):
    timestamp, value = series["values"][-1]
    if not math.isfinite(timestamp):
        raise ValueError("invalid sample timestamp")
    return timestamp, value


def counts(rows, writer):
    stamps, series_keys, names = set(), set(), set()
    totals = {TURNS: 0, LATENCY: 0}
    for series in rows:
        labels = series["metric"]
        name = labels["__name__"]
        key = tuple(sorted(labels.items()))
        if labels.get("instance") != writer or name not in totals or key in series_keys:
            raise ValueError("unexpected or duplicate series")
        series_keys.add(key)
        stamp, value = timestamp_value(series)
        count = int(value)
        if count < 0:
            raise ValueError("negative cumulative count")
        stamps.add(stamp)
        names.add(name)
        totals[name] += count
    if len(stamps) != 1 or names != set(totals):
        raise Pending("need both metric families at one collection timestamp")
    return stamps.pop(), totals


def terminal_rows(directory):
    # Ignore a partial last line if the writer was active during this read.
    lines = (directory / "synthetic.log").read_text().splitlines(keepends=True)
    records = []
    for line in lines:
        if not (line.startswith("{") and line.endswith("\n")):
            continue
        row = json.loads(line)
        if row.get("event") == "chat_turn_terminal":
            stamp = row["timestamp"].replace("Z", "+00:00")
            records.append((datetime.fromisoformat(stamp).timestamp(), row["turn_id"]))
    if len({turn for _, turn in records}) != len(records):
        raise ValueError("duplicate terminal turn IDs")
    return records


def select(directory, phase, launch, cutoff, expected, max_turns):
    rows = matrix(directory / f"{phase}.candidate.json")
    fresh = {r["metric"].get("instance") for r in rows if timestamp_value(r)[0] > launch}
    if not fresh:
        raise Pending("waiting for the synthetic writer's samples")
    if len(fresh) != 1:
        raise ValueError("multiple writers sent fresh samples; use an idle stack")
    writer = fresh.pop()
    if not isinstance(writer, str) or not re.fullmatch(r"[0-9a-f]{32}", writer):
        raise ValueError("unexpected writer identity")
    if expected and writer != expected:
        raise ValueError("writer identity changed")
    selected = [r for r in rows if r["metric"].get("instance") == writer]
    stamp, totals = counts(selected, writer)
    now = time.time()
    records = terminal_rows(directory)
    if stamp > now + 2 or (records and records[-1][0] > now + 2):
        raise ValueError("writer and host clocks disagree")
    if len(records) > max_turns:
        raise ValueError(f"insufficient live rounds left for {phase}")
    if not records or stamp <= cutoff or now - stamp > 12:
        raise Pending("waiting for a fresh sample after the phase boundary")
    if now - records[-1][0] < 1 or stamp <= records[-1][0]:
        raise Pending("waiting for an export in a quiet hold after the last turn")
    if totals != {TURNS: len(records), LATENCY: len(records)}:
        raise Pending("waiting for both cumulative counts to match the terminal log")
    (directory / f"{phase}.validated.json").write_text(json.dumps(selected) + "\n")
    print(writer)


def reconcile(directory):
    writer = (directory / "writer.txt").read_text().strip()
    start = float((directory / "outage-start.txt").read_text())
    end = float((directory / "outage-end.txt").read_text())
    before, previous = counts(matrix(directory / "before-outage.json"), writer)
    after, recovered = counts(matrix(directory / "after-outage.json"), writer)
    if not before <= start < end < after or end - start < 20:
        raise ValueError("samples must bracket at least 20 seconds of outage")
    records = terminal_rows(directory)
    during = sum(start <= stamp <= end for stamp, _ in records)
    between = sum(before < stamp <= after for stamp, _ in records)
    increments = {name: recovered[name] - previous[name] for name in previous}
    if not 0 < during <= between or increments != {TURNS: between, LATENCY: between}:
        raise ValueError(f"cumulative mismatch: {increments}, {between} logged turns ({during} during outage)")
    print(json.dumps({
        "instance": writer,
        "before_sample_epoch": before,
        "after_sample_epoch": after,
        "outage_start_epoch": start,
        "outage_end_epoch": end,
        "sample_gap_seconds": round(after - before, 3),
        "terminal_turns_during_outage": during,
        "terminal_turns_between_samples": between,
        "cumulative_increments": increments,
    }, indent=2))


try:
    mode, source, *args = sys.argv[1:]
    path = Path(source)
    if mode == "empty":
        if matrix(path):
            raise Pending("recent chat samples are still in the alert window")
    elif mode == "select":
        phase, launch, cutoff, writer, maximum = args
        select(path, phase, float(launch), float(cutoff), writer, int(maximum))
    elif mode == "reconcile":
        reconcile(path)
    else:
        raise ValueError(f"unknown evidence mode: {mode}")
except Pending as exc:
    print(exc, file=sys.stderr)
    sys.exit(75)
except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
    print(exc, file=sys.stderr)
    sys.exit(1)
PY
}

die() { printf 'WP2 recovery: %s\n' "$*" >&2; exit 1; }
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    [ "${1-}" = "--reconcile" ] && [ "$#" -eq 2 ] ||
        die 'source the helper in the prepared Bash session, or use --reconcile ATTEMPT_DIR'
    evidence reconcile "$2"
    exit
fi

declare -p monitoring >/dev/null 2>&1 || die 'set the monitoring Compose array in this Bash session'
[ "${monitoring[0]-}" = docker ] && [ "${monitoring[1]-}" = compose ] ||
    die 'monitoring must be a docker compose command array'
for required in app_container app_python harness_dir smoke_dir; do
    [ -n "${!required-}" ] || die "set $required first"
done
[ -d "$smoke_dir" ] || die 'smoke_dir must be the existing host scratch directory'
umask 077
attempt=$(mktemp -d "${smoke_dir%/}.recovery.XXXXXX")
token=${attempt##*/}
pidfile="$harness_dir/.$token.pid"
writer_pid=
owns_monitoring=0
seconds_at_start=$SECONDS

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$attempt/events.log"; }
epoch() { python3 -I -c 'import time; print(time.time())'; }

bounded() {
    python3 -I -c 'import subprocess,sys
try:
    sys.exit(subprocess.run(sys.argv[2:], timeout=float(sys.argv[1])).returncode)
except subprocess.TimeoutExpired:
    print("command timed out: " + " ".join(sys.argv[2:4]), file=sys.stderr)
    sys.exit(124)
except OSError as exc:
    print(exc, file=sys.stderr)
    sys.exit(1)' "$@"
}

remote_writer() {
    bounded 8 docker exec "$app_container" sh -c '
        action=$1; pidfile=$2; marker=$3
        if [ ! -f "$pidfile" ]; then [ "$action" = stop ]; exit; fi
        read -r pid < "$pidfile"
        case "$pid" in ""|*[!0-9]*) exit 1 ;; esac
        ours() {
            [ -r "/proc/$pid/environ" ] &&
                tr "\000" "\n" < "/proc/$pid/environ" | grep -Fxq "WP2_RECOVERY_ATTEMPT=$marker"
        }
        if [ "$action" = check ]; then ours; exit; fi
        if ours; then
            kill -TERM "$pid" 2>/dev/null || true
            for n in 1 2 3 4 5; do
                ours || break
                sleep 1
            done
        fi
        if ours; then exit 1; fi
        rm -f -- "$pidfile"
    ' sh "$1" "$pidfile" "$token"
}

cleanup() {
    local status=$?
    trap - EXIT
    trap '' HUP INT TERM
    set +e
    if [ -n "$writer_pid" ]; then
        if ! remote_writer stop >>"$attempt/diagnostics.log" 2>&1; then
            log 'Writer teardown could not be confirmed. Its container-side watchdog still applies.'
            status=1
        fi
        if kill -0 "$writer_pid" 2>/dev/null; then
            kill -TERM "$writer_pid" 2>/dev/null
        fi
    fi
    if [ "$owns_monitoring" -eq 1 ]; then
        if ! bounded 18 "${monitoring[@]}" stop -t 5 prometheus grafana >>"$attempt/diagnostics.log" 2>&1; then
            log 'Monitoring teardown failed. Stop only prometheus and grafana with the prepared Compose command.'
            status=1
        fi
    fi
    log "Exit status $status. Evidence: $attempt"
    printf '%s\n' "$status" > "$attempt/exit-status.txt"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

deadline_ok() {
    [ "$((SECONDS - seconds_at_start))" -lt 850 ] || die 'execution budget exceeded'
}

query() {
    bounded 7 "${monitoring[@]}" exec -T prometheus /bin/promtool query --format=json instant \
        http://localhost:9090 "$1" > "$2" 2>>"$attempt/diagnostics.log"
}

wait_prometheus() {
    local until=$((SECONDS + 40))
    while [ "$SECONDS" -lt "$until" ]; do
        deadline_ok
        if [ -n "$writer_pid" ]; then
            kill -0 "$writer_pid" 2>/dev/null || die 'writer exited before Prometheus became ready'
        fi
        if query 'vector(1)' "$attempt/readiness.json"; then return; fi
        sleep 2
    done
    die 'Prometheus readiness timed out'
}

log "New attempt: $attempt"
observed_project=$(bounded 8 docker inspect --format '{{if .State.Running}}{{index .Config.Labels "com.docker.compose.project"}}{{end}}' "$app_container")
[ -n "$observed_project" ] || die 'the selected development container is not running'
compose_project=$(bounded 12 "${monitoring[@]}" config --format json |
    python3 -I -c 'import json,sys; print(json.load(sys.stdin)["name"])')
[ "$compose_project" = "$observed_project" ] || die 'Compose project does not match the development container'
running=$(bounded 12 "${monitoring[@]}" ps --status running --quiet prometheus grafana)
[ -z "$running" ] || die 'monitoring is already running; leave existing services untouched'

bounded 8 docker exec -w "$harness_dir" "$app_container" sh -c '
    command -v timeout >/dev/null &&
    test -x "$1" &&
    test -f scripts/smoke_chat_observability.py &&
    test ! -e .env
' sh "$app_python" || die 'use the preflighted interpreter and source-only harness directory'

owns_monitoring=1
bounded 45 "${monitoring[@]}" up -d --no-deps --no-build --pull never prometheus grafana
wait_prometheus
grafana_until=$((SECONDS + 40))
until bounded 5 python3 -I -c 'from http.client import HTTPConnection
connection = HTTPConnection("127.0.0.1", 3002, timeout=3)
connection.request("GET", "/api/health")
raise SystemExit(connection.getresponse().status != 200)' 2>>"$attempt/diagnostics.log"; do
    [ "$SECONDS" -lt "$grafana_until" ] || die 'local Grafana readiness timed out'
    sleep 2
done
log 'Grafana is ready. Open the saved temporary rule now and capture Normal, Pending, Firing and recovery.'

idle_until=$((SECONDS + 130))
while :; do
    deadline_ok
    [ "$SECONDS" -lt "$idle_until" ] || die 'the two-minute alert window did not become idle'
    if query 'chat_turns_total[2m]' "$attempt/prior-writers.json"; then
        idle_code=0
        evidence empty "$attempt/prior-writers.json" 2>>"$attempt/diagnostics.log" || idle_code=$?
        [ "$idle_code" -ne 0 ] || break
        [ "$idle_code" -eq 75 ] || die 'could not read prior writer samples'
    fi
    sleep 3
done
log 'The alert window is idle. The synthetic writer starts in 20 seconds.'
sleep 20

launch=$(epoch)
writer_started=$SECONDS
docker exec -w "$harness_dir" -e "WP2_RECOVERY_ATTEMPT=$token" "$app_container" sh -c '
    umask 077
    printf "%s\n" "$$" > "$1"
    shift
    exec timeout -k 5s 280s env -i PATH=/usr/local/bin:/usr/bin:/bin PYTHONPATH="$PWD" \
        CHAT_METRICS_ENABLED=true CHAT_METRICS_INTERVAL_SECONDS=5 WP2_LANGSMITH_ENABLED=false \
        CHAT_METRICS_ENDPOINT=http://prometheus:9090/api/v1/otlp/v1/metrics "$@"
' sh "$pidfile" "$app_python" -u scripts/smoke_chat_observability.py \
    --successes 2 --failures 4 --rounds 15 --hold-seconds 15 >"$attempt/synthetic.log" 2>&1 &
writer_pid=$!
log 'Synthetic writer started. Watch for Pending and Firing during the first minute.'

selector='{__name__=~"chat_turns_total|chat_delivery_duration_seconds_count"}[1m]'
capture() {
    local phase=$1 cutoff=$2 expected=$3 maximum=$4 until=$5 found code
    while [ "$SECONDS" -lt "$until" ]; do
        deadline_ok
        kill -0 "$writer_pid" 2>/dev/null || die "writer exited during $phase"
        if query "$selector" "$attempt/$phase.candidate.json"; then
            code=0
            found=$(evidence select "$attempt" "$phase" "$launch" "$cutoff" "$expected" "$maximum" \
                2>>"$attempt/diagnostics.log") || code=$?
            if [ "$code" -eq 0 ]; then
                remote_writer check || die "writer was no longer running at $phase"
                mv "$attempt/$phase.validated.json" "$attempt/$phase.json"
                printf '%s\n' "$found"
                return
            fi
            [ "$code" -eq 75 ] || die "invalid $phase evidence; see diagnostics.log"
        fi
        sleep 2
    done
    die "timed out capturing $phase"
}

while [ "$((SECONDS - writer_started))" -lt 75 ]; do
    kill -0 "$writer_pid" 2>/dev/null || die 'writer exited during the alert warm-up'
    sleep 2
done
writer=$(capture before-outage "$launch" '' 60 "$((writer_started + 120))")
printf '%s\n' "$writer" > "$attempt/writer.txt"
log "Valid pre-outage snapshot for $writer. Stopping Prometheus only."
bounded 18 "${monitoring[@]}" stop -t 5 prometheus
epoch > "$attempt/outage-start.txt"
sleep 20
epoch > "$attempt/outage-end.txt"
log 'Restarting Prometheus. The original writer is still required.'
remote_writer check || die 'writer exited during the outage'
bounded 18 "${monitoring[@]}" start prometheus
wait_prometheus
capture after-outage "$(cat "$attempt/outage-end.txt")" "$writer" 89 "$((writer_started + 215))" >/dev/null
evidence reconcile "$attempt" | tee "$attempt/recovery.json"
log 'Cumulative recovery reconciled. Leaving the writer to finish its planned workload.'

while kill -0 "$writer_pid" 2>/dev/null; do
    deadline_ok
    [ "$((SECONDS - writer_started))" -lt 295 ] || die 'synthetic workload did not exit in time'
    sleep 2
done
wait "$writer_pid" || die 'synthetic harness failed; see synthetic.log'
log 'Writer finished. Grafana stays up for 145 seconds to capture recovery to Normal.'
sleep 145
deadline_ok
log 'Alert observation window ended. Save the actual state evidence separately.'
)
