"""Publish separately authorized key-only quota snapshots and supervise the WP3D run."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import ssl
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from enum import StrEnum
from pathlib import Path
from time import monotonic, sleep

from backend.evaluation.request_guard import QUOTA_MAX_AGE, EvaluationGuardUnavailable
from scripts.run_wp3d_baseline import (
    ANSWER_DEPTH_PLAN,
    AS_BYTES,
    CAPS,
    FINAL_PANEL_AUTHORIZATION,
    FINAL_PANEL_PLAN,
    GRACE_SECONDS,
    MODEL,
    QUOTA_SOURCE,
    TURN_WINDOW,
    UPSTREAM,
    approved_daily_batch_limit,
    grant_limits,
    is_digest,
    private,
    read_private,
    require,
    utc_time,
    worker_environment,
)

AUTHORIZATION = "wp3d-key-quota-metadata-only-v1"
KEY_ENDPOINT = "https://openrouter.ai/api/v1/key"
SCHEDULE = (480, 1020)
STARTUP_MAX = 60
REQUEST_SECONDS = 15
CREDENTIAL_SECONDS = 5
CLOCK_SKEW = 5
MAX_BODY = 16_384


class MetadataFailure(StrEnum):
    DEADLINE = "deadline or socket timeout"
    TRANSPORT = "network or protocol failure"
    RATE_LIMIT = "HTTP rate limit"
    HTTP_REJECTION = "HTTP rejection"
    RESPONSE = "ineligible or malformed response"
    EVIDENCE = "quota evidence invalid or unavailable"
    ADMISSION = "quota admission failed"
    SLOT = "quota slot unavailable or already claimed"


class MetadataError(EvaluationGuardUnavailable):
    def __init__(self, reason: MetadataFailure, *, phase=""):
        self.reason = reason
        prefix = f"{phase} key metadata" if phase else "key metadata"
        super().__init__(f"{prefix}: {reason}")


@dataclass(frozen=True)
class Approval:
    approval_sha256: str
    evidence_sha256: str
    identity: dict
    scratch: Path
    ledger: Path
    initial_quota: Path
    refresh_files: tuple[Path, ...]
    ends: datetime
    reset: datetime
    collection_seconds: int


def _json_object(data):
    def pairs(items):
        row = dict(items)
        if len(items) != len(row):
            raise ValueError("duplicate JSON field")
        return row

    row = json.loads(data, object_pairs_hook=pairs)
    require(isinstance(row, dict), "quota metadata must be a JSON object")
    return row


def _read_control(path, expected=None):
    require(
        path.is_absolute() and path.resolve() == path,
        "metadata input must have a canonical absolute path",
    )
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as file:
        details = os.fstat(file.fileno())
        require(
            stat.S_ISREG(details.st_mode)
            and details.st_uid == os.getuid()
            and not details.st_mode & 0o077,
            "metadata input must be an owner-only regular file",
        )
        payload = file.read(MAX_BODY + 1)
    require(len(payload) <= MAX_BODY, "metadata input exceeds its byte limit")
    sha = hashlib.sha256(payload).hexdigest()
    require(expected is None or expected == sha, "quota metadata input digest differs")
    return _json_object(payload), sha


def _midnight(now):
    return now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)


def _check_schedule(duration, slot_count):
    usable = QUOTA_MAX_AGE.total_seconds() - TURN_WINDOW
    last = SCHEDULE[slot_count - 1] if slot_count else 0
    require(
        duration <= CAPS["max_application_seconds"]
        and duration > TURN_WINDOW
        and SCHEDULE[0] + REQUEST_SECONDS + CLOCK_SKEW < usable
        and SCHEDULE[1] + REQUEST_SECONDS + CLOCK_SKEW < SCHEDULE[0] + usable
        and STARTUP_MAX + duration - TURN_WINDOW < last + usable,
        "scheduled metadata cannot preserve the approved submit window",
    )


def load_approval(path, expected, key):
    """Validate the opt-in metadata authorization and its dated counter evidence."""
    require(
        is_digest(expected), "an independently approved metadata digest is required"
    )
    row, sha = _read_control(path, expected)
    now = datetime.now(UTC)
    identity = row["identity"]
    require(
        row["authorization"] == AUTHORIZATION
        and set(identity) == {"key_sha256", "pool_id", "grant_id", "model", "upstream"}
        and identity["key_sha256"] == hashlib.sha256(key.encode()).hexdigest()
        and isinstance(identity["pool_id"], str)
        and bool(identity["pool_id"].strip())
        and re.fullmatch(r"[A-Za-z0-9_-]{12,80}", identity["grant_id"])
        and identity["model"] == MODEL
        and identity["upstream"] == UPSTREAM,
        "metadata approval does not cover this exact key, route or pool",
    )
    starts, ends = (utc_time(row[field]) for field in ("starts_at", "ends_at"))
    reset = _midnight(now)
    require(
        starts.date() == now.date()
        and starts <= now < ends <= reset
        and type(row["collection_seconds"]) is int
        and is_digest(row["evidence_sha256"]),
        "metadata approval window or dated evidence is unavailable",
    )
    evidence_path = Path(row["evidence_path"])
    evidence, evidence_sha = _read_control(evidence_path, row["evidence_sha256"])
    require(
        evidence["identity"] == identity
        and evidence["endpoint"] == KEY_ENDPOINT
        and evidence["source"] == QUOTA_SOURCE
        and evidence["units"] == "requests"
        and evidence["reset_policy"] == "utc_midnight"
        and utc_time(evidence["reset_at"]) == reset
        and utc_time(evidence["verified_at"]).date() == now.date()
        and utc_time(evidence["verified_at"])
        <= now
        < ends
        <= utc_time(evidence["valid_until"]),
        "dated authoritative free-request counter and reset proof differ",
    )
    scratch, ledger, initial = (
        Path(row[field]) for field in ("scratch", "ledger", "initial_quota")
    )
    require(isinstance(row["refresh_files"], list), "invalid metadata quota slots")
    slots = tuple(Path(value) for value in row["refresh_files"])
    roots = (scratch, ledger.parent)
    require(
        scratch.is_relative_to(Path("/tmp"))
        and all(
            root.is_absolute()
            and root.resolve() == root
            and private(root, directory=True)
            for root in roots
        )
        and not (
            scratch.is_relative_to(ledger.parent)
            or ledger.parent.is_relative_to(scratch)
        )
        and ledger.resolve() == ledger
        and len(slots) <= len(SCHEDULE)
        and len({initial, *slots}) == len(slots) + 1
        and all(
            item.is_absolute()
            and item.resolve() == item
            and not any(item.is_relative_to(root) for root in roots)
            for item in (path, evidence_path, initial, *slots)
        )
        and all(private(item.parent, directory=True) for item in (initial, *slots)),
        "metadata inputs or slots are outside the approved private layout",
    )
    require(
        len(
            {path, evidence_path, initial, *slots, *map(_claim_path, (initial, *slots))}
        )
        == 2 + 2 * (1 + len(slots)),
        "automated quota claim paths must be distinct from approved inputs and slots",
    )
    _check_schedule(row["collection_seconds"], len(slots))
    return Approval(
        sha,
        evidence_sha,
        identity,
        scratch,
        ledger,
        initial,
        slots,
        ends,
        reset,
        row["collection_seconds"],
    )


@contextmanager
def _time_limit(seconds, failure):
    def expired(_signal, _frame):
        raise failure

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def fetch_key_metadata(key):
    """Read the fixed HTTPS key resource once with a total deadline and byte limit."""
    with _time_limit(REQUEST_SECONDS, MetadataError(MetadataFailure.DEADLINE)):
        return _fetch_key_metadata(key)


def _fetch_key_metadata(key):
    try:
        connection = http.client.HTTPSConnection(
            "openrouter.ai",
            timeout=REQUEST_SECONDS,
            context=ssl.create_default_context(),
        )
        try:
            connection.request(
                "GET",
                "/api/v1/key",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Accept": "application/json",
                    "Accept-Encoding": "identity",
                    "Cache-Control": "no-cache, no-store",
                },
            )
            response = connection.getresponse()
            if response.status == 429:
                raise MetadataError(MetadataFailure.RATE_LIMIT)
            if response.status != 200:
                raise MetadataError(MetadataFailure.HTTP_REJECTION)
            if not (
                response.getheader("Content-Type", "").split(";", 1)[0].lower().strip()
                == "application/json"
                and response.getheader("Content-Encoding", "identity") == "identity"
                and response.getheader("Age", "0") == "0"
            ):
                raise MetadataError(MetadataFailure.RESPONSE)
            payload = response.read(MAX_BODY + 1)
            if len(payload) > MAX_BODY:
                raise MetadataError(MetadataFailure.RESPONSE)
            date = response.getheader("Date")
        finally:
            connection.close()
    except TimeoutError:
        raise MetadataError(MetadataFailure.DEADLINE) from None
    except (OSError, http.client.HTTPException, ValueError):
        raise MetadataError(MetadataFailure.TRANSPORT) from None
    try:
        return date, _json_object(payload)
    except (ValueError, EvaluationGuardUnavailable):
        raise MetadataError(MetadataFailure.RESPONSE) from None


def _publish(path, row):
    """Atomically publish one immutable owner-only slot without overwriting a receipt."""
    require(
        path.parent.resolve() == path.parent and private(path.parent, directory=True),
        "quota metadata slot directory changed",
    )
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".wp3d-quota-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            os.fchmod(file.fileno(), 0o600)
            json.dump(row, file, sort_keys=True)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.link(temp, path, follow_symlinks=False)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        os.unlink(temp)


def _claim_path(path):
    return path.with_name(f".{path.name}.metadata-claim")


def _read_slot(config, path, key, fetch, deadline):
    phase = "initial" if path == config.initial_quota else "refresh"
    # Claim before transport. An interrupted or uncertain GET cannot be retried.
    try:
        _publish(
            _claim_path(path),
            {"approval_sha256": config.approval_sha256, "slot": path.name},
        )
    except FileExistsError:
        raise MetadataError(MetadataFailure.SLOT, phase=phase) from None
    try:
        return _observe(config, key, fetch, deadline)
    except MetadataError as exc:
        raise MetadataError(exc.reason, phase=phase) from None


def _observe(config, key, fetch, deadline):
    started = datetime.now(UTC)
    tick = monotonic()
    if started + timedelta(seconds=REQUEST_SECONDS) > min(
        config.ends, config.reset, deadline
    ):
        raise MetadataError(MetadataFailure.DEADLINE)
    date, payload = fetch(key)
    completed = datetime.now(UTC)
    elapsed = monotonic() - tick
    if (
        completed - started > timedelta(seconds=REQUEST_SECONDS)
        or elapsed > REQUEST_SECONDS
    ):
        raise MetadataError(MetadataFailure.DEADLINE)
    try:
        server_time = parsedate_to_datetime(date)
        counts = payload["data"]["free_model_daily_requests"]
        used, limit, remaining = (
            counts[name] for name in ("used", "limit", "remaining")
        )
        require(
            timedelta(0) <= completed - started
            and 0 <= elapsed
            and abs((completed - started).total_seconds() - elapsed) <= CLOCK_SKEW
            and server_time.utcoffset() == timedelta(0)
            and started - timedelta(seconds=CLOCK_SKEW)
            <= server_time
            <= completed + timedelta(seconds=CLOCK_SKEW)
            and server_time.date()
            == started.date()
            == config.reset.date() - timedelta(days=1)
            and (
                "pool_id" not in counts
                or counts["pool_id"] == config.identity["pool_id"]
            )
            and ("units" not in counts or counts["units"] == "requests")
            and (
                "reset_at" not in counts or utc_time(counts["reset_at"]) == config.reset
            )
            and all(
                type(value) is int and value >= 0 for value in (used, limit, remaining)
            )
            and used + remaining == limit,
            "key metadata freshness, pool, units, reset or integer request counts differ",
        )
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        EvaluationGuardUnavailable,
    ):
        raise MetadataError(MetadataFailure.EVIDENCE) from None
    return {
        **config.identity,
        "source": QUOTA_SOURCE,
        "observed_at": min(started, server_time).isoformat(),
        "reset_at": config.reset.isoformat(),
        "used": used,
        "limit": limit,
        "remaining": remaining,
        "metadata": {
            "completed_at": completed.isoformat(),
            "response_date": server_time.isoformat(),
            "approval_sha256": config.approval_sha256,
            "evidence_sha256": config.evidence_sha256,
        },
    }


def publish_initial(config, key, *, fetch=None):
    now = datetime.now(UTC)
    if any(
        os.path.lexists(slot) for slot in (config.initial_quota, *config.refresh_files)
    ):
        raise MetadataError(MetadataFailure.SLOT, phase="initial")
    if now + timedelta(
        seconds=STARTUP_MAX + config.collection_seconds + GRACE_SECONDS
    ) > min(config.ends, config.reset):
        raise MetadataError(MetadataFailure.DEADLINE, phase="initial")
    row = _read_slot(
        config, config.initial_quota, key, fetch or fetch_key_metadata, config.ends
    )
    _publish(config.initial_quota, row)
    return config.initial_quota


def _initial(config):
    row, sha = _read_control(config.initial_quota)
    observed = utc_time(row["observed_at"])
    require(
        all(row.get(k) == v for k, v in config.identity.items())
        and row["source"] == QUOTA_SOURCE
        and utc_time(row["reset_at"]) == config.reset
        and row["metadata"]["approval_sha256"] == config.approval_sha256
        and row["metadata"]["evidence_sha256"] == config.evidence_sha256,
        "initial metadata receipt does not match the approved scope",
    )
    return observed, sha


def run_schedule(config, key, deadline, *, poll, wait=sleep, fetch=None):
    """Fill future slots independently of submits and stop with the child or deadline."""
    observed, _ = _initial(config)
    launched, tick = datetime.now(UTC), monotonic()
    pending = iter(zip(SCHEDULE, config.refresh_files, strict=False))
    next_slot = next(pending, None)
    while (status := poll()) is None:
        now = datetime.now(UTC)
        require(
            now < deadline
            and 0 <= monotonic() - tick
            and abs((now - launched).total_seconds() - (monotonic() - tick))
            <= CLOCK_SKEW,
            "metadata schedule reached its deadline or the clock changed",
        )
        if next_slot and (deadline - now).total_seconds() > TURN_WINDOW:
            offset, path = next_slot
            remaining = (observed + timedelta(seconds=offset) - now).total_seconds()
            if remaining <= 0:
                if remaining < -CLOCK_SKEW:
                    raise MetadataError(MetadataFailure.DEADLINE, phase="refresh")
                if not (
                    not os.path.lexists(path)
                    and path.parent.resolve() == path.parent
                    and private(path.parent, directory=True)
                ):
                    raise MetadataError(MetadataFailure.SLOT, phase="refresh")
                row = _read_slot(
                    config, path, key, fetch or fetch_key_metadata, deadline
                )
                if (status := poll()) is not None:
                    return status
                _publish(path, row)
                next_slot = next(pending, None)
                continue
        else:
            remaining = 1
        wait(min(1, remaining, (deadline - now).total_seconds()))
    return status


def _checked_grant(config, path, expected):
    require(
        is_digest(expected),
        "an independently approved application grant digest is required",
    )
    row, _ = _read_control(path, expected)
    approved_daily_batch_limit(row)
    observed, initial_sha = _initial(config)
    now = datetime.now(UTC)
    deadline = now + timedelta(seconds=config.collection_seconds)
    start, end = (utc_time(row[field]) for field in ("starts_at", "ends_at"))
    attempts, spend = grant_limits(row["authorization"])
    require(
        all(
            not path.is_relative_to(root)
            for root in (config.scratch, config.ledger.parent)
        )
        and row["identity"] == config.identity
        and row["scratch"] == str(config.scratch)
        and row["ledger"] == str(config.ledger)
        and row["initial_quota"] == str(config.initial_quota)
        and row["initial_quota_sha256"] == initial_sha
        and row["refresh_files"] == list(map(str, config.refresh_files))
        and row["collection_seconds"] == config.collection_seconds
        and row["allowed_attempts"] == attempts
        and type(row["demo_reserve"]) is int
        and row["demo_reserve"] >= 20
        and row["grace_seconds"] == GRACE_SECONDS
        and row["spend_usd"] == spend
        and start <= now < end <= min(config.ends, config.reset)
        and timedelta(0) <= now - observed <= timedelta(seconds=STARTUP_MAX)
        and deadline + timedelta(seconds=GRACE_SECONDS) <= end
        and all(
            not os.path.lexists(slot) and not os.path.lexists(_claim_path(slot))
            for slot in config.refresh_files
        ),
        "application grant, slots or startup window differs from metadata approval",
    )
    return deadline, row["plan_sha256"]


def run_operator(config, key, args):
    """Keep the metadata helper outside the application worker and stop both together."""
    deadline, approved_plan_sha = _checked_grant(config, args.grant, args.grant_sha256)
    plan, plan_sha = read_private(args.plan)
    require(plan_sha == approved_plan_sha, "worker plan differs from the grant")
    schema = plan["schema_version"]
    grant, _ = _read_control(args.grant, args.grant_sha256)
    panel = schema == FINAL_PANEL_PLAN
    require(
        panel == (grant["authorization"] == FINAL_PANEL_AUTHORIZATION),
        "worker and grant panel scopes differ",
    )
    controls = worker_environment(schema)
    if schema == ANSWER_DEPTH_PLAN:
        require(
            (plan.get("environment") or {}).get("environment") == controls,
            "reviewed Analyst worker environment differs",
        )
    environment = {
        **controls,
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "OPENBLAS_NUM_THREADS": "2",
        "OPENROUTER_API_KEY": key,
    }
    for name, suffix in {
        "HOME": "home",
        "TMPDIR": "tmp",
        "XDG_CACHE_HOME": "cache",
        "HF_HOME": "hf",
        "NLTK_DATA": "nltk",
    }.items():
        path = config.scratch / suffix
        require(
            path.resolve() == path and private(path, directory=True),
            "application scratch directory is unavailable",
        )
        environment[name] = str(path)
    command = [
        "taskset",
        "-c",
        args.cpuset,
        "prlimit",
        f"--as={AS_BYTES}:{AS_BYTES}",
        "timeout",
        "--signal=INT",
        f"--kill-after={GRACE_SECONDS}s",
        f"{config.collection_seconds}s",
        sys.executable,
        "-m",
        "scripts.run_wp3d_baseline",
        "collect",
        "--archive",
        str(args.archive),
        "--scratch",
        str(config.scratch),
        "--pilot-support",
        str(args.pilot_support),
        "--plan",
        str(args.plan),
        "--grant",
        str(args.grant),
        "--grant-sha256",
        args.grant_sha256,
    ]
    child = None
    groq_fd = None
    interrupted = False

    def defer_interrupt(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    try:
        if panel:
            groq_fd, writer = os.pipe()
            try:
                os.write(writer, args.panel_groq_key.encode("ascii") + b"\n")
            finally:
                os.close(writer)
            command.extend(
                (
                    "--panel-release",
                    str(args.panel_release),
                    "--panel-release-sha256",
                    args.panel_release_sha256,
                    "--groq-key-fd",
                    str(groq_fd),
                )
            )
        # An interrupt during Popen must not orphan the new process group.
        handlers = {}
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                handlers[signum] = signal.signal(signum, defer_interrupt)
            if groq_fd is None:
                child = subprocess.Popen(
                    command, env=environment, start_new_session=True
                )
            else:
                child = subprocess.Popen(
                    command,
                    env=environment,
                    start_new_session=True,
                    pass_fds=(groq_fd,),
                )
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
        if interrupted:
            raise KeyboardInterrupt
        return run_schedule(config, key, deadline, poll=child.poll)
    finally:
        if groq_fd is not None:
            os.close(groq_fd)
        if child is not None and child.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def _key(fd):
    require(fd >= 3, "an approved inherited credential file descriptor is required")
    with (
        _time_limit(
            CREDENTIAL_SECONDS,
            EvaluationGuardUnavailable(
                "approved credential descriptor exceeded its time limit"
            ),
        ),
        os.fdopen(fd, "rb") as stream,
    ):
        value = stream.readline(514).removesuffix(b"\n")
    require(
        re.fullmatch(rb"[!-~]{1,512}", value) is not None,
        "invalid credential file descriptor",
    )
    return value.decode("ascii")


def _terminate(_signal, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("initial", "run"):
        command = commands.add_parser(mode)
        command.add_argument("--approval", type=Path, required=True)
        command.add_argument("--approval-sha256", required=True)
        command.add_argument("--key-fd", type=int, required=True)
    for field in ("archive", "pilot-support", "plan", "grant"):
        commands.choices["run"].add_argument(f"--{field}", type=Path, required=True)
    commands.choices["run"].add_argument("--grant-sha256", required=True)
    commands.choices["run"].add_argument("--cpuset", required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    signal.signal(signal.SIGTERM, _terminate)
    try:
        require(
            not any(
                os.environ.get(name)
                for name in (
                    "OFFLINE_NETWORK_LOG",
                    "SSLKEYLOGFILE",
                    "SSL_CERT_FILE",
                    "SSL_CERT_DIR",
                )
            ),
            "live metadata requires the approved clean environment",
        )
        key = _key(args.key_fd)
        config = load_approval(args.approval, args.approval_sha256, key)
        if args.mode == "initial":
            publish_initial(config, key)
            return 0
        return run_operator(config, key, args)
    except MetadataError as exc:
        print(str(exc), file=sys.stderr)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        EvaluationGuardUnavailable,
    ):
        print("invalid or unavailable quota metadata control", file=sys.stderr)
    except KeyboardInterrupt:
        print("quota metadata procedure interrupted", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    sys.exit(main())
