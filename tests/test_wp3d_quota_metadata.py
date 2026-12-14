import hashlib
import json
from datetime import UTC, timedelta
from email.utils import format_datetime

import pytest

from backend.evaluation.request_guard import EvaluationGuard, EvaluationGuardUnavailable
from scripts.run_wp3d_baseline import (
    BASELINE_PLAN,
    MODEL,
    QUOTA_SOURCE,
    UPSTREAM,
    SubmitWindow,
    read_quota,
)
from tests.test_wp3d_quota_refresh import fake_clock

KEY = "offline-metadata-key"


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    from scripts import wp3d_quota_metadata as metadata

    clock = fake_clock(monkeypatch)
    monkeypatch.setattr(metadata, "datetime", clock)
    monkeypatch.setattr(metadata, "monotonic", lambda: clock.elapsed)
    root = tmp_path / "slots"
    root.mkdir(mode=0o700)
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    ledger = tmp_path / "ledger"
    ledger.mkdir(mode=0o700)
    identity = {
        "key_sha256": hashlib.sha256(KEY.encode()).hexdigest(),
        "pool_id": "verified-pool",
        "grant_id": "fixture-grant-id",
        "model": MODEL,
        "upstream": UPSTREAM,
    }
    reset = clock.now().replace(hour=0) + timedelta(days=1)
    end = clock.now() + timedelta(minutes=34)
    proof = {
        "identity": identity,
        "endpoint": metadata.KEY_ENDPOINT,
        "source": QUOTA_SOURCE,
        "units": "requests",
        "reset_policy": "utc_midnight",
        "reset_at": reset.isoformat(),
        "verified_at": (clock.now() - timedelta(minutes=1)).isoformat(),
        "valid_until": end.isoformat(),
    }

    def write(name, row):
        path = root / name
        path.write_text(json.dumps(row))
        path.chmod(0o600)
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    evidence_path, evidence_sha256 = write("evidence.json", proof)
    approval = {
        "authorization": metadata.AUTHORIZATION,
        "identity": identity,
        "evidence_path": str(evidence_path),
        "evidence_sha256": evidence_sha256,
        "scratch": str(scratch),
        "ledger": str(ledger / "ledger.json"),
        "initial_quota": str(root / "initial.json"),
        "refresh_files": [str(root / "first.json"), str(root / "second.json")],
        "starts_at": clock.now().isoformat(),
        "ends_at": end.isoformat(),
        "collection_seconds": 1800,
    }
    calls = []

    def fetch(key):
        assert key == KEY
        calls.append(clock.elapsed)
        clock.advance(4)
        used = 50 if len(calls) == 3 else len(calls) * 5
        return (
            format_datetime(clock.now(UTC), usegmt=True),
            {
                "data": {
                    "free_model_daily_requests": {
                        "used": used,
                        "limit": 160,
                        "remaining": 160 - used,
                    },
                    "limit_remaining": 123.456,
                },
            },
        )

    return metadata, clock, approval, proof, write, fetch, calls


def test_schedule_supplies_both_slots_to_one_active_guard(inputs):
    metadata, clock, approval, _, write, fetch, calls = inputs
    path, sha = write("approval.json", approval)
    config = metadata.load_approval(path, sha, KEY)
    initial = metadata.publish_initial(config, KEY, fetch=fetch)
    identity = approval["identity"]
    quota, _ = read_quota(initial, identity, 20)
    clock.advance(20)
    deadline = clock.now() + timedelta(seconds=1800)
    submits = iter(range(24, 1640, 80))
    next_submit = next(submits)

    with EvaluationGuard(
        config.ledger,
        quota=quota,
        max_attempts=120,
        fixed_provider=UPSTREAM,
        quota_scope="a" * 64,
        max_refreshes=2,
    ) as guard:
        window = SubmitWindow(
            guard, "a" * 64, identity, 20, config.refresh_files, deadline
        )

        def wait(seconds):
            nonlocal next_submit
            target = clock.elapsed + seconds
            while next_submit is not None and next_submit < target:
                clock.advance(next_submit - clock.elapsed)
                window.check()
                guard.reserve("llm", provider="openrouter", model=MODEL)
                next_submit = next(submits, None)
            clock.advance(target - clock.elapsed)

        metadata.run_schedule(
            config,
            KEY,
            deadline,
            poll=lambda: 0 if next_submit is None else None,
            wait=wait,
            fetch=fetch,
        )
        receipts = guard.state["days"][guard.day]["refreshes"]
        assert [row["ceiling"] for row in receipts] == [120, 90]
        assert [row["uncertain_reservations_debited"] for row in receipts] == [9, 15]
        assert guard.attempts == 21

    assert calls == [0, 480, 1020]
    for slot in (initial, *config.refresh_files):
        assert slot.stat().st_mode & 0o777 == 0o600
        assert KEY not in slot.read_text()
        assert "limit_remaining" not in slot.read_text()
    assert clock.elapsed < 1680


def test_failed_or_pending_get_cannot_be_replayed(inputs):
    metadata, _, approval, _, write, _, _ = inputs
    path, sha = write("approval.json", approval)
    config = metadata.load_approval(path, sha, KEY)
    calls = []

    def unavailable(key):
        calls.append(key)
        with pytest.raises(EvaluationGuardUnavailable, match="already claimed"):
            metadata.publish_initial(config, key, fetch=unavailable)
        raise EvaluationGuardUnavailable("uncertain request")

    with pytest.raises(EvaluationGuardUnavailable, match="uncertain request"):
        metadata.publish_initial(config, KEY, fetch=unavailable)
    with pytest.raises(EvaluationGuardUnavailable, match="already claimed"):
        metadata.publish_initial(config, KEY, fetch=unavailable)
    assert calls == [KEY]
    assert metadata._claim_path(config.initial_quota).is_file()
    assert not config.initial_quota.exists()


@pytest.mark.parametrize(
    "field", ["pool_id", "reset_at", "units", "used", "limit", "remaining"]
)
def test_malformed_authoritative_counter_cannot_publish(inputs, field):
    metadata, _, approval, _, write, fetch, calls = inputs
    path, sha = write("approval.json", approval)
    config = metadata.load_approval(path, sha, KEY)

    def wrong(key):
        date, row = fetch(key)
        row["data"]["free_model_daily_requests"][field] = False
        return date, row

    with pytest.raises(EvaluationGuardUnavailable):
        metadata.publish_initial(config, KEY, fetch=wrong)
    assert not config.initial_quota.exists()
    assert calls == [0]


@pytest.mark.parametrize(
    "changed",
    [
        "wrong_key",
        "wrong_pool",
        "billing",
        "wrong_reset",
        "stale",
        "inside_ledger",
        "inside_scratch",
    ],
)
def test_unapproved_or_unusable_input_fails_before_dispatch(inputs, changed):
    from pathlib import Path

    metadata, clock, approval, proof, write, _, calls = inputs
    key = "wrong-key" if changed == "wrong_key" else KEY
    if changed == "wrong_pool":
        proof["identity"] = {**proof["identity"], "pool_id": "other"}
    elif changed == "billing":
        proof["units"] = "usd"
    elif changed == "wrong_reset":
        proof["reset_at"] = approval["ends_at"]
    elif changed == "stale":
        proof["verified_at"] = (clock.now() - timedelta(days=1)).isoformat()
    elif changed.startswith("inside"):
        root = (
            Path(approval["scratch"])
            if changed == "inside_scratch"
            else Path(approval["ledger"]).parent
        )
        nested = root / "nested"
        nested.mkdir(mode=0o700)
        approval["refresh_files"][0] = str(nested / "unapproved.json")
    _, approval["evidence_sha256"] = write("evidence.json", proof)
    path, sha = write("approval.json", approval)
    with pytest.raises(EvaluationGuardUnavailable):
        metadata.load_approval(path, sha, key)
    assert calls == []


@pytest.mark.parametrize("failure", ["stale", "billing", "capacity", "replay"])
def test_first_unusable_refresh_stops_without_second_read(inputs, failure):
    metadata, clock, approval, _, write, fetch, calls = inputs
    path, sha = write("approval.json", approval)
    config = metadata.load_approval(path, sha, KEY)
    metadata.publish_initial(config, KEY, fetch=fetch)
    first_response_date = json.loads(config.initial_quota.read_bytes())["metadata"][
        "response_date"
    ]
    clock.advance(20)

    def fault(key):
        date, row = fetch(key)
        if failure == "stale":
            date = format_datetime(clock.now(UTC) - timedelta(minutes=3), usegmt=True)
        elif failure == "billing":
            row["data"].pop("free_model_daily_requests")
        elif failure == "replay":
            from datetime import datetime

            date = format_datetime(
                datetime.fromisoformat(first_response_date), usegmt=True
            )
        else:
            raise EvaluationGuardUnavailable("key metadata capacity stop")
        return date, row

    with pytest.raises(EvaluationGuardUnavailable):
        metadata.run_schedule(
            config,
            KEY,
            clock.now() + timedelta(minutes=30),
            poll=lambda: None,
            wait=clock.advance,
            fetch=fault,
        )
    assert calls == [0, 480]
    assert all(not path.exists() for path in config.refresh_files)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        (None, None),
        ("capacity", "HTTP rate limit"),
        ("redirect", "HTTP rejection"),
        ("oversize", "ineligible or malformed response"),
        ("cached", "ineligible or malformed response"),
        ("malformed", "ineligible or malformed response"),
        ("network", "network or protocol failure"),
        ("socket_timeout", "deadline or socket timeout"),
    ],
)
def test_https_transport_has_one_pinned_get_and_no_redirect_or_retry(
    inputs, monkeypatch, fault, reason
):
    metadata, clock, _, _, _, _, _ = inputs
    events = []

    class Connection:
        status = {"capacity": 429, "redirect": 302}.get(fault, 200)

        def __init__(self, host, *, timeout, context):
            assert host == "openrouter.ai"
            assert timeout == 15
            assert context.check_hostname
            events.append("open")

        def request(self, method, path, *, headers):
            events.append("request")
            assert (method, path) == ("GET", "/api/v1/key")
            assert headers["Authorization"] == f"Bearer {KEY}"
            assert headers["Cache-Control"] == "no-cache, no-store"
            if fault == "network":
                raise OSError("raw transport diagnostic")
            if fault == "socket_timeout":
                raise TimeoutError("raw transport diagnostic")

        def getresponse(self):
            events.append("response")
            return self

        def getheader(self, key, default=None):
            return {
                "Date": format_datetime(clock.now(UTC), usegmt=True),
                "Content-Type": "application/json",
                "Location": "https://different.example",
                "Age": "1" if fault == "cached" else "0",
            }.get(key, default)

        def read(self, count):
            assert count == metadata.MAX_BODY + 1
            events.append("read")
            if fault == "oversize":
                return b" " * count
            return b"raw transport diagnostic" if fault == "malformed" else b"{}"

        def close(self):
            events.append("close")

    monkeypatch.setattr(metadata.http.client, "HTTPSConnection", Connection)
    if fault:
        with pytest.raises(EvaluationGuardUnavailable, match="key metadata") as error:
            metadata.fetch_key_metadata(KEY)
        assert str(error.value) == f"key metadata: {reason}"
        assert KEY not in str(error.value)
        assert "raw transport diagnostic" not in str(error.value)
    else:
        assert metadata.fetch_key_metadata(KEY)[1] == {}
    assert events.count("request") == 1
    assert events[-1] == "close"
    if fault in {"capacity", "redirect", "cached", "network", "socket_timeout"}:
        assert "read" not in events


def test_http_and_credential_timers_are_separate(inputs, monkeypatch):
    import os

    metadata = inputs[0]
    timers = []
    monkeypatch.setattr(
        metadata.signal, "setitimer", lambda _, seconds: timers.append(seconds)
    )
    monkeypatch.setattr(metadata, "_fetch_key_metadata", lambda key: key)
    assert metadata.fetch_key_metadata(KEY) == KEY
    reader, writer = os.pipe()
    with os.fdopen(writer, "wb") as stream:
        stream.write(f"{KEY}\n".encode())
    assert metadata._key(reader) == KEY
    assert timers == [15, 0, 5, 0]


def test_valid_slow_initial_read_is_admitted(inputs):
    metadata, clock, approval, _, write, fetch, calls = inputs
    path, sha = write("approval.json", approval)
    config = metadata.load_approval(path, sha, KEY)

    def slow(key):
        clock.advance(4)
        return fetch(key)

    receipt = metadata.publish_initial(config, KEY, fetch=slow)
    quota, _ = read_quota(receipt, config.identity, 20)
    assert quota["remaining_requests"] == 155
    assert calls == [4] and clock.elapsed == 8
    assert metadata._claim_path(receipt).is_file()


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("late", "deadline or socket timeout"),
        ("transport", "network or protocol failure"),
    ],
)
def test_finalizer_reports_safe_initial_failure_without_launch_or_replay(
    inputs, monkeypatch, fault, reason
):
    import sys

    from scripts import finalize_wp3d_grant as finalizer

    metadata, clock, approval, _, write, _, _ = inputs
    path, sha = write("approval.json", approval)
    config = metadata.load_approval(path, sha, KEY)
    requests = []

    class Connection:
        def __init__(self, *_, **_options):
            pass

        def request(self, *_args, **_kwargs):
            requests.append(1)
            if fault == "transport":
                raise OSError("raw transport diagnostic")
            clock.advance(16)

        def getresponse(self):
            return self

        status = 200

        def getheader(self, name, default=None):
            return {
                "Date": format_datetime(clock.now(UTC), usegmt=True),
                "Content-Type": "application/json",
            }.get(name, default)

        def read(self, _count):
            return b'{"data":{"free_model_daily_requests":{"used":5,"limit":160,"remaining":155}}}'

        def close(self):
            pass

    monkeypatch.setattr(metadata.http.client, "HTTPSConnection", Connection)
    monkeypatch.setattr(metadata, "_key", lambda _: KEY)
    monkeypatch.setattr(finalizer, "prepare", lambda *_: (config, {}, {}))
    monkeypatch.setattr(finalizer, "bind", lambda *_: pytest.fail("grant publication"))
    monkeypatch.setattr(
        metadata, "run_operator", lambda *_: pytest.fail("worker launch")
    )
    monkeypatch.setattr(metadata.os, "umask", lambda _: None)
    monkeypatch.delenv("OFFLINE_NETWORK_LOG", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["finalize"]
        + [
            item
            for field in (
                "approval",
                "template",
                "grant",
                "archive",
                "pilot-support",
                "plan",
                "approval-sha256",
                "template-sha256",
                "cpuset",
            )
            for item in (f"--{field}", "fixture")
        ]
        + ["--initial-key-fd", "3", "--run-key-fd", "4"],
    )

    with pytest.raises(SystemExit) as first:
        finalizer.main()
    assert str(first.value) == f"WP3D stopped. initial key metadata: {reason}."
    assert "raw transport diagnostic" not in str(first.value) and KEY not in str(
        first.value
    )
    with pytest.raises(
        SystemExit, match="initial key metadata: quota slot unavailable"
    ):
        finalizer.main()
    assert requests == [1]
    assert metadata._claim_path(config.initial_quota).is_file()
    assert not config.initial_quota.exists()
    assert not config.ledger.exists()


def launch_arguments(config, approval, write, now, *, change=None, plan=None):
    from types import SimpleNamespace

    plan_path, plan_sha = write("plan.json", plan or {"schema_version": BASELINE_PLAN})
    grant = {
        "authorization": "one-wp3d-v5-full-application-run",
        "identity": approval["identity"],
        "scratch": str(config.scratch),
        "ledger": str(config.ledger),
        "initial_quota": str(config.initial_quota),
        "plan_sha256": plan_sha,
        "initial_quota_sha256": hashlib.sha256(
            config.initial_quota.read_bytes()
        ).hexdigest(),
        "refresh_files": approval["refresh_files"],
        "collection_seconds": config.collection_seconds,
        "allowed_attempts": 120,
        "demo_reserve": 20,
        "grace_seconds": 15,
        "spend_usd": "0.00",
        "starts_at": now.isoformat(),
        "ends_at": approval["ends_at"],
    }
    if change:
        field, value = change
        grant[field] = value
    path, sha = write("grant.json", grant)
    return SimpleNamespace(
        grant=path,
        grant_sha256=sha,
        cpuset="0,1",
        archive=path.parent / "source.tar",
        pilot_support=path.parent / "pilot.py",
        plan=plan_path,
    )


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "capacity",
        "different_grant",
        "different_plan",
        "late_start",
        "clock_jump",
        "spawn_interruption",
    ],
)
def test_operator_supervises_existing_launcher_and_stops_with_it(
    inputs, monkeypatch, fault
):
    import signal

    metadata, clock, approval, _, write, fetch, calls = inputs
    path, sha = write("approval.json", approval)
    config = metadata.load_approval(path, sha, KEY)
    metadata.publish_initial(config, KEY, fetch=fetch)
    clock.advance(61 if fault == "late_start" else 20)
    for directory in ("home", "tmp", "cache", "hf", "nltk"):
        (config.scratch / directory).mkdir(mode=0o700)
    args = launch_arguments(
        config,
        approval,
        write,
        clock.now(),
        change=("identity", {**config.identity, "grant_id": "another-grant"})
        if fault == "different_grant"
        else None,
    )
    if fault == "different_plan":
        write("plan.json", {"schema_version": BASELINE_PLAN, "changed": True})
    monkeypatch.setenv("PYTHONHASHSEED", "37")

    commands = []
    stopped = []

    class Child:
        pid = 123

        def poll(self):
            if clock.elapsed > 800 or stopped:
                return 0
            return None

        def wait(self, timeout):
            assert timeout == 15

    def start(command, *, env, start_new_session):
        commands.append(command)
        assert start_new_session
        assert env["OPENROUTER_API_KEY"] == KEY
        assert all(KEY not in value for value in command)
        assert command[command.index("-m") + 1] == "scripts.run_wp3d_baseline"
        assert command[command.index("--grant-sha256") + 1] == args.grant_sha256
        assert "--as=5368709120:5368709120" in command
        assert env["PYTHON_DOTENV_DISABLED"] == "1"
        assert "PYTHONHASHSEED" not in env
        if fault == "spawn_interruption":
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return Child()

    def request(key):
        if fault == "capacity":
            calls.append(clock.elapsed)
            raise metadata.MetadataError(metadata.MetadataFailure.RATE_LIMIT)
        return fetch(key)

    def wait(seconds):
        clock.advance(seconds)
        if fault == "clock_jump":
            clock.current += timedelta(minutes=2)

    original_schedule = metadata.run_schedule

    def schedule(*args, **kwargs):
        return original_schedule(*args, **kwargs, wait=wait, fetch=request)

    monkeypatch.setattr(metadata, "run_schedule", schedule)
    monkeypatch.setattr(metadata.subprocess, "Popen", start)
    monkeypatch.setattr(
        metadata.os, "killpg", lambda pid, sig: stopped.append((pid, sig))
    )
    if fault is None:
        assert metadata.run_operator(config, KEY, args) == 0
        assert len(commands) == 1
        assert calls == [0, 480]
        assert stopped == []
        assert config.refresh_files[0].exists()
    elif fault == "spawn_interruption":
        with pytest.raises(KeyboardInterrupt):
            metadata.run_operator(config, KEY, args)
        assert len(commands) == 1 and calls == [0]
        assert stopped == [(123, signal.SIGINT)]
    else:
        with pytest.raises(EvaluationGuardUnavailable) as failure:
            metadata.run_operator(config, KEY, args)
        if fault == "capacity":
            assert str(failure.value) == "refresh key metadata: HTTP rate limit"
        if fault in {"different_grant", "different_plan", "late_start"}:
            assert commands == stopped == []
            assert calls == [0]
        else:
            assert len(commands) == 1
            assert calls == ([0, 480] if fault == "capacity" else [0])
            assert stopped == [(123, signal.SIGINT)]
        assert not config.refresh_files[0].exists()
    assert not config.refresh_files[1].exists()


def test_initial_operator_command_reads_one_fd_and_refuses_overwrite(
    inputs, monkeypatch, capsys
):
    import os

    metadata, _, approval, _, write, fetch, calls = inputs
    path, sha = write("approval.json", approval)
    monkeypatch.delenv("OFFLINE_NETWORK_LOG", raising=False)
    monkeypatch.setattr(metadata, "fetch_key_metadata", fetch)
    monkeypatch.setattr(metadata.os, "umask", lambda _: None)
    monkeypatch.setattr(metadata.signal, "signal", lambda *_: None)
    monkeypatch.setattr(metadata.signal, "setitimer", lambda *_: None)

    def run(digest):
        reader, writer = os.pipe()
        with os.fdopen(writer, "wb") as stream:
            stream.write(f"{KEY}\n".encode())
        return metadata.main(
            [
                "initial",
                "--approval",
                str(path),
                "--approval-sha256",
                digest,
                "--key-fd",
                str(reader),
            ]
        )

    assert run("0" * 64) == 1
    assert calls == []
    assert run(sha) == 0
    assert run(sha) == 1
    assert calls == [0]
    output = capsys.readouterr()
    assert KEY not in (output.out + output.err)


def test_supervised_command_runs_launcher_with_two_guarded_refreshes(
    inputs, monkeypatch
):
    """Run the real child entry point at the mocked subprocess boundary."""
    from queue import Queue
    from threading import Thread
    from types import SimpleNamespace

    from backend.evaluation import application_delivery
    from backend.utils.chat_limits import current_evaluation_budget
    from scripts import run_wp3d_baseline as launcher

    metadata, clock, approval, _, write, fetch, calls = inputs
    approval_path, approval_sha = write("approval.json", approval)
    config = metadata.load_approval(approval_path, approval_sha, KEY)
    initial = metadata.publish_initial(config, KEY, fetch=fetch)
    clock.advance(20)
    scratch = config.scratch
    output = scratch / "application"
    for folder in ("home", "tmp", "cache", "hf", "nltk"):
        (scratch / folder).mkdir(mode=0o700)
    support_file, support_sha = write("support.json", {})
    identifiers = launcher.suite_selection()[1]

    policy_path, policy_digest = write(
        "policy.json",
        {"version": "wp3d-transfer-redaction-v1", "values": ["fixture-only"]},
    )
    wire = {
        "analyst": {
            "endpoint": launcher.ENDPOINT,
            "model": launcher.MODEL,
            "provider": {"only": [launcher.UPSTREAM], "allow_fallbacks": False},
            "bindings": [],
        }
    }
    loaded = {
        "wire": wire,
        "roles": {},
        "effective_controls": {
            "storage_snapshot": "index@sha256:" + "b" * 64,
            "verified_storage_manifest_sha256": ["b" * 64],
            "prompts": "1" * 64,
            "settings": "2" * 64,
            "tools": "3" * 64,
            "model_admission": "4" * 64,
            "retrieval_configuration": {},
        },
    }
    args = launch_arguments(
        config,
        approval,
        write,
        clock.now(),
        change=("output", str(output)),
        plan={
            **loaded,
            "schema_version": "wp3d-full-baseline-plan-v1",
            "status": "reviewed",
            "caps": launcher.CAPS,
            "selection": identifiers,
            "capture_turn_ids": identifiers["turns"],
            "diagnostic_turn_ids": list(launcher.DIAGNOSTIC_TURNS),
            "workflow_code": {},
            "environment": {},
            "pilot_support_sha256": support_sha,
            "ledger_path": str(config.ledger),
            "assets": dict.fromkeys(
                ("storage_dir", "embedder_model_path", "postprocess_path"),
                str(initial.parent),
            ),
            "asset_controls": {},
            "serving_evidence_policy": launcher.FIXED_ROUTE_EVIDENCE_POLICY,
            "role_serving": launcher.fixed_role_serving(wire),
            "transfer_policy_path": str(policy_path),
            "transfer_policy_sha256": policy_digest,
            "authorization_evidence": "6" * 64,
        },
    )
    args.pilot_support = support_file
    monkeypatch.setattr(launcher, "source_controls", lambda _: {})
    monkeypatch.setattr(launcher, "verify_assets", lambda _: {})
    monkeypatch.setattr(launcher, "environment", lambda _: {})
    monkeypatch.setattr(
        launcher,
        "load_pilot_support",
        lambda _: SimpleNamespace(
            restrict_live_writes=lambda *_: None,
            start_scratch_watch=lambda *_: SimpleNamespace(set=lambda: None),
            enforce_transport=lambda *_: None,
        ),
    )
    indexer = SimpleNamespace(kg_search_settings={})
    monkeypatch.setattr(
        launcher, "preparation", lambda *_: (indexer, object(), object(), loaded)
    )
    monkeypatch.setattr(
        launcher,
        "verified_grant",
        lambda parsed, *_: (
            json.loads(parsed.grant.read_bytes()),
            parsed.grant_sha256,
            clock.now() + timedelta(seconds=1800),
        ),
    )
    monkeypatch.setattr(launcher.os, "sched_getaffinity", lambda _: {0, 1})
    monkeypatch.setattr(
        launcher.resource, "getrlimit", lambda _: (launcher.AS_BYTES, launcher.AS_BYTES)
    )
    monkeypatch.setattr(launcher.signal, "signal", lambda *_: None)
    monkeypatch.setattr(launcher.signal, "setitimer", lambda *_: None)
    monkeypatch.setattr(launcher.os, "umask", lambda *_: None)

    def forbid_signal(*_args):
        pytest.fail("mock subprocess must never signal an actual process")

    monkeypatch.setattr(metadata.os, "killpg", forbid_signal)
    permission, ready = Queue(), Queue()
    observed, errors = [], []

    def collect_fixture(_directory, *, before_submit, setup, **_options):
        assert setup.task_ids == identifiers["tasks"]
        guard = current_evaluation_budget()
        for turn in identifiers["turns"]:
            ready.put(turn)
            permission.get(timeout=5)
            before_submit(None)
            guard.reserve("llm", provider="openrouter", model=MODEL)
            observed.append(turn)
        return {"registered": False}

    monkeypatch.setattr(
        application_delivery, "run_reflex_task_benchmark", collect_fixture
    )

    class Child:
        pid = 123
        status = None

        def poll(self):
            return self.status

    child = Child()

    def start(command, *, env, start_new_session):
        assert start_new_session and all(KEY not in value for value in command)
        assert command[command.index("-m") + 1] == "scripts.run_wp3d_baseline"
        for field, value in env.items():
            monkeypatch.setenv(field, value)
        for field in (
            "OFFLINE_NETWORK_LOG",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ):
            monkeypatch.delenv(field, raising=False)

        def run():
            try:
                launcher.main(command[command.index("-m") + 2 :])
                child.status = 0
            except BaseException as error:
                errors.append(error)
                child.status = 1
            finally:
                ready.put(None)

        Thread(target=run, daemon=True).start()
        assert ready.get(timeout=5) == identifiers["turns"][0], errors
        return child

    monkeypatch.setattr(metadata.subprocess, "Popen", start)
    next_submit = iter(range(25, 25 + 80 * 20, 80))
    scheduled = next(next_submit)

    def advance(seconds):
        nonlocal scheduled
        target = clock.elapsed + seconds
        while scheduled is not None and scheduled <= target:
            clock.advance(scheduled - clock.elapsed)
            permission.put(True)
            assert (
                ready.get(timeout=5) == (identifiers["turns"] + [None])[len(observed)]
            )
            scheduled = next(next_submit, None)
        clock.advance(target - clock.elapsed)

    runner = metadata.run_schedule

    def schedule(*args, **kwargs):
        return runner(*args, **kwargs, wait=advance, fetch=fetch)

    monkeypatch.setattr(metadata, "run_schedule", schedule)
    assert metadata.run_operator(config, KEY, args) == 0 and not errors
    assert observed == identifiers["turns"] and calls == [0, 480, 1020]
    receipt = json.loads((scratch / "execution-receipt.json").read_bytes())
    assert receipt["accounting_reconciled"] and receipt["ledger_after"] == 20
    assert receipt["quota_source"] == QUOTA_SOURCE and len(receipt["refreshes"]) == 2
