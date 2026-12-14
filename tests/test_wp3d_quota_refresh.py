import json
from datetime import UTC, datetime, timedelta

import pytest

from backend.evaluation import request_guard
from backend.evaluation.request_guard import (
    EvaluationGuard,
    EvaluationGuardUnavailable,
)


def fake_clock(monkeypatch):
    class Clock(datetime):
        current = datetime(2026, 12, 8, 10, tzinfo=UTC)
        elapsed = 0

        @classmethod
        def now(cls, _zone=None):
            return cls.current

        @classmethod
        def advance(cls, seconds):
            cls.current += timedelta(seconds=seconds)
            cls.elapsed += seconds

    monkeypatch.setattr(request_guard, "datetime", Clock)
    monkeypatch.setattr(
        request_guard, "monotonic", lambda: Clock.elapsed, raising=False
    )
    return Clock


@pytest.fixture
def clock(monkeypatch):
    return fake_clock(monkeypatch)


def quota(clock, remaining=140):
    return {
        "observed_at": clock.now(UTC).isoformat(),
        "provider": "openrouter",
        "model": "test/model",
        "remaining_requests": remaining,
        "demo_reserve": 20,
        "daily_batch_limit": 120,
    }


def test_refresh_keeps_the_lock_counters_and_tightens_capacity(tmp_path, clock):
    path = tmp_path / "ledger.json"
    scope = "a" * 64
    with EvaluationGuard(
        path,
        quota=quota(clock),
        max_attempts=120,
        fixed_provider="fixed",
        quota_scope=scope,
        max_refreshes=2,
    ) as guard:
        guard.reserve("llm", provider="openrouter", model="test/model")
        clock.advance(780)
        assert guard.fresh_seconds() == 120
        first = guard.refresh(quota(clock, 60), scope=scope, source_sha256="1" * 64)
        assert first["ceiling"] == 40
        assert first["uncertain_reservations_debited"] == 1
        clock.advance(181)
        assert guard.fresh_seconds() == 719
        guard.reserve("llm", provider="openrouter", model="test/model")
        clock.advance(1)
        assert (
            guard.refresh(quota(clock, 1000), scope=scope, source_sha256="2" * 64)[
                "ceiling"
            ]
            == 40
        )
        assert guard.attempts == 2
        with pytest.raises(BlockingIOError):
            with EvaluationGuard(path, quota=quota(clock), max_attempts=120):
                pytest.fail("refresh released the original lock")
        clock.advance(1)
        with pytest.raises(EvaluationGuardUnavailable):
            guard.refresh(quota(clock), scope=scope, source_sha256="3" * 64)
        day = json.loads(path.read_bytes())["days"][guard.day]
        assert len(day["reservations"]) == 2
        assert len(day["refreshes"]) == 2


@pytest.mark.parametrize(
    "change",
    [
        "stale",
        "replayed",
        "future",
        "scope",
        "model",
        "reserve",
        "cap",
        "bad_clock",
        "midnight",
    ],
)
def test_invalid_refresh_keeps_durable_state(tmp_path, clock, change):
    if change == "midnight":
        clock.current = clock.current.replace(hour=23, minute=59)
    path = tmp_path / "ledger.json"
    scope = "a" * 64
    with EvaluationGuard(
        path,
        quota=quota(clock),
        max_attempts=120,
        fixed_provider="fixed",
        quota_scope=scope,
        max_refreshes=2,
    ) as guard:
        original = path.read_bytes()
        clock.advance(61 if change == "midnight" else 10)
        candidate = quota(clock)
        if change == "replayed":
            candidate["observed_at"] = guard.quota["observed_at"]
        if change in {"stale", "future"}:
            offset = -901 if change == "stale" else 1
            candidate["observed_at"] = (
                clock.now(UTC) + timedelta(seconds=offset)
            ).isoformat()
        if change == "bad_clock":
            clock.elapsed += 40
        if change == "scope":
            scope = "b" * 64
        field = {
            "model": "model",
            "reserve": "demo_reserve",
            "cap": "daily_batch_limit",
        }.get(change)
        if field:
            candidate[field] = "changed" if change == "model" else 1
        with pytest.raises(EvaluationGuardUnavailable):
            guard.refresh(candidate, scope=scope, source_sha256="1" * 64)
        assert path.read_bytes() == original


def test_baseline_capture_separates_exact_delivery_from_callback_budget():
    from backend.evaluation.private_review import ApplicationReview

    review = ApplicationReview()
    review.bytes_left = 0
    assert review.field({"callback": "omitted"})["availability"] == "omitted_size_limit"
    assert review.field({"delivered": "complete"}, finalized=True) == {
        "availability": "captured",
        "value": {"delivered": "complete"},
    }
    review.observe_retrieval({"invocation_id": "fixture"}, {"ranked_candidates": 3})
    review.finish_retrieval(enabled=True, snapshot="fixture", separate_budget=True)
    diagnostic = review.data["retrieval_diagnostics"]
    assert diagnostic["availability"] == "captured"
    assert diagnostic["value"]["events"][0]["result"]["value"] == {
        "ranked_candidates": 3
    }


def test_launcher_uses_free_request_counts_and_checks_window(clock, tmp_path):
    from scripts.run_wp3d_baseline import SubmitWindow, read_quota

    identity = {
        "grant_id": "example",
        "key_sha256": "a" * 64,
        "pool_id": "reviewed-free-shared-pool",
        "model": "nvidia/nemotron-3.5-super-vl:free",
        "upstream": "nvidia",
    }
    observation = tmp_path / "observation.json"

    def write_observation(file, remaining):
        file.write_text(
            json.dumps(
                {
                    **identity,
                    "source": "https://openrouter.ai/api/v1/key#.data.free_model_daily_requests",
                    "observed_at": clock.now(UTC).isoformat(),
                    "reset_at": "2026-12-09T00:00:00+00:00",
                    "used": 1000 - remaining,
                    "limit": 1000,
                    "remaining": remaining,
                }
            )
        )
        file.chmod(0o600)

    write_observation(observation, 1000)
    initial, _ = read_quota(observation, identity, 20)
    ledger = tmp_path / "ledger.json"
    scope = "a" * 64
    end = clock.now(UTC) + timedelta(minutes=30)
    pending = tmp_path / "refresh.json"
    with EvaluationGuard(
        ledger,
        quota=initial,
        max_attempts=120,
        fixed_provider="nvidia",
        quota_scope=scope,
        max_refreshes=1,
    ) as guard:
        window = SubmitWindow(guard, scope, identity, 20, (pending,), end)
        for index in range(20):
            if index == 11:
                write_observation(pending, 990)
            window.check()
            guard.reserve("llm", provider="openrouter", model=identity["model"])
            clock.advance(65)
        assert guard.attempts == 20
        assert len(guard.state["days"][guard.day]["refreshes"]) == 1
    invalid = json.loads(observation.read_bytes())
    invalid.pop("remaining")
    invalid["limit_remaining"] = 1000
    observation.write_text(json.dumps(invalid))
    with pytest.raises(EvaluationGuardUnavailable):
        read_quota(observation, identity, 20)


def test_grant_requires_current_route_and_exact_key_and_is_consumed_once(
    tmp_path, clock, monkeypatch
):
    from hashlib import sha256
    from pathlib import Path
    from types import SimpleNamespace

    from scripts import run_wp3d_baseline as launcher

    monkeypatch.setattr(launcher, "datetime", clock)

    def write(name, payload):
        path = tmp_path / name
        path.write_text(json.dumps(payload))
        path.chmod(0o600)
        return path, launcher.digest(path)

    key = "fixture-key"
    identity = {
        "model": launcher.MODEL,
        "upstream": launcher.UPSTREAM,
        "grant_id": "fixture-grant-a",
        "pool_id": "verified-test-pool",
        "key_sha256": sha256(key.encode()).hexdigest(),
    }
    evidence = {
        "transfer_policy_sha256": "a" * 64,
        **dict.fromkeys(
            (
                "fixed_free_route_verified",
                "all_charges_zero",
                "data_transfer_approved",
                "retention_and_training_verified",
                "documented_limits_reviewed",
                "advertised_capabilities_reviewed",
                "evaluation_egress_controls_verified",
            ),
            True,
        ),
        "identity": identity,
        "endpoint": launcher.ENDPOINT,
        "transfer_scope": "synthetic only",
        "verified_at": clock.now().isoformat(),
        "valid_until": (clock.now() + timedelta(minutes=32)).isoformat(),
    }
    evidence_path, evidence_sha = write("proof.json", evidence)
    plan = {
        "workflow_code": {"source_archive_sha256": "1" * 64},
        "authorization_evidence": evidence_sha,
        "transfer_policy_sha256": "a" * 64,
    }
    proposal = {
        "authorization": "one-wp3d-v5-full-application-run",
        "plan_sha256": "2" * 64,
        "transfer_policy_sha256": "a" * 64,
        "source_archive_sha256": "1" * 64,
        "launcher_sha256": launcher.digest(Path(launcher.__file__)),
        "benchmark_freeze_sha256": "3" * 64,
        "scratch": str(tmp_path),
        "starts_at": clock.now().isoformat(),
        "ends_at": (clock.now() + timedelta(minutes=31)).isoformat(),
        "collection_seconds": 1800,
        "grace_seconds": 15,
        "allowed_attempts": 120,
        "spend_usd": "0.00",
        "identity": identity,
        "demo_reserve": 20,
        "refresh_files": [],
        "evidence_path": str(evidence_path),
        "evidence_sha256": evidence_sha,
    }
    grant_path, grant_sha = write("grant.json", proposal)
    args = SimpleNamespace(grant=grant_path, grant_sha256=grant_sha, scratch=tmp_path)
    selected = {"contract_sha256": "3" * 64}
    approved, actual_sha, _ = launcher.verified_grant(
        args, plan, "2" * 64, selected, key
    )
    assert actual_sha == grant_sha and approved == proposal
    write("grant.json", proposal | {"demo_reserve": 21})
    with pytest.raises(EvaluationGuardUnavailable, match="approved SHA-256"):
        launcher.verified_grant(args, plan, "2" * 64, selected, key)
    write("grant.json", proposal)
    with pytest.raises(EvaluationGuardUnavailable, match="unapproved key"):
        launcher.verified_grant(args, plan, "2" * 64, selected, "different-key")
    launcher.claim_grant(tmp_path / "ledger.json", identity["grant_id"], grant_sha)
    with pytest.raises(FileExistsError):
        launcher.claim_grant(tmp_path / "ledger.json", identity["grant_id"], grant_sha)
    write("proof.json", evidence | {"all_charges_zero": False})
    with pytest.raises(EvaluationGuardUnavailable, match="spend proof"):
        launcher.verified_grant(args, plan, "2" * 64, selected, key)


@pytest.mark.parametrize("interrupted_after_reservation", [False, True])
def test_collect_entrypoint_saves_prefix_with_durable_accounting(
    tmp_path, clock, monkeypatch, interrupted_after_reservation
):
    from types import SimpleNamespace

    from backend.evaluation import application_delivery
    from backend.utils.chat_limits import current_evaluation_budget
    from scripts import run_wp3d_baseline as launcher

    scratch, ledger_dir, inputs = (
        tmp_path / name for name in ("scratch", "ledger", "approved")
    )
    for path in (scratch, ledger_dir, inputs):
        path.mkdir(mode=0o700)
    quota_file = inputs / "quota.json"
    quota_file.write_text("{}")
    quota_file.chmod(0o600)
    ledger, output = ledger_dir / "ledger.json", scratch / "app"
    ids = launcher.suite_selection()[1]

    policy_path = inputs / "policy.json"
    policy_path.write_text(
        json.dumps(
            {"version": "wp3d-transfer-redaction-v1", "values": ["fixture-only"]}
        )
    )
    policy_path.chmod(0o600)
    wire = {
        "analyst": {
            "endpoint": launcher.ENDPOINT,
            "model": launcher.MODEL,
            "provider": {"only": [launcher.UPSTREAM], "allow_fallbacks": False},
            "bindings": [],
        }
    }
    model = launcher.MODEL
    controls = {
        "storage_snapshot": "manifest@sha256:" + "2" * 64,
        "verified_storage_manifest_sha256": ["2" * 64],
        "prompts": "3" * 64,
        "settings": "4" * 64,
        "tools": "5" * 64,
        "model_admission": "6" * 64,
        "retrieval_configuration": {"sha256": "7" * 64},
    }
    prepared = {"effective_controls": controls, "roles": {}, "wire": wire}
    plan = {
        **prepared,
        "schema_version": "wp3d-full-baseline-plan-v1",
        "status": "reviewed",
        "caps": launcher.CAPS,
        "ledger_path": str(ledger),
        "selection": ids,
        "workflow_code": {},
        "environment": {},
        "pilot_support_sha256": launcher.digest(quota_file),
        "asset_controls": {},
        "assets": dict.fromkeys(
            ("storage_dir", "postprocess_path", "embedder_model_path"), str(inputs)
        ),
        "capture_turn_ids": ids["turns"],
        "diagnostic_turn_ids": list(launcher.DIAGNOSTIC_TURNS),
        "serving_evidence_policy": launcher.FIXED_ROUTE_EVIDENCE_POLICY,
        "role_serving": launcher.fixed_role_serving(wire),
        "transfer_policy_path": str(policy_path),
        "transfer_policy_sha256": launcher.digest(policy_path),
    }
    grant_id = "synthetic-entrypoint"
    grant = {
        "authorization": "one-wp3d-v5-full-application-run",
        "identity": {"grant_id": grant_id},
        "collection_seconds": 1800,
        "ledger": str(ledger),
        "output": str(output),
        "initial_quota": str(quota_file),
        "initial_quota_sha256": "b" * 64,
        "demo_reserve": 20,
        "refresh_files": [],
    }
    marks = []
    support = SimpleNamespace(
        restrict_live_writes=lambda *paths: marks.append(paths),
        start_scratch_watch=lambda *_: SimpleNamespace(
            set=lambda: marks.append("watch_stopped")
        ),
        enforce_transport=lambda *_: marks.append("transport"),
    )
    indexer = SimpleNamespace(kg_search_settings={})
    monkeypatch.setattr(launcher, "read_private", lambda _: (plan, "1" * 64))
    monkeypatch.setattr(launcher, "source_controls", lambda _: {})
    monkeypatch.setattr(launcher, "environment", lambda _: {})
    monkeypatch.setattr(launcher, "verify_assets", lambda _: {})
    monkeypatch.setattr(
        launcher,
        "verified_grant",
        lambda *_: (grant, "a" * 64, clock.now() + timedelta(minutes=30)),
    )
    monkeypatch.setattr(
        launcher,
        "read_quota",
        lambda *_: (quota(clock, 1000) | {"model": model}, "b" * 64),
    )
    monkeypatch.setattr(launcher, "load_pilot_support", lambda _: support)
    monkeypatch.setattr(
        launcher, "preparation", lambda *_: (indexer, object(), object(), prepared)
    )
    monkeypatch.setattr(launcher.os, "sched_getaffinity", lambda _: {0, 1})
    monkeypatch.setattr(
        launcher.resource, "getrlimit", lambda _: (launcher.AS_BYTES, launcher.AS_BYTES)
    )
    monkeypatch.setattr(launcher.signal, "signal", lambda *_: None)
    monkeypatch.setattr(launcher.signal, "setitimer", lambda *_: None)
    for name in ("TMPDIR", "HOME", "XDG_CACHE_HOME", "HF_HOME", "NLTK_DATA"):
        monkeypatch.setenv(name, str(scratch))
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-only")
    monkeypatch.delenv("OFFLINE_NETWORK_LOG", raising=False)

    def collect_mock(directory, *, setup, before_submit, **options):
        assert options["authorized"] and setup.task_ids == ids["tasks"]
        assert setup.approved_review_turn_ids == ids["turns"]
        assert marks[-1] == "transport"
        before_submit(None)
        guard = current_evaluation_budget()
        guard.reserve("llm", provider="openrouter", model=model)
        if interrupted_after_reservation:
            guard.attempts -= 1
        directory.mkdir(mode=0o700)
        (directory / "partial_task_run.json").write_text("{}")
        raise EvaluationGuardUnavailable("mock terminal stop")

    monkeypatch.setattr(application_delivery, "run_reflex_task_benchmark", collect_mock)
    expected_error = (
        "durable reservations differ"
        if interrupted_after_reservation
        else "mock terminal stop"
    )
    with pytest.raises(EvaluationGuardUnavailable, match=expected_error):
        launcher.collect(
            SimpleNamespace(
                scratch=scratch,
                plan=quota_file,
                grant=quota_file,
                archive=quota_file,
                pilot_support=quota_file,
            )
        )
    receipt = json.loads((scratch / "execution-receipt.json").read_bytes())
    assert receipt["accounting_reconciled"] is not interrupted_after_reservation
    assert receipt["ledger_after"] == 1 and receipt["web_attempts"] == 0
    assert receipt["verified_prefix_artifacts"][
        "partial_task_run.json"
    ] == launcher.digest(output / "partial_task_run.json")
    assert (ledger_dir / f"wp3d-{grant_id}.claim").read_text().strip() == "a" * 64
    assert marks == [(scratch, ledger_dir), "transport", "watch_stopped"]


@pytest.mark.parametrize(
    "plan,grant,expected",
    [
        ({}, {}, 120),
        ({"daily_batch_limit": 120}, {"daily_batch_limit": 120}, 120),
        ({"daily_batch_limit": 360}, {"daily_batch_limit": 360}, 360),
        ({}, {"daily_batch_limit": 120}, None),
        ({"daily_batch_limit": 120}, {}, None),
        ({"daily_batch_limit": 120}, {"daily_batch_limit": 360}, None),
        ({"daily_batch_limit": 360}, {"daily_batch_limit": 360.0}, None),
        ({"daily_batch_limit": 360.0}, {"daily_batch_limit": 360}, None),
        ({"daily_batch_limit": "360"}, {"daily_batch_limit": "360"}, None),
        ({"daily_batch_limit": 240}, {"daily_batch_limit": 240}, None),
        ({"daily_batch_limit": True}, {"daily_batch_limit": True}, None),
        ({"daily_batch_limit": None}, {"daily_batch_limit": None}, None),
    ],
)
def test_daily_ceiling_requires_matching_approved_integers(plan, grant, expected):
    from scripts.run_wp3d_baseline import approved_daily_batch_limit

    if expected is None:
        with pytest.raises(EvaluationGuardUnavailable, match="daily reservation limit"):
            approved_daily_batch_limit(plan, grant)
    else:
        assert approved_daily_batch_limit(plan, grant) == expected
