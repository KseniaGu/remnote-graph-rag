import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from synthetic_runtime import make_scenario

from backend.evaluation.request_guard import EvaluationGuard, EvaluationGuardExceeded
from backend.evaluation.runtime_evaluation import RuntimeRecord, load_runtime_records
from backend.utils.chat_limits import (
    EvaluationBudgetUnavailable,
    current_evaluation_budget,
)
from scripts import evaluate_runtime_workflow as cli


def quota(observed_at, remaining=5):
    return {
        "observed_at": observed_at.isoformat(),
        "provider": "openrouter",
        "model": "test/model",
        "remaining_requests": remaining,
        "demo_reserve": 1,
        "daily_batch_limit": 10,
    }


def test_observation_before_reservation_counts_it_once_across_sessions(tmp_path):
    now = datetime.now(UTC)
    ledger = tmp_path / "guard.json"
    observation = quota(now - timedelta(seconds=1), remaining=3)
    with EvaluationGuard(ledger, quota=observation, max_attempts=10) as guard:
        guard.reserve("llm", provider="openrouter", model="test/model")
    with EvaluationGuard(ledger, quota=observation, max_attempts=10) as guard:
        guard.reserve("judge", provider="openrouter", model="test/model")
        with pytest.raises(EvaluationGuardExceeded):
            guard.reserve("llm", provider="openrouter", model="test/model")


def test_new_observation_cannot_increase_same_day_capacity(tmp_path):
    now = datetime.now(UTC)
    ledger = tmp_path / "guard.json"
    with EvaluationGuard(
        ledger, quota=quota(now - timedelta(seconds=2), 3), max_attempts=10
    ) as guard:
        guard.reserve("llm", provider="openrouter", model="test/model")
    with EvaluationGuard(
        ledger, quota=quota(now - timedelta(seconds=1), 100), max_attempts=10
    ) as guard:
        guard.reserve("judge", provider="openrouter", model="test/model")
        with pytest.raises(EvaluationGuardExceeded):
            guard.reserve("judge", provider="openrouter", model="test/model")


def test_new_observation_counts_only_spending_after_its_timestamp(tmp_path):
    ledger = tmp_path / "guard.json"
    first = quota(datetime.now(UTC) - timedelta(seconds=2), 10)
    with EvaluationGuard(ledger, quota=first, max_attempts=10) as guard:
        guard.reserve("llm", provider="openrouter", model="test/model")
        guard.reserve("llm", provider="openrouter", model="test/model")
    second = quota(datetime.now(UTC), 3)
    with EvaluationGuard(ledger, quota=second, max_attempts=10) as guard:
        guard.reserve("judge", provider="openrouter", model="test/model")
        guard.reserve("judge", provider="openrouter", model="test/model")
        with pytest.raises(EvaluationGuardExceeded):
            guard.reserve("judge", provider="openrouter", model="test/model")


def test_guard_blocks_attempts_before_dispatch_and_survives_restart(tmp_path):
    ledger = tmp_path / "guard.json"
    observation = quota(datetime.now(UTC) - timedelta(seconds=1), 10)
    sent = []
    with EvaluationGuard(ledger, quota=observation, max_attempts=1) as guard:
        guard.reserve("llm", provider="openrouter", model="test/model")
        sent.append(1)
        with pytest.raises(EvaluationGuardExceeded):
            guard.reserve("llm", provider="openrouter", model="test/model")
            sent.append(2)
    assert sent == [1]
    with EvaluationGuard(ledger, quota=observation, max_attempts=1) as guard:
        guard.reserve("judge", provider="openrouter", model="test/model")
    assert (
        len(
            __import__("json").loads(ledger.read_text())["days"][
                datetime.now(UTC).date().isoformat()
            ]["reservations"]
        )
        == 2
    )


def test_guard_closes_clients_it_owns_on_exit(tmp_path):
    import asyncio

    class Client:
        closed = False

        def close(self):
            self.closed = True

    class AsyncClient:
        closed = False

        async def aclose(self):
            self.closed = True

    sync, asynchronous = Client(), AsyncClient()

    async def run():
        async with EvaluationGuard(
            tmp_path / "guard.json", quota=quota(datetime.now(UTC)), max_attempts=1
        ) as guard:
            guard.register_clients(sync, asynchronous)
            raise RuntimeError("cancelled work")

    with pytest.raises(RuntimeError):
        asyncio.run(run())
    assert sync.closed
    assert asynchronous.closed


def test_production_quota_works_without_evaluation_context():
    import asyncio

    from backend.configs.chat_limits import ChatLimitsSettings
    from backend.utils.chat_limits import ChatLimitService, ChatTurnContext

    limits = ChatLimitService(settings=ChatLimitsSettings(_env_file=None))
    turn = ChatTurnContext(visitor_id="test", session_id="test")
    asyncio.run(limits.reserve_llm_attempt(turn, "openrouter", "analyst"))
    assert turn.llm_provider_attempts == 1


def test_guarded_turn_counts_retry_and_blocks_missing_context(tmp_path):
    import asyncio

    from backend.configs.chat_limits import ChatLimitsSettings
    from backend.utils.chat_limits import (
        ChatLimitService,
        ChatTurnContext,
        EvaluationBudgetUnavailable,
        bind_evaluation_budget,
    )

    limits = ChatLimitService(settings=ChatLimitsSettings(_env_file=None))
    with (
        EvaluationGuard(
            tmp_path / "guard.json", quota=quota(datetime.now(UTC)), max_attempts=2
        ) as guard,
        bind_evaluation_budget(guard),
    ):
        turn = ChatTurnContext(visitor_id="test", session_id="test")
        asyncio.run(limits.reserve_llm_attempt(turn, "openrouter", "analyst"))
        asyncio.run(limits.reserve_llm_attempt(turn, "openrouter", "analyst"))
        with pytest.raises(EvaluationGuardExceeded):
            asyncio.run(limits.reserve_llm_attempt(turn, "openrouter", "analyst"))
        with pytest.raises(EvaluationBudgetUnavailable):
            asyncio.run(limits.reserve_llm_attempt(None, "openrouter", "analyst"))
        assert guard.attempts == 2


def test_evaluation_web_requires_opt_in_and_respects_attempt_limit(tmp_path):
    import asyncio

    from backend.configs.chat_limits import ChatLimitsSettings
    from backend.utils.chat_limits import (
        ChatLimitService,
        ChatTurnContext,
        bind_evaluation_budget,
    )

    limits = ChatLimitService(settings=ChatLimitsSettings(_env_file=None))
    with (
        EvaluationGuard(
            tmp_path / "guard.json",
            quota=quota(datetime.now(UTC)),
            max_attempts=2,
            max_web_attempts=1,
        ) as guard,
        bind_evaluation_budget(guard),
    ):
        turn = ChatTurnContext(visitor_id="test", session_id="test")
        limits.begin_tavily_search(turn)
        asyncio.run(limits.reserve_tavily_attempt(turn))
        with pytest.raises(EvaluationGuardExceeded):
            asyncio.run(limits.reserve_tavily_attempt(turn))


def test_guarded_openrouter_disables_transport_and_sdk_retries(tmp_path, monkeypatch):
    import httpx
    from openrouter.errors import ServiceUnavailableResponseError

    from backend.configs.enums import ModelRoleType
    from backend.configs.models import OpenRouterSettings
    from backend.utils.chat_limits import bind_evaluation_budget
    from backend.workflows.agents.factory import AgentsFactory

    requests = []

    def fail(request):
        requests.append(request)
        return httpx.Response(
            503, json={"error": {"message": "temporary", "code": 503}}
        )

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **_: httpx.MockTransport(fail))
    monkeypatch.setattr(
        httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(fail)
    )
    settings = OpenRouterSettings(
        _env_file=None,
        role=ModelRoleType.analyst,
        model_name="test/model",
        api_key="fake-offline-key",
    )
    with (
        EvaluationGuard(
            tmp_path / "guard.json", quota=quota(datetime.now(UTC)), max_attempts=2
        ) as guard,
        bind_evaluation_budget(guard),
    ):
        model = AgentsFactory.get_llm_by_role(settings)
        assert model.client.sdk_configuration.retry_config is None
        with pytest.raises(ServiceUnavailableResponseError):
            model.invoke("offline fixture")
    assert len(requests) == 1


def test_stale_quota_and_unsupported_model_fail_before_reservation(tmp_path):
    from backend.utils.chat_limits import EvaluationBudgetUnavailable

    with pytest.raises(EvaluationBudgetUnavailable):
        with EvaluationGuard(
            tmp_path / "guard.json",
            quota=quota(datetime.now(UTC) - timedelta(minutes=16)),
            max_attempts=1,
        ):
            pass
    with EvaluationGuard(
        tmp_path / "guard.json", quota=quota(datetime.now(UTC)), max_attempts=1
    ) as guard:
        with pytest.raises(EvaluationBudgetUnavailable):
            guard.reserve("llm", provider="openrouter", model="different/model")
        assert guard.attempts == 0


def test_web_search_is_blocked_when_not_enabled(tmp_path):
    from backend.utils.chat_limits import EvaluationBudgetUnavailable

    with EvaluationGuard(
        tmp_path / "guard.json", quota=quota(datetime.now(UTC)), max_attempts=1
    ) as guard:
        with pytest.raises(EvaluationBudgetUnavailable):
            guard.reserve("web_search")


def test_provider_429_stops_the_live_batch():
    from backend.evaluation.runtime_live import _raise_capacity_stop
    from backend.utils.chat_limits import EvaluationBudgetUnavailable

    class ResponseError(Exception):
        status_code = 429

    with pytest.raises(EvaluationBudgetUnavailable):
        _raise_capacity_stop(ResponseError())


def test_live_cli_uses_guard_at_workflow_boundary(tmp_path, monkeypatch):
    from backend.configs.chat_limits import ChatLimitsSettings
    from backend.evaluation.runtime_evaluation import RuntimeRecord
    from backend.utils.chat_limits import ChatLimitService, ChatTurnContext
    from scripts import evaluate_runtime_workflow as cli

    ledger = tmp_path / "guard.json"
    observation = quota(datetime.now(UTC), 5)
    monkeypatch.setattr(
        cli,
        "_evaluation_session",
        lambda args: EvaluationGuard(ledger, quota=observation, max_attempts=1),
    )
    limits = ChatLimitService(settings=ChatLimitsSettings(_env_file=None))

    async def fake_run(scenario, *, repetition, **kwargs):
        turn = ChatTurnContext(visitor_id="test", session_id="test")
        await limits.reserve_llm_attempt(turn, "openrouter", "analyst")
        with pytest.raises(EvaluationGuardExceeded):
            await limits.reserve_llm_attempt(turn, "openrouter", "analyst")
        return RuntimeRecord(
            scenario_id=scenario.id,
            scenario_version=scenario.version,
            run_id="synthetic-run",
            repetition=repetition,
            source_mode="controlled_live",
            input=scenario.input,
        )

    monkeypatch.setattr(cli, "run_controlled_live_scenario", fake_run)
    assert (
        cli.main(
            [
                "live",
                "--case-id",
                "out_of_scope_biological_cats",
                "--confirm-provider-calls",
                "--output-dir",
                str(tmp_path / "run"),
                "--evaluation-root",
                str(tmp_path / "eval"),
            ]
        )
        == 0
    )
    assert ledger.exists()


@pytest.mark.parametrize(
    ("rate_limited", "dimension"),
    [
        (False, "analyst_usefulness"),
        (False, "conversational_continuity"),
        (True, "analyst_usefulness"),
    ],
)
def test_saved_input_judge_finalizes_or_checkpoints(
    tmp_path, monkeypatch, rate_limited, dimension
):
    import hashlib

    from synthetic_runtime import make_scenario, root_run

    from backend.evaluation.runtime_evaluation import (
        SemanticJudgeResult,
        normalize_trace_runs,
    )
    from backend.workflows.agents.factory import AgentsFactory
    from scripts import evaluate_runtime_workflow as cli

    scenario = make_scenario()
    scenario.expectations.judge_dimensions = [dimension]
    record = normalize_trace_runs(root_run(), scenario)
    records = tmp_path / "records.jsonl"
    records.write_text(record.model_dump_json() + "\n")
    monkeypatch.setattr(cli, "load_runtime_scenarios", lambda path: [scenario])
    monkeypatch.setattr(
        cli,
        "_evaluation_session",
        lambda args: EvaluationGuard(
            tmp_path / "guard.json", quota=quota(datetime.now(UTC)), max_attempts=1
        ),
    )
    monkeypatch.setattr(AgentsFactory, "get_llm_by_role", lambda settings: object())
    result = SemanticJudgeResult(
        scenario_id=scenario.id,
        scenario_version=scenario.version,
        run_id=record.run_id,
        repetition=1,
        dimension=dimension,
        judge_provider="openrouter",
        judge_model="test/model",
        status="error" if rate_limited else "success",
        score=None if rate_limited else True,
        http_status_code=429 if rate_limited else 200,
    )
    monkeypatch.setattr(
        cli, "evaluate_with_openevals_judge", lambda *args, **kwargs: result
    )
    output = tmp_path / "run"
    assert cli.main(
        [
            "judge",
            "--records",
            str(records),
            "--case-id",
            scenario.id,
            "--dimension",
            dimension,
            "--judge-provider",
            "openrouter",
            "--judge-model",
            "test/model",
            "--confirm-provider-calls",
            "--output-dir",
            str(output),
            "--evaluation-root",
            str(tmp_path / "eval"),
        ]
    ) == (2 if rate_limited else 0)
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["status"] == ("failed" if rate_limited else "completed")
    if rate_limited:
        assert (
            '"http_status_code":429'
            in (output / "partial_judge_results.jsonl").read_text()
        )
        assert not (output / "judge_results.jsonl").exists()
    else:
        for name in ("runtime_records", "judge_results"):
            assert (
                manifest[f"{name}_sha256"]
                == hashlib.sha256((output / f"{name}.jsonl").read_bytes()).hexdigest()
            )
        from scripts.build_evaluation_report import main as report

        view = tmp_path / "view"
        assert report([str(output), "--output-dir", str(view)]) == 0
        (run,) = json.loads((view / "comparison.json").read_bytes())["runs"]
        (row,) = run["rows"]
        assert row["metrics"][dimension]["value"] is True
        assert "conversation_relevance" not in row["metrics"]
        assert run["diagnostics"] == []


@pytest.fixture
def live_batch(tmp_path, monkeypatch):
    cases = [make_scenario(id="synthetic_first"), make_scenario(id="synthetic_second")]
    evaluation_root = tmp_path / "evaluation"
    output = evaluation_root / "runs" / "synthetic-live"
    guard = EvaluationGuard(
        tmp_path / "guard.json", quota=quota(datetime.now(UTC)), max_attempts=4
    )

    def session(args):
        guard.max_web_attempts = args.max_web_attempts
        guard.allow_tavily = args.allow_tavily and args.max_web_attempts > 0
        return guard

    monkeypatch.setattr(cli, "load_runtime_scenarios", lambda path: cases)
    monkeypatch.setattr(cli, "_evaluation_session", Mock(side_effect=session))
    argv = [
        "live",
        "--confirm-provider-calls",
        "--output-dir",
        str(output),
        "--evaluation-root",
        str(evaluation_root),
        "--repetition",
        "2",
    ]
    return cases, output, evaluation_root, guard, argv


async def _synthetic_observation(scenario, *, repetition, **kwargs):
    guard = current_evaluation_budget()
    guard.reserve("llm", provider="openrouter", model="test/model")
    return RuntimeRecord(
        scenario_id=scenario.id,
        scenario_version=scenario.version,
        run_id=f"observation-{scenario.id}",
        repetition=repetition,
        source_mode="controlled_live",
        input=scenario.input,
        usage={"provider_attempts": 1},
    )


def test_live_checkpoints_observation_before_later_budget_stop(
    live_batch, monkeypatch, capsys
):
    cases, output, evaluation_root, guard, argv = live_batch
    checkpoint = output / "partial_runtime_records.jsonl"

    async def stop_second(scenario, **kwargs):
        if scenario == cases[1]:
            assert len(load_runtime_records(checkpoint)) == 1
            current_evaluation_budget().reserve(
                "llm", provider="openrouter", model="test/model"
            )
            raise EvaluationBudgetUnavailable("synthetic provider stop")
        return await _synthetic_observation(scenario, **kwargs)

    workflow = AsyncMock(side_effect=stop_second)
    monkeypatch.setattr(cli, "run_controlled_live_scenario", workflow)
    argv += ["--case-id", cases[0].id, "--case-id", cases[1].id]
    assert cli.main(argv) == 2
    assert "synthetic provider stop" in capsys.readouterr().err
    (saved,) = load_runtime_records(checkpoint)
    assert (saved.scenario_id, saved.repetition, saved.run_id) == (
        cases[0].id,
        2,
        "observation-synthetic_first",
    )
    assert saved.usage.provider_attempts == 1
    assert saved.provenance["evaluation_guard"] == {
        "provider_attempts": 1,
        "web_attempts": 0,
    }
    assert checkpoint.stat().st_mode & 0o777 == 0o600
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["configuration_snapshot"]["executor_configuration"][
        "evaluation_budget"
    ] == {"provider_attempts": 2, "web_attempts": 0}
    day = json.loads(guard.path.read_text())["days"][guard.day]
    assert len(day["reservations"]) == 2
    assert not (output / "runtime_records.jsonl").exists()
    assert not (evaluation_root / "latest.json").exists()
    assert cli.main(argv) == 2
    assert workflow.await_count == 2
    assert json.loads((output / "manifest.json").read_text()) == manifest


@pytest.mark.parametrize(
    ("artifact", "payload"),
    [
        ("partial_runtime_records.jsonl", b""),
        ("partial_runtime_records.jsonl", b'{"fixture":"prior snapshot"}\n'),
        ("manifest.json", b'{"status":"failed"}\n'),
        ("partial_judge_results.jsonl", b"judge fixture\n"),
    ],
)
def test_live_refuses_existing_run_artifacts(
    live_batch, monkeypatch, artifact, payload
):
    cases, _, _, guard, argv = live_batch
    custom = guard.path.parent / "custom"
    custom.mkdir()
    (custom / artifact).write_bytes(payload)
    workflow = AsyncMock(side_effect=AssertionError("unexpected workflow dispatch"))
    monkeypatch.setattr(cli, "run_controlled_live_scenario", workflow)
    assert cli.main([*argv, "--output-dir", str(custom), "--case-id", cases[0].id]) == 2
    workflow.assert_not_awaited()
    assert {path.name: path.read_bytes() for path in custom.iterdir()} == {
        artifact: payload
    }
    assert not guard.path.exists()


def test_live_lock_rejection_leaves_owner_artifacts_alone(live_batch, monkeypatch):
    cases, output, _, guard, argv = live_batch
    workflow = AsyncMock(side_effect=AssertionError("unexpected workflow dispatch"))
    monkeypatch.setattr(cli, "run_controlled_live_scenario", workflow)
    with EvaluationGuard(guard.path, quota=guard.quota, max_attempts=1) as owner:
        assert cli.main([*argv, "--case-id", cases[0].id]) == 2
        assert owner.attempts == guard.attempts == 0
        assert not output.exists()
    workflow.assert_not_awaited()


def test_live_failed_checkpoint_commit_keeps_last_snapshot(live_batch, monkeypatch):
    cases, output, _, guard, argv = live_batch
    cases.append(make_scenario(id="synthetic_third"))
    workflow = AsyncMock(side_effect=_synthetic_observation)
    monkeypatch.setattr(cli, "run_controlled_live_scenario", workflow)
    checkpoint = output / "partial_runtime_records.jsonl"
    replace = cli.os.replace

    def fail_second_commit(source, destination):
        if destination == checkpoint and workflow.await_count == 2:
            raise OSError("synthetic checkpoint commit failure")
        return replace(source, destination)

    monkeypatch.setattr(cli.os, "replace", fail_second_commit)
    assert (
        cli.main(argv + [flag for case in cases for flag in ("--case-id", case.id)])
        == 2
    )
    assert workflow.await_count == guard.attempts == 2
    (saved,) = load_runtime_records(checkpoint)
    assert saved.scenario_id == cases[0].id
    assert {path.name for path in output.iterdir()} == {
        "manifest.json",
        "partial_runtime_records.jsonl",
    }


def test_live_interrupted_before_registration_is_not_selectable(
    live_batch, monkeypatch
):
    cases, output, evaluation_root, _, argv = live_batch
    workflow = AsyncMock(side_effect=_synthetic_observation)
    monkeypatch.setattr(cli, "run_controlled_live_scenario", workflow)
    monkeypatch.setattr(
        cli, "register_completed_run", Mock(side_effect=KeyboardInterrupt)
    )
    argv += ["--case-id", cases[0].id]
    with pytest.raises(KeyboardInterrupt):
        cli.main(argv)

    canonical = output / "runtime_records.jsonl"
    for source in (output.name, "latest"):
        with pytest.raises(ValueError):
            cli._resolve_source_records(source, None, evaluation_root, [cases[0].id])
    assert not (output / "manifest.json").exists()
    assert not (evaluation_root / "latest.json").exists()
    checkpoint = output / "partial_runtime_records.jsonl"
    assert load_runtime_records(checkpoint) == load_runtime_records(canonical)
    assert (
        cli._resolve_source_records(None, checkpoint, evaluation_root, []) == checkpoint
    )
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    assert cli.main(argv) == 2
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
    workflow.assert_awaited_once()


def test_live_success_registers_canonical_artifacts_once(live_batch, monkeypatch):
    cases, output, evaluation_root, guard, argv = live_batch
    monkeypatch.setattr(cli, "run_controlled_live_scenario", _synthetic_observation)
    argv += [flag for case in cases for flag in ("--case-id", case.id)]
    assert cli.main(argv) == 0

    canonical = output / "runtime_records.jsonl"
    records = load_runtime_records(canonical)
    results = [
        json.loads(line)
        for line in (output / "case_results.jsonl").read_text().splitlines()
    ]
    expected = [(case.id, 2, f"observation-{case.id}") for case in cases]
    assert [(r.scenario_id, r.repetition, r.run_id) for r in records] == expected
    assert [
        (r["scenario_id"], r["repetition"], r["run_id"]) for r in results
    ] == expected
    assert [r.provenance["evaluation_guard"]["provider_attempts"] for r in records] == [
        1,
        2,
    ]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert (
        manifest["record_count"]
        == manifest["runtime_provider_attempts"]
        == guard.attempts
        == 2
    )
    assert "partial_runtime_records.jsonl" not in manifest["artifacts"]
    assert not (output / "partial_runtime_records.jsonl").exists()
    assert not (evaluation_root / "latest.json").exists()
    assert not (output / "framework_results.json").exists()
    for source in (output.name, "latest"):
        assert (
            cli._resolve_source_records(
                source, None, evaluation_root, [case.id for case in cases]
            )
            == canonical
        )
    legacy = output.with_name("legacy") / canonical.name
    legacy.parent.mkdir()
    legacy.write_bytes(canonical.read_bytes())
    assert cli._resolve_source_records("legacy", None, evaluation_root, []) == legacy
    assert cli.main(argv) == 2
    assert guard.attempts == 2


@pytest.mark.parametrize(
    ("selected", "flags", "messages"),
    [
        ((1,), [], ["synthetic_second", "--allow-tavily", "--max-web-attempts"]),
        ((1,), ["--allow-tavily"], ["synthetic_second", "--max-web-attempts"]),
        (
            (0, 1),
            ["--allow-tavily", "--max-web-attempts", "0"],
            ["synthetic_second", "--max-web-attempts"],
        ),
        ((0,), ["--max-web-attempts", "1"], ["--allow-tavily"]),
        ((0,), ["--allow-tavily", "--max-web-attempts", "-1"], ["--max-web-attempts"]),
        ((1,), ["--allow-tavily", "--max-web-attempts", "1"], []),
        ((0,), [], []),
        ((0,), ["--allow-tavily"], []),
    ],
)
def test_live_tavily_preflight(
    live_batch, monkeypatch, capsys, selected, flags, messages
):
    cases, output, _, guard, argv = live_batch
    cases[1].expectations.required_tools = ["deep_web_research"]
    workflow = AsyncMock(side_effect=_synthetic_observation)
    monkeypatch.setattr(cli, "run_controlled_live_scenario", workflow)
    if messages:
        cli._evaluation_session.side_effect = AssertionError("unexpected guard entry")
        workflow.side_effect = AssertionError("unexpected workflow initialization")
    args = argv + [
        flag for index in selected for flag in ("--case-id", cases[index].id)
    ]
    assert cli.main(args + flags) == (2 if messages else 0)
    if messages:
        error = capsys.readouterr().err
        assert all(message in error for message in messages)
        cli._evaluation_session.assert_not_called()
        workflow.assert_not_awaited()
        assert not output.exists()
        assert not guard.path.exists()
        assert guard.attempts == guard.web_attempts == 0
    else:
        workflow.assert_awaited_once()
        assert guard.attempts == 1
        assert guard.allow_tavily is (selected == (1,))


def test_live_interruption_after_manifest_commit_is_selectable(live_batch, monkeypatch):
    from scripts.build_evaluation_report import main as report

    cases, output, root, guard, argv = live_batch
    workflow = AsyncMock(side_effect=_synthetic_observation)
    monkeypatch.setattr(cli, "run_controlled_live_scenario", workflow)
    register = cli.register_completed_run

    def interrupt_after_commit(*args, **kwargs):
        register(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "register_completed_run", interrupt_after_commit)
    with pytest.raises(KeyboardInterrupt):
        cli.main([*argv, "--case-id", cases[0].id])

    canonical = output / "runtime_records.jsonl"
    checkpoint = output / "partial_runtime_records.jsonl"
    manifest_path = output / "manifest.json"
    original = manifest_path.read_bytes()
    assert checkpoint.exists()
    assert "partial_runtime_records.jsonl" not in json.loads(original)["artifacts"]
    for source in (output.name, "latest"):
        assert (
            cli._resolve_source_records(source, None, root, [cases[0].id]) == canonical
        )
    assert report([str(output), "--output-dir", str(output)]) == 2
    assert manifest_path.read_bytes() == original
    destination = output.parent.parent / "view"
    assert report([str(output), "--output-dir", str(destination)]) == 0
    view = json.loads((destination / "comparison.json").read_text())
    (arm,) = view["runs"]
    assert arm["counts"]["rows"] == 1
    assert arm["checkpoints"] == {}
    assert arm["spending"]["provider_attempts"]["value"] == 1
    assert guard.attempts == 1
    workflow.assert_awaited_once()
