"""Rehearse all 20 submits through one guarded adapter, with no live transport."""

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START

from backend.configs.chat_limits import ChatLimitsSettings
from backend.configs.enums import ModelRoleType
from backend.configs.models import OpenRouterSettings
from backend.configs.search import KnowledgeGraphSearchSettings
from backend.evaluation.application_delivery import (
    prepare_guarded_reflex_workflow,
    prepared_application_controls,
    run_reflex_task_benchmark,
)
from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.measurements import measure_fixed_client_stream
from backend.evaluation.request_guard import EvaluationGuard, EvaluationGuardUnavailable
from backend.evaluation.saved_run_report import write_report
from backend.evaluation.task_benchmark import (
    GeneratedTaskSetup,
    read_task_run,
    run_task_benchmark,
)
from backend.utils.chat_limits import ChatLimitService, bind_evaluation_budget
from backend.utils.chat_observations import SubmitObservation
from backend.workflows.agents.factory import AgentsFactory
from backend.workflows.learner import LearnerWorkflow
from scripts.run_wp3d_baseline import (
    DIAGNOSTIC_TURNS,
    MODEL,
    QUOTA_SOURCE,
    UPSTREAM,
    SubmitWindow,
    suite_selection,
)
from tests.test_wp3d_quota_refresh import fake_clock


@pytest.mark.parametrize(
    ("capacity_stop", "contradiction", "streaming"),
    [
        (False, None, True),
        ("http", None, True),
        ("stream", None, True),
        ("generic-stream-error", None, True),
        (False, "model", False),
        (False, "provider", False),
        (False, "model", True),
        (False, "provider", True),
        (False, "late-provider", True),
        (False, "system_fingerprint", True),
        (False, "unknown-routing-control", True),
        (False, "missing-fingerprint", True),
        (False, "missing-fingerprint-null-plan", True),
    ],
)
def test_full_mocked_reflex_guard_checkpoint_and_capture(
    tmp_path, monkeypatch, capacity_stop, contradiction, streaming
):
    capacity_kind = capacity_stop
    capacity_stop = capacity_kind in {"http", "stream"}
    clock = fake_clock(monkeypatch)
    tmp_path.chmod(0o700)
    original = tmp_path / "scripted"
    run_task_benchmark(original)
    fixtures = {
        row["submission"]["turn_id"]: row
        for row in json.loads((original / "task_observations.json").read_bytes())[
            "observations"
        ]
    }
    suite, selection = suite_selection()
    calls = []
    active = None
    contradict_at = "local-comparison.t1"
    null_deployment_plan = contradiction == "missing-fingerprint-null-plan"
    missing_fingerprint = contradiction in {
        "missing-fingerprint",
        "missing-fingerprint-null-plan",
    }
    if missing_fingerprint:
        contradiction = None
    first_token = None
    observed_useful = SubmitObservation.useful

    def useful(self, now, *, answer=False, graph=False):
        observed_useful(self, now, answer=answer, graph=graph)
        if first_token is not None and not (answer or graph):
            first_token.set()

    monkeypatch.setattr(SubmitObservation, "useful", useful)

    class IncrementalStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield self.first
            await asyncio.wait_for(first_token.wait(), timeout=2)
            yield self.last

    monkeypatch.setattr(ChatOpenRouter, "_should_stream", lambda *_a, **_kw: streaming)

    def wire(request):
        nonlocal first_token
        payload = json.loads(request.content)
        assert payload["provider"]["only"] == [UPSTREAM]
        assert payload["provider"]["allow_fallbacks"] is False
        assert request.url.host == "openrouter.ai"
        calls.append(active)
        if capacity_kind == "http" and len(calls) == 15:
            return httpx.Response(429, json={"error": {"message": "mock capacity"}})
        row = fixtures[active]
        answer = (row.get("response") or {}).get("content") or "Your graph is ready."
        common = {
            "id": f"mock-{len(calls)}",
            "provider": UPSTREAM,
            "model": MODEL,
            "system_fingerprint": "mock-deployment",
            "created": 1,
        }
        if missing_fingerprint and active == contradict_at:
            common.pop("system_fingerprint")
        elif (
            contradiction in {"model", "provider", "system_fingerprint"}
            and active == contradict_at
        ):
            common[contradiction] = "unexpected-serving-identity"
        if payload.get("stream"):
            chunk = dict(
                common,
                object="chat.completion.chunk",
                choices=[
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
            )
            headers = {"content-type": "text/event-stream"}
            done = b"data: [DONE]\n\n"
            if capacity_kind in {"stream", "generic-stream-error"} and len(calls) == 15:
                first_token = asyncio.Event()
                stream = IncrementalStream()
                partial = dict(chunk)
                partial["choices"][0]["finish_reason"] = None
                error = dict(
                    chunk,
                    error={
                        "code": 429 if capacity_stop else 502,
                        "message": "mock stream failure",
                    },
                    choices=[{"index": 0, "delta": {}, "finish_reason": "error"}],
                )
                stream.first = f"data: {json.dumps(partial)}\n\n".encode()
                stream.last = f"data: {json.dumps(error)}\n\n".encode() + done
                return httpx.Response(200, headers=headers, stream=stream)
            if len(calls) == 1 or (
                contradiction == "late-provider" and active == contradict_at
            ):
                first = dict(
                    chunk,
                    choices=[
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": answer},
                            "finish_reason": None,
                        }
                    ],
                )
                last = dict(
                    chunk, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]
                )
                if len(calls) == 1:
                    first_token = asyncio.Event()
                    stream = IncrementalStream()
                    stream.first = f"data: {json.dumps(first)}\n\n".encode()
                    stream.last = f"data: {json.dumps(last)}\n\n".encode() + done
                    return httpx.Response(200, headers=headers, stream=stream)
                first["provider"] = UPSTREAM.upper()
                middle = dict(first, provider=UPSTREAM)
                last["provider"] = "unexpected-serving-identity"
                body = "".join(
                    f"data: {json.dumps(frame)}\n\n" for frame in (first, middle, last)
                ).encode()
            else:
                body = f"data: {json.dumps(chunk)}\n\n".encode()
            return httpx.Response(200, headers=headers, content=body + done)
        return httpx.Response(
            200,
            json=dict(
                common,
                object="chat.completion",
                choices=[
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": answer},
                    }
                ],
                usage={"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            ),
        )

    monkeypatch.setattr(
        httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(wire)
    )
    storage = tmp_path / "prepared"
    storage.mkdir()
    (storage / "index_manifest.json").write_text("{}")
    path_settings = SimpleNamespace(
        local_storage_dir=storage, prompts_dir=Path("backend/llm/prompts").resolve()
    )
    retrieval = KnowledgeGraphSearchSettings(_env_file=None)
    indexer = SimpleNamespace(
        kg_search_settings=retrieval,
        path_settings=path_settings,
        get_retriever=lambda _: object(),
        storage_context=SimpleNamespace(
            docstore=SimpleNamespace(get_document=lambda *a, **kw: None)
        ),
    )

    def init_nodes(learner):
        async def analyst(state):
            result = await learner.analyst_node(state)
            if contradiction and active == contradict_at:
                result = await learner.analyst_node(state)
            if artifact := fixtures[active].get("artifact"):
                graph = {
                    key: value
                    for key, value in artifact.items()
                    if key not in {"session_id", "turn_id", "timestamp"}
                }
                return {**result, "visual_artifacts": [graph], "next_step": "__end__"}
            return {**result, "next_step": "__end__"}

        learner.workflow.add_node("analyst", analyst)
        learner.workflow.add_edge(START, "analyst")
        learner.workflow.add_edge("analyst", END)

    monkeypatch.setattr(LearnerWorkflow, "_init_nodes", init_nodes)

    def model(role, version="v1"):
        return OpenRouterSettings(
            _env_file=None,
            model_name=MODEL,
            role=role,
            prompt_version=version,
            api_key="offline-fixture",
        )

    models = SimpleNamespace(
        orchestrator=model(ModelRoleType.orchestrator, {"routing": "v6"}),
        retriever=model(ModelRoleType.retriever),
        researcher=SimpleNamespace(
            prompt_version="v1",
            with_tools=model(ModelRoleType.researcher),
            structured=model(ModelRoleType.researcher),
        ),
        analyst=model(ModelRoleType.analyst),
        mentor=model(ModelRoleType.mentor),
    )
    limits = ChatLimitService(
        ChatLimitsSettings(
            _env_file=None, shared_quotas_enabled=False, global_active_workflows=1
        )
    )
    quota = {
        "observed_at": clock.now().isoformat(),
        "provider": "openrouter",
        "model": MODEL,
        "remaining_requests": 1000,
        "demo_reserve": 20,
        "daily_batch_limit": 120,
    }
    scope = "1" * 64
    ledger = tmp_path / "ledger.json"
    pending = tmp_path / "refresh.json"
    identity = {
        "grant_id": "synthetic-grant",
        "key_sha256": "a" * 64,
        "pool_id": "free-fixture",
        "model": MODEL,
        "upstream": UPSTREAM,
    }
    output = tmp_path / "mock-application"
    with (
        EvaluationGuard(
            ledger,
            quota=quota,
            max_attempts=120,
            fixed_provider=UPSTREAM,
            quota_scope=scope,
            max_refreshes=1,
        ) as guard,
        bind_evaluation_budget(guard),
    ):
        wrapper = prepare_guarded_reflex_workflow(
            limits,
            models_settings=models,
            path_settings=path_settings,
            storage_settings=SimpleNamespace(),
            indexer=indexer,
        )

        async def add_unknown_routing_control(request):
            if active == contradict_at:
                payload = json.loads(request.content)
                payload["provider"]["order"] = ["unexpected"]
                request._content = json.dumps(payload).encode()

        if contradiction == "unknown-routing-control":
            for _, client in guard._clients:
                client.event_hooks["request"].append(add_unknown_routing_control)
        controls = prepared_application_controls(wrapper, split_settings=True)
        baseline = {
            key: controls.pop(key)
            for key in ("model_admission", "retrieval_configuration")
        }
        if null_deployment_plan:
            baseline["serving_evidence_policy"] = "fixed_route_v1"
        baseline["role_serving"] = {
            "analyst": {
                "configured_sha256": content_sha256(
                    ["openrouter", MODEL, UPSTREAM, None]
                ),
                "observed_sha256": (
                    None
                    if null_deployment_plan
                    else content_sha256([UPSTREAM, MODEL, "mock-deployment"])
                ),
            }
        }
        setup = GeneratedTaskSetup(
            **controls,
            comparison_plan_sha256="2" * 64,
            storage_backend="local",
            environment="3" * 64,
            evidence_semantics="4" * 64,
            routing_policy="5" * 64,
            cache_state="warm",
            timing_boundary="reflex_application",
            task_ids=selection["tasks"],
            approved_review_turn_ids=selection["turns"],
            retrieval_diagnostic_turn_ids=list(DIAGNOSTIC_TURNS),
            baseline_controls=baseline,
            comparison_fixture=True,
        )
        window = SubmitWindow(
            guard, scope, identity, 20, (pending,), clock.now() + timedelta(minutes=30)
        )

        def before_submit(submission):
            nonlocal active
            if active is not None:
                clock.advance(65)
            if len(calls) == 11:
                pending.write_text(
                    json.dumps(
                        {
                            **identity,
                            "source": QUOTA_SOURCE,
                            "observed_at": clock.now().isoformat(),
                            "reset_at": "2026-12-09T00:00:00+00:00",
                            "used": 11,
                            "limit": 1000,
                            "remaining": 989,
                        }
                    )
                )
                pending.chmod(0o600)
            window.check(submission)
            active = submission.turn_id

        def run(configuration=setup):
            return run_reflex_task_benchmark(
                output,
                setup=configuration,
                prepare_workflow=lambda _: wrapper,
                limits=limits,
                retrieval_settings=retrieval,
                get_document=lambda _: None,
                authorized=True,
                private_scratch=tmp_path,
                suite=suite,
                before_submit=before_submit,
            )

        if contradiction:
            with pytest.raises(EvaluationGuardUnavailable, match="provider provenance"):
                run()
            checkpoint = json.loads((output / "partial_task_run.json").read_bytes())
            first, stopped = checkpoint["observations"]
            assert first["submission"]["turn_id"] == selection["turns"][0]
            assert stopped["submission"]["turn_id"] == contradict_at
            assert calls == (
                [selection["turns"][0]]
                if contradiction == "unknown-routing-control"
                else [selection["turns"][0], contradict_at]
            )
            assert (
                guard.attempts
                == len(guard.state["days"][guard.day]["reservations"])
                == 2
            )
            runtime = stopped["runtime"]
            assert runtime["usage"]["retries"] == 0
            assert "provider_serving_mismatch" in {
                failure["code"] for failure in runtime["failures"]
            }
            [attempt] = runtime["provenance"]["serving_attempts"]
            if contradiction == "unknown-routing-control":
                assert attempt["availability"] == "serving_configuration_unverified"
                assert attempt["http_status"] is None
            else:
                field = {
                    "model": "observed_model",
                    "system_fingerprint": "system_fingerprint",
                }.get(contradiction, "observed_upstream")
                assert attempt[field] == "unexpected-serving-identity"
            assert attempt["observed_sha256"] is None
            saved = read_task_run(output)
            assert (
                not saved["registered"] and saved["collection_status"] == "interrupted"
            )
            return
        if capacity_stop:
            with pytest.raises(EvaluationGuardUnavailable, match="provider capacity"):
                run()
        else:
            result = run()
        day = guard.state["days"][guard.day]
        assert (
            len(day["reservations"])
            == guard.attempts
            == len(calls)
            == (15 if capacity_stop else 20)
        )
        assert len(day["refreshes"]) == 1
        assert not guard.web_attempts

    saved = read_task_run(output)
    if capacity_stop:
        assert not saved["registered"]
        assert saved["collection_status"] == "interrupted"
        assert calls == selection["turns"][:15]
        checkpoint = json.loads((output / "partial_task_run.json").read_bytes())
        runtime = checkpoint["observations"][-1]["runtime"]
        assert runtime["usage"]["provider_attempts"] == 1
        assert runtime["usage"]["retries"] == 0
        [attempt] = runtime["provenance"]["serving_attempts"]
        assert attempt["http_status"] == (200 if capacity_kind == "stream" else 429)
        if capacity_kind == "stream":
            assert attempt["stream_error_code"] == 429
        return
    assert saved == result and calls == selection["turns"]
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["planned_turn_ids"] == calls
    assert manifest["retrieval_diagnostics"]["turn_ids"] == sorted(DIAGNOSTIC_TURNS)
    persisted = [
        json.loads(line)
        for line in (output / "runtime_records.jsonl").read_text().splitlines()
    ]
    for row in persisted:
        [attempt] = row["provenance"]["serving_attempts"]
        expected_digest = baseline["role_serving"]["analyst"]["observed_sha256"]
        if null_deployment_plan or (
            missing_fingerprint and row["scenario_id"] == contradict_at
        ):
            assert (
                attempt["observed_model"] == MODEL
                and attempt["observed_upstream"] == UPSTREAM
            )
            expected_digest = (
                content_sha256([UPSTREAM, MODEL, attempt["system_fingerprint"]])
                if null_deployment_plan
                else None
            )
        assert attempt["observed_sha256"] == expected_digest
    observations = json.loads((output / "task_observations.json").read_bytes())[
        "observations"
    ]
    for observation in observations:
        review = observation["private_review"]
        assert review["submission"]["availability"] == "captured"
        assert review["rendered_responses"]["availability"] == "captured"
        history = review["prior_delivered_history"]["value"]
        if observation["submission"]["turn_id"].endswith(".t1"):
            assert history == {"messages": [], "artifacts": []}
        else:
            assert history["messages"][0]["role"] == "user"
    write_report([output], tmp_path / "report")
    public = (tmp_path / "report/comparison.json").read_text()
    assert fixtures["local-explanation.t1"]["response"]["content"] not in public
    assert "mock-deployment" not in public


def test_guarded_stream_probe_stops_on_sse_rate_limit(tmp_path, monkeypatch):
    clock = fake_clock(monkeypatch)
    calls = []
    model = OpenRouterSettings(
        _env_file=None,
        model_name=MODEL,
        role=ModelRoleType.analyst,
        prompt_version="v6",
        api_key="offline-fixture",
    )

    def respond(request):
        payload = json.loads(request.content)
        assert payload["stream"] is True and payload["provider"]["only"] == [UPSTREAM]
        calls.append(payload["model"])
        partial = {
            "id": "fixture-probe",
            "model": MODEL,
            "created": 1,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": "A partial answer"}}],
        }
        error = partial | {
            "error": {"code": 429, "message": "fixture"},
            "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
        }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps(partial)}\n\ndata: {json.dumps(error)}\n\n",
        )

    monkeypatch.setattr(
        httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(respond)
    )
    quota = {
        "observed_at": clock.now().isoformat(),
        "provider": "openrouter",
        "model": MODEL,
        "remaining_requests": 22,
        "demo_reserve": 20,
        "daily_batch_limit": 2,
    }

    async def run(guard):
        try:
            client = AgentsFactory.get_llm_by_role(model)
            async_client = guard._clients[0][1]
            original = list(async_client.event_hooks["response"])
            guard.reserve("llm", provider="openrouter", model=MODEL)
            with pytest.raises(EvaluationGuardUnavailable, match="429"):
                await measure_fixed_client_stream(
                    client, "short", dispatch_approved=True
                )
            assert async_client.event_hooks["response"] == original
        finally:
            await guard._close_clients()

    with (
        EvaluationGuard(
            tmp_path / "probe-ledger.json",
            quota=quota,
            max_attempts=2,
            fixed_provider=UPSTREAM,
        ) as guard,
        bind_evaluation_budget(guard),
    ):
        asyncio.run(run(guard))
        assert (
            guard.attempts == len(guard.state["days"][guard.day]["reservations"]) == 1
        )
    assert calls == [MODEL]
