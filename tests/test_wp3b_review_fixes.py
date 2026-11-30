"""Offline writer-to-reader regressions for the WP3B acceptance blockers."""

import asyncio
import hashlib
import json
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.tools import tool
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START

from backend.configs.chat_limits import ChatLimitsSettings
from backend.configs.enums import ModelRoleType
from backend.configs.models import OpenRouterSettings
from backend.configs.search import KnowledgeGraphSearchSettings
from backend.evaluation import task_benchmark
from backend.evaluation.application_delivery import (
    prepare_guarded_reflex_workflow,
    prepared_application_controls,
    run_reflex_task_benchmark,
)
from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.request_guard import EvaluationGuard
from backend.evaluation.runtime_evaluation import (
    RuntimeScenario,
    SemanticJudgeResult,
    load_runtime_records,
)
from backend.evaluation.saved_run_report import review_saved_case, write_report
from backend.utils.chat_limits import ChatLimitService, bind_evaluation_budget
from backend.utils.chat_observations import SubmitObservation
from backend.workflows.agents.factory import AgentsFactory
from backend.workflows.learner import LearnerWorkflow
from scripts import evaluate_runtime_workflow as cli
from tests.test_application_delivery import fixture_setup

MODEL = "fixture/model"
PROVIDER = "Fixture Upstream"
ANALYST_ANSWER = "A synthetic explanation from the Analyst."


class FixtureEventStream(httpx.AsyncByteStream):
    def __init__(self, frames, first_token=None):
        self.frames = frames
        self.first_token = first_token

    async def __aiter__(self):
        first, *rest = self.frames
        # Split a data event across transport reads.
        midpoint = len(first) // 2
        yield first[:midpoint]
        yield first[midpoint:]
        if self.first_token is not None:
            await asyncio.wait_for(self.first_token.wait(), timeout=2)
        for frame in rest:
            yield frame


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guard_for(tmp_path, label, *, fixed_provider=None):
    return EvaluationGuard(
        tmp_path / f"quota-{label}.json",
        quota={
            "observed_at": datetime.now(UTC).isoformat(),
            "provider": "openrouter",
            "model": MODEL,
            "remaining_requests": 5,
            "demo_reserve": 1,
            "daily_batch_limit": 4,
        },
        max_attempts=2,
        fixed_provider=fixed_provider,
    )


@pytest.fixture
def app_writer(tmp_path, monkeypatch):
    requests = []
    token_signals = []
    useful = SubmitObservation.useful

    def observe_useful(self, now, *, answer=False, graph=False):
        useful(self, now, answer=answer, graph=graph)
        if token_signals and not answer and not graph:
            token_signals[-1].set()

    monkeypatch.setattr(SubmitObservation, "useful", observe_useful)
    storage = tmp_path / "prepared"
    storage.mkdir()
    (storage / "index_manifest.json").write_text("{}")
    path_settings = SimpleNamespace(
        local_storage_dir=storage,
        prompts_dir=Path(task_benchmark.__file__).resolve().parents[1]
        / "llm"
        / "prompts",
    )
    retrieval = KnowledgeGraphSearchSettings(
        _env_file=None, analyst_reranker_mode="disabled"
    )
    indexer = SimpleNamespace(
        kg_search_settings=retrieval,
        path_settings=path_settings,
        storage_context=SimpleNamespace(
            docstore=SimpleNamespace(get_document=lambda *_a, **_k: None)
        ),
    )

    @tool
    def deep_web_research(topic: str) -> str:
        """Return fixture evidence without contacting a search service."""
        return topic

    def init_nodes(learner):
        async def orchestrator(state):
            decision = await learner.call_model(
                state.messages, ModelRoleType.orchestrator
            )
            return {
                "request_scope": decision.request_scope,
                "next_step": decision.next_step,
            }

        learner.workflow.add_node("orchestrator", orchestrator)
        learner.workflow.add_node("analyst", learner.analyst_node)
        learner.workflow.add_edge(START, "orchestrator")
        learner.workflow.add_edge("orchestrator", "analyst")
        learner.workflow.add_edge("analyst", END)

    monkeypatch.setattr(LearnerWorkflow, "_init_nodes", init_nodes)
    monkeypatch.setattr(
        LearnerWorkflow, "_build_kb_search_tool", lambda self: deep_web_research
    )
    monkeypatch.setattr(
        LearnerWorkflow, "_build_visualizer_tool", lambda self: deep_web_research
    )
    single_task = next(
        task.id
        for task in task_benchmark.load_task_suite().tasks
        if len(task.turns) == 1
    )

    def prepare(label, prompt_version, outcome, streaming):
        def wire(request):
            body = json.loads(request.content)
            requests.append(body)
            is_routing = "response_format" in body
            content = (
                json.dumps(
                    {
                        "request_scope": "in_scope",
                        "next_step": "analyst",
                        "reasoning": "fixture",
                    }
                )
                if is_routing
                else ANALYST_ANSWER
            )
            provider = (
                PROVIDER
                if is_routing or outcome not in {"missing", "contradictory"}
                else ("Different Upstream" if outcome == "contradictory" else None)
            )
            usage = {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
            response_id = f"mock-{len(requests)}"
            fingerprint = "routing-v1" if is_routing else "analysis-v1"
            if streaming:
                if outcome == "duplicate-id" and not is_routing:
                    response_id = f"mock-{len(requests) - 1}"
                signal = None
                if not is_routing:
                    signal = asyncio.Event()
                    token_signals.append(signal)
                chunk = {
                    "id": response_id,
                    "model": ""
                    if outcome == "missing-model" and not is_routing
                    else MODEL,
                    "object": "chat.completion.chunk",
                    "created": 1,
                }

                def frame(**fields):
                    return (
                        b"data: "
                        + json.dumps({**chunk, **fields}).encode()
                        + b"\r\n\r\n"
                    )

                first, second = (content, "") if is_routing else content.split(" from ")
                frames = [
                    frame(
                        choices=[
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": first},
                                "finish_reason": None,
                            }
                        ],
                        **({"provider": provider} if provider else {}),
                        system_fingerprint=fingerprint,
                    ),
                    frame(
                        choices=[
                            {
                                "index": 0,
                                "delta": {
                                    "content": " from " + second if second else ""
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        **(
                            {"provider": "Different Upstream"}
                            if outcome == "conflicting-chunks" and not is_routing
                            else {}
                        ),
                    ),
                    frame(choices=[], usage=usage),
                    b"data: [DONE]\n\n",
                ]
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=FixtureEventStream(frames, signal),
                )
            return httpx.Response(
                200,
                json={
                    "id": response_id,
                    "model": MODEL,
                    **({"provider": provider} if provider else {}),
                    "object": "chat.completion",
                    "system_fingerprint": fingerprint,
                    "created": 1,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": content},
                        }
                    ],
                    "usage": usage,
                },
            )

        monkeypatch.setattr(
            httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(wire)
        )
        limits = ChatLimitService(
            settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
        )

        def model(role, version="v1"):
            return OpenRouterSettings(
                _env_file=None,
                role=role,
                model_name=MODEL,
                prompt_version=version,
                api_key="offline-fixture-key",
            )

        models = SimpleNamespace(
            orchestrator=model(ModelRoleType.orchestrator, {"routing": "v6"}),
            retriever=model(ModelRoleType.retriever),
            researcher=SimpleNamespace(
                prompt_version="v1",
                with_tools=model(ModelRoleType.researcher),
                structured=model(ModelRoleType.researcher),
            ),
            analyst=model(ModelRoleType.analyst, prompt_version),
            mentor=model(ModelRoleType.mentor),
        )
        guard = guard_for(tmp_path, label, fixed_provider=PROVIDER)
        with guard, bind_evaluation_budget(guard):
            wrapper = prepare_guarded_reflex_workflow(
                limits,
                models_settings=models,
                path_settings=path_settings,
                storage_settings=SimpleNamespace(),
                indexer=indexer,
                web_fixture=deep_web_research,
                web_fixture_sha256="6" * 64,
            )
            controls = prepared_application_controls(wrapper)
            yield controls

            output, plan_hash = yield
            setup = fixture_setup().model_copy(
                update={
                    **controls,
                    "comparison_plan_sha256": plan_hash,
                    "task_ids": [single_task],
                    "approved_review_turn_ids": [],
                    "synthetic_application": False,
                }
            )
            run_reflex_task_benchmark(
                output,
                setup=setup,
                prepare_workflow=lambda _: wrapper,
                limits=limits,
                retrieval_settings=retrieval,
                get_document=lambda _: None,
                authorized=True,
                private_scratch=tmp_path,
            )
            assert guard.attempts == 2, [sorted(request) for request in requests]

    def run_pair(outcome, *, streaming=False):
        if not streaming:
            monkeypatch.setattr(ChatOpenRouter, "_should_stream", lambda *a, **k: False)
        left = tmp_path / "evaluation/runs/left"
        right = tmp_path / "evaluation/runs/right"
        with ExitStack() as stack:
            arms = [
                prepare("left", "v1", "valid", streaming),
                prepare("right", "v2", outcome, streaming),
            ]
            for arm in arms:
                stack.callback(arm.close)
            prompts = [next(arm)["prompts"] for arm in arms]
            for arm in arms:
                next(arm)
            plan = {
                "schema_version": "evaluation-comparison-declaration-v1",
                "kind": "runtime",
                "question": "Effect of the Analyst prompt on the synthetic case",
                "treatment": {
                    "field": "prompts",
                    "left": prompts[0],
                    "right": prompts[1],
                },
            }
            # Exit the nested guard scopes in reverse order.
            for arm, output in zip(reversed(arms), (right, left), strict=True):
                with pytest.raises(StopIteration):
                    arm.send((output, content_sha256(plan)))
        return left, right, plan, requests

    return run_pair


@pytest.mark.parametrize("outcome", ["valid", "missing", "contradictory"])
def test_fixed_route_pair_uses_actual_application_writer(tmp_path, app_writer, outcome):
    assert_fixed_route_pair(tmp_path, app_writer, outcome)


@pytest.mark.parametrize(
    "outcome",
    [
        "valid",
        "missing",
        "missing-model",
        "contradictory",
        "conflicting-chunks",
        "duplicate-id",
    ],
)
def test_fixed_route_pair_streams_through_actual_application_writer(
    tmp_path, app_writer, outcome
):
    assert_fixed_route_pair(tmp_path, app_writer, outcome, streaming=True)


def assert_fixed_route_pair(tmp_path, app_writer, outcome, *, streaming=False):
    left, right, plan, requests = app_writer(outcome, streaming=streaming)
    assert len(requests) == 4
    assert requests[1]["messages"] != requests[3]["messages"]
    for request in requests:
        assert (request.get("stream") is True) == streaming
        assert request["provider"]["only"] == [PROVIDER]
        assert request["provider"]["allow_fallbacks"] is False
        if "response_format" in request:
            assert request["provider"]["require_parameters"] is True
    arms = []
    for label, run in (("left", left), ("right", right)):
        ledger = json.loads((tmp_path / f"quota-{label}.json").read_bytes())
        (day,) = ledger["days"].values()
        assert len(day["reservations"]) == 2
        manifest = json.loads((run / "manifest.json").read_bytes())
        arms.append(
            {
                "manifest_sha256": file_digest(run / "manifest.json"),
                "artifacts": manifest["artifact_sha256"],
            }
        )
        (record,) = load_runtime_records(run / "runtime_records.jsonl")
        assert {model.node for model in record.providers} == {"analyst", "orchestrator"}
        assert len(record.providers) == 2
        assert record.final_response == ANALYST_ANSWER
        assert record.usage.provider_attempts == len(day["reservations"])
        assert record.usage.retries == record.usage.tavily_searches == 0
        if streaming:
            assert all(
                model.input_tokens is model.output_tokens is model.total_tokens is None
                for model in record.providers
            )
        else:
            assert {model.role for model in record.providers} == {
                "analyst",
                "orchestrator",
            }
            assert all(model.total_tokens == 5 for model in record.providers)
        if run == left or outcome == "valid":
            assert record.provenance["serving"] == {
                "fallback_disabled": True,
                "configured_sha256": content_sha256(
                    {
                        "orchestrator": [
                            "openrouter",
                            MODEL,
                            PROVIDER.casefold(),
                            True,
                        ],
                        "analyst": ["openrouter", MODEL, PROVIDER.casefold(), None],
                    }
                ),
                "observed_sha256": content_sha256(
                    {
                        "orchestrator": [PROVIDER.casefold(), MODEL, "routing-v1"],
                        "analyst": [PROVIDER.casefold(), MODEL, "analysis-v1"],
                    }
                ),
            }
            assert {model.role: model.provider for model in record.providers} == {
                "analyst": PROVIDER,
                "orchestrator": PROVIDER,
            }
        else:
            assert "serving" not in record.provenance
    declaration = tmp_path / "comparison-plan.json"
    declaration.write_text(json.dumps({**plan, "arms": arms}))
    write_report([left, right], tmp_path / "report", declaration_path=declaration)
    report = json.loads((tmp_path / "report/comparison.json").read_bytes())
    (pair,) = report["comparison"]["pairs"]
    if outcome == "valid":
        assert report["comparison"]["status"] == "paired"
        assert pair["deltas"]["worker_steps"] == 0
    else:
        assert pair["reason"] == "serving_identity_unverified"
        assert pair["deltas"] == {}


def test_registered_task_and_retrospective_locator_use_original_writer(
    tmp_path, monkeypatch, app_writer
):
    original_register = task_benchmark.register_completed_run
    ready = []
    monkeypatch.setattr(
        cli, "current_evaluation_fingerprint", lambda: "no-registered-fixture"
    )

    def check_registration(output, **kwargs):
        records = output / "runtime_records.jsonl"
        assert (output / task_benchmark.TASK_RUN_CHECKPOINT).exists()
        assert task_benchmark.read_task_run(output)["registered"] is False
        (record,) = load_runtime_records(records)
        with pytest.raises(ValueError, match="incomplete"):
            cli._resolve_source_records(
                output.name, None, output.parent.parent, [record.scenario_id]
            )
        if ready:
            assert (
                cli._resolve_source_records(
                    "latest", None, output.parent.parent, [record.scenario_id]
                )
                == ready[-1] / records.name
            )
        else:
            with pytest.raises(ValueError, match="no completed"):
                cli._resolve_source_records(
                    "latest", None, output.parent.parent, [record.scenario_id]
                )
        manifest = original_register(output, **kwargs)
        monkeypatch.setattr(
            cli,
            "current_evaluation_fingerprint",
            lambda: manifest["evaluation_fingerprint"],
        )
        for selection in (output.name, "latest"):
            assert (
                cli._resolve_source_records(
                    selection, None, output.parent.parent, [record.scenario_id]
                )
                == records
            )
        ready.append(output)
        return manifest

    monkeypatch.setattr(task_benchmark, "register_completed_run", check_registration)
    unlink = Path.unlink
    monkeypatch.setattr(
        Path,
        "unlink",
        lambda path, *args, **kwargs: (
            None
            if path.name == task_benchmark.TASK_RUN_CHECKPOINT
            else unlink(path, *args, **kwargs)
        ),
    )
    left, right, _, _ = app_writer("valid")
    assert ready == [right, left]
    assert (left / task_benchmark.TASK_RUN_CHECKPOINT).is_file()
    assert task_benchmark.read_task_run(left)["registered"] is True
    records = left / "runtime_records.jsonl"
    (record,) = load_runtime_records(records)
    dimension = "conversational_continuity"
    scenario = RuntimeScenario(
        id=record.scenario_id,
        version=record.scenario_version,
        review_status="reviewed",
        description="Synthetic application observation",
        input=record.input,
        expectations={"judge_dimensions": [dimension]},
    )
    monkeypatch.setattr(cli, "load_runtime_scenarios", lambda _: [scenario])
    monkeypatch.setattr(
        cli, "_evaluation_session", lambda _: guard_for(tmp_path, "judge")
    )
    monkeypatch.setattr(AgentsFactory, "get_llm_by_role", lambda _: object())
    monkeypatch.setattr(
        cli,
        "evaluate_with_openevals_judge",
        lambda *_args, **_kwargs: SemanticJudgeResult(
            scenario_id=record.scenario_id,
            scenario_version=record.scenario_version,
            run_id=record.run_id,
            repetition=1,
            dimension=dimension,
            judge_provider="openrouter",
            judge_model=MODEL,
            status="success",
            score=True,
        ),
    )
    judge = tmp_path / "judge"
    assert (
        cli.main(
            [
                "judge",
                "--records",
                str(records),
                "--case-id",
                record.scenario_id,
                "--dimension",
                dimension,
                "--judge-provider",
                "openrouter",
                "--judge-model",
                MODEL,
                "--confirm-provider-calls",
                "--output-dir",
                str(judge),
            ]
        )
        == 0
    )
    assert not (judge / "task_observations.json").exists()
    write_report([judge], tmp_path / "judge-report")
    projection = json.loads((tmp_path / "judge-report/comparison.json").read_bytes())
    (row,) = projection["runs"][0]["rows"]
    assert row["metrics"][dimension]["value"] is True
    assert row["metrics"][dimension]["source_bound"] is True
    with pytest.raises(ValueError, match="select the original"):
        review_saved_case(judge, row["locator"])
    with pytest.raises(ValueError, match="source manifest is unavailable"):
        review_saved_case(judge, row["locator"], source_run=tmp_path / "missing")
    with pytest.raises(ValueError, match="matching registered run"):
        review_saved_case(judge, row["locator"], source_run=right)
    reviewed = review_saved_case(judge, row["locator"], source_run=left)
    assert reviewed["task_observation"]["submission"]["thread_id"] == record.run_id
    assert reviewed["judgments"][dimension]["score"] is True
    assert str(left) not in json.dumps(projection)


def test_generated_output_rejected_before_writer_or_workflow(tmp_path, monkeypatch):
    source = tmp_path / "source-checkout"
    source.mkdir()
    monkeypatch.setattr(
        task_benchmark, "DEFAULT_EVALUATION_ROOT", source / "data/evaluation"
    )
    unsafe = source / "ordinary"
    setup = fixture_setup().model_copy(
        update={"synthetic_application": False, "approved_review_turn_ids": []}
    )
    execute = Mock(side_effect=AssertionError("workflow reached"))
    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )
    with guard_for(tmp_path, "unsafe") as guard, bind_evaluation_budget(guard):
        with pytest.raises(ValueError, match="approved private scratch"):
            task_benchmark.run_task_benchmark(
                tmp_path / "unapproved", generated_setup=setup, execute=execute
            )
        with pytest.raises(ValueError, match="approved private scratch"):
            task_benchmark.run_task_benchmark(
                unsafe, generated_setup=setup, execute=execute, private_scratch=tmp_path
            )
        with pytest.raises(ValueError, match="approved private scratch"):
            run_reflex_task_benchmark(
                unsafe,
                setup=setup,
                prepare_workflow=execute,
                limits=limits,
                retrieval_settings=KnowledgeGraphSearchSettings(_env_file=None),
                get_document=lambda _: None,
                authorized=True,
                private_scratch=tmp_path,
            )
        assert guard.attempts == 0
    execute.assert_not_called()
    assert not unsafe.exists()
    assert not (tmp_path / "unapproved").exists()
