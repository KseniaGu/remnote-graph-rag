import asyncio
from itertools import count
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

from app import state as app_state
from backend.configs.chat_limits import ChatLimitsSettings
from backend.configs.enums import ModelRoleType, WorkflowEventType
from backend.utils.chat_limits import (
    ChatCooldownExceeded,
    ChatLimitService,
    ChatTurnContext,
    QuotaStorageUnavailable,
    WorkflowBudgetExceeded,
    bind_chat_turn,
)
from backend.utils.chat_metrics import metrics
from backend.workflows.learner import LearnerWorkflow
from backend.workflows.learner_reflex import WorkflowEvent
from backend.workflows.presentation import GraphNode, GraphPayload
from scripts.smoke_chat_observability import SyntheticMemory, submit


@pytest.fixture
def points():
    export = pytest.importorskip("opentelemetry.sdk.metrics.export")
    reader = export.InMemoryMetricReader()
    metrics.attach(reader)

    def collect(name):
        data = reader.get_metrics_data()
        if data is None:
            return {}
        return {
            tuple(sorted(point.attributes.items())): point
            for resource in data.resource_metrics
            for scope in resource.scope_metrics
            for metric in scope.metrics
            if metric.name == name
            for point in metric.data.data_points
        }

    try:
        yield collect
    finally:
        metrics.shutdown()


def rows(points, instrument, measure="value"):
    return [
        (dict(attributes), getattr(point, measure))
        for attributes, point in points(instrument).items()
    ]


@pytest.mark.parametrize("enabled", [False, True])
def test_real_serving_boundaries_keep_presentation_and_quota(
    enabled, request, monkeypatch
):
    points = request.getfixturevalue("points") if enabled else None
    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )
    finished = []
    finish = limits.finish_turn

    async def finish_turn(admission, status):
        finished.append((admission.context, status))
        await finish(admission, status)

    monkeypatch.setattr(limits, "finish_turn", finish_turn)
    monkeypatch.setattr(app_state, "monotonic", count(10.0, 0.125).__next__)

    async def run():
        answer = await submit(limits)
        assert [message.content for message in answer.messages[1:]] == [
            "SYNTHETIC_ANSWER"
        ]
        failure = await submit(limits, failure=True)
        assert failure.error_message and len(failure.messages) == 1

    asyncio.run(run())
    assert not app_state._active_requests
    assert [
        (ctx.llm_provider_attempts, ctx.input_tokens, ctx.output_tokens, status)
        for ctx, status in finished
    ] == [
        (1, 0, 4, "success"),
        (1, 0, 4, "knowledge_base_unavailable"),
    ]
    if points is None:
        return
    assert rows(points, "chat_turns") == [
        (
            {
                "eligibility": "eligible_success",
                "origin": "workflow",
                "outcome": "answer",
            },
            1,
        ),
        (
            {
                "eligibility": "service_failure",
                "origin": "workflow",
                "outcome": "error",
            },
            1,
        ),
    ]
    assert rows(points, "chat_first_useful_duration", "count") == [
        ({"origin": "workflow"}, 1)
    ]
    assert rows(points, "chat_first_useful_duration", "sum") == [
        ({"origin": "workflow"}, 0.5)
    ]
    assert rows(points, "chat_delivery_duration", "count") == [
        ({"origin": "workflow"}, 2)
    ]
    assert rows(points, "chat_admission_duration", "count") == [
        ({"result": "admitted"}, 2)
    ]
    stage_counts = {
        (row["kind"], row["stage"], row["outcome"]): n
        for row, n in rows(points, "chat_stage_duration", "count")
    }
    assert stage_counts == {
        ("agent", "analyst", "completed"): 1,
        ("agent", "analyst", "failed"): 1,
        ("tool", "search_knowledge_base", "completed"): 1,
        ("tool", "search_knowledge_base", "failed"): 1,
    }
    token_sums = {row["field"]: n for row, n in rows(points, "chat_tokens")}
    assert token_sums == {"input": 0, "output": 8, "total": 8}
    assert all(
        row["coverage"] == "observed" and n == 2
        for row, n in rows(points, "chat_token_coverage")
    )


def test_pre_admission_and_graph_delivery_count_once(points, monkeypatch):
    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )
    monkeypatch.setattr(app_state, "get_chat_limit_service", lambda: limits)
    monkeypatch.setattr(app_state, "get_session_memory_store", SyntheticMemory)
    cases = iter(
        [
            {
                "artifacts": [
                    GraphPayload(
                        artifact_id=str(uuid4()),
                        title="Synthetic map",
                        nodes=[GraphNode(id="concept-a", label="Synthetic concept")],
                        edges=[],
                    ).model_dump()
                ]
            },
            {"artifacts": [{"invalid": True}]},
        ]
    )

    class Workflow:
        async def stream_with_tokens(self, **kwargs):
            yield WorkflowEvent(WorkflowEventType.VISUALIZATION, next(cases))
            yield WorkflowEvent(WorkflowEventType.COMPLETE, {"outcome": "graph"})
            raise AssertionError("terminal event did not close the stream")

    monkeypatch.setattr(app_state, "get_workflow", Workflow)

    async def run():
        state = app_state.AppState(_reflex_internal_init=True)
        await state._process_message("")
        await state._process_message("x" * (app_state.CHAT_MESSAGE_MAX_CHARS + 1))
        for _ in range(2):
            state = app_state.AppState(_reflex_internal_init=True)
            await state._process_message("Synthetic map request")
        assert state.error_message
        for denial in (ChatCooldownExceeded(1), QuotaStorageUnavailable()):

            async def reject(*args, error=denial):
                raise error

            monkeypatch.setattr(limits, "admit_expensive_turn", reject)
            state = app_state.AppState(_reflex_internal_init=True)
            await state._process_message("Synthetic blocked turn")
            assert state.error_message and not state.executions

    asyncio.run(run())
    assert {
        (row["origin"], row["outcome"]): n for row, n in rows(points, "chat_turns")
    } == {
        ("none", "rejected"): 2,
        ("none", "error"): 1,
        ("workflow", "graph"): 1,
        ("workflow", "error"): 1,
    }
    assert rows(points, "chat_first_useful_duration", "count") == [
        ({"origin": "workflow"}, 1)
    ]
    assert {
        row["result"]: n for row, n in rows(points, "chat_admission_duration", "count")
    } == {
        "admitted": 2,
        "rejected": 1,
        "failed": 1,
    }
    assert not points("chat_provider_attempts")
    assert all(
        row["coverage"] == "not_applicable" and n == 5
        for row, n in rows(points, "chat_token_coverage")
    )


def test_retry_reservations_and_partial_coverage_use_real_model_boundary(
    points, monkeypatch
):
    from backend.utils.chat_observations import SubmitObservation

    limits = ChatLimitService(
        settings=ChatLimitsSettings(
            _env_file=None,
            shared_quotas_enabled=False,
            max_llm_attempts_per_turn=3,
            max_logical_llm_calls_per_turn=3,
        )
    )
    context = ChatTurnContext(
        "private visitor", "private session", observe_serving=True
    )
    workflow = object.__new__(LearnerWorkflow)
    workflow.models_settings = SimpleNamespace(
        analyst=SimpleNamespace(provider="ollama")
    )
    workflow.chat_limit_service = limits

    class Retryable(Exception):
        status_code = 503

    calls = iter(
        [
            Retryable("private provider failure"),
            AIMessage(
                content="",
                response_metadata={"finish_reason": "length", "prompt_eval_count": 0},
            ),
            AIMessage(content="", response_metadata={"prompt_eval_count": 7}),
        ]
    )

    async def invoke(*args, **kwargs):
        response = next(calls)
        if isinstance(response, Exception):
            raise response
        return response

    async def no_wait(_):
        pass

    workflow.analyst = SimpleNamespace(ainvoke=invoke)
    monkeypatch.setattr("backend.workflows.learner.asyncio.sleep", no_wait)

    async def run():
        with bind_chat_turn(context):
            await workflow.call_model([], ModelRoleType.analyst)
            await workflow.call_model([], ModelRoleType.analyst)
            with pytest.raises(WorkflowBudgetExceeded):
                await workflow.call_model([], ModelRoleType.analyst)

    asyncio.run(run())
    assert context.llm_provider_attempts == 3 and context.retries_used == 1
    SubmitObservation(1.0, context=context, submitted=True).finish(
        "empty", "success", 2.0
    )
    attempts = {
        (row["attempt"], row["result"]): n
        for row, n in rows(points, "chat_provider_attempts")
    }
    assert attempts == {
        ("initial", "failed"): 1,
        ("retry", "success"): 1,
        ("initial", "success"): 1,
    }
    assert rows(points, "chat_length_stops") == [
        ({"provider": "ollama", "role": "analyst"}, 1)
    ]
    assert len(points("chat_reservations_rejected")) == 1
    assert {
        row["field"]: row["coverage"] for row, _ in rows(points, "chat_token_coverage")
    } == {
        "input": "partial",
        "output": "unknown",
        "total": "unknown",
    }
    assert not points("chat_tokens")


@pytest.mark.parametrize(
    "mode,expected_stage",
    [
        ("repeat", "completed"),
        ("incomplete", "incomplete"),
        ("cancelled", "cancelled"),
        ("timeout", "cancelled"),
    ],
)
def test_repeated_and_open_stage_boundaries_are_closed_once(
    mode, expected_stage, points, monkeypatch
):
    from backend.workflows.learner_reflex import ReflexLearnerWorkflow

    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )
    monkeypatch.setattr(limits.settings, "workflow_timeout_seconds", 0.02)
    monkeypatch.setattr(app_state, "get_chat_limit_service", lambda: limits)
    monkeypatch.setattr(app_state, "get_session_memory_store", SyntheticMemory)
    waiting = asyncio.Event()

    class Graph:
        async def astream_events(self, initial, **kwargs):
            root = {"name": "LangGraph", "run_id": "root"}
            yield {**root, "event": "on_chain_start"}
            base = {
                "name": "analyst",
                "parent_ids": ["root"],
                "metadata": {"langgraph_node": "analyst"},
            }
            for run_id in ("first", "second") if mode == "repeat" else ("first",):
                start = {**base, "event": "on_chain_start", "run_id": run_id}
                yield start
                yield start
                if mode == "repeat":
                    end = {
                        **base,
                        "event": "on_chain_end",
                        "run_id": run_id,
                        "data": {"output": {}},
                    }
                    yield end
                    yield end
            if mode == "repeat":
                yield {
                    **root,
                    "event": "on_chain_end",
                    "data": {
                        "output": {
                            "messages": initial["messages"],
                            "request_scope": "out_of_scope",
                        },
                    },
                }
            elif mode in ("cancelled", "timeout"):
                waiting.set()
                await asyncio.Future()

    wrapper = ReflexLearnerWorkflow()
    wrapper._graph = Graph()
    monkeypatch.setattr(app_state, "get_workflow", lambda: wrapper)

    async def run():
        state = app_state.AppState(_reflex_internal_init=True)
        task = asyncio.create_task(state._process_message("Synthetic submit"))
        if mode == "cancelled":
            await waiting.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        assert not state.is_processing

    asyncio.run(run())
    assert rows(points, "chat_stage_duration", "count") == [
        (
            {"kind": "agent", "outcome": expected_stage, "stage": "analyst"},
            2 if mode == "repeat" else 1,
        )
    ]
    assert [(row["outcome"], n) for row, n in rows(points, "chat_turns")] == [
        ("out_of_scope" if mode == "repeat" else mode, 1)
    ]
    assert not points("chat_first_useful_duration")


def test_cached_replay_counts_new_turn_without_work(points, monkeypatch):
    from app.strings import QUICK_ACTIONS
    from backend.workflows.presentation import CachedTurn, Message

    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )
    identity = {"session_id": str(uuid4()), "turn_id": str(uuid4())}
    cached = CachedTurn(
        **identity,
        artifacts=[],
        agent_history=["analyst"],
        responses=[
            Message(
                **identity,
                role="assistant",
                agent="analyst",
                content="Synthetic cached answer",
                timestamp="00:00",
                response_id=str(uuid4()),
                dom_id=f"message-{uuid4().hex}",
            )
        ],
    )
    monkeypatch.setattr(app_state, "get_chat_limit_service", lambda: limits)
    monkeypatch.setattr(app_state, "get_session_memory_store", SyntheticMemory)
    monkeypatch.setattr(
        app_state,
        "get_quick_action_cache",
        lambda: SimpleNamespace(get=lambda _: cached),
    )
    monkeypatch.setattr(
        app_state, "get_workflow", lambda: pytest.fail("Cache invoked the workflow")
    )
    monkeypatch.setattr(app_state, "CACHED_TOKENS_REPLAY_LATENCY", 0)
    prompt = next(
        prompt for _, title, prompt in QUICK_ACTIONS if title == "Map relationships"
    )
    state = app_state.AppState(_reflex_internal_init=True)
    asyncio.run(state._process_message(prompt))
    assert (
        state.executions[-1].turn_id != cached.turn_id
        and state.messages[-1].content == "Synthetic cached answer"
    )
    assert rows(points, "chat_turns") == [
        ({"eligibility": "eligible_success", "origin": "cache", "outcome": "answer"}, 1)
    ]
    assert rows(points, "chat_first_useful_duration", "count") == [
        ({"origin": "cache"}, 1)
    ]
    assert not points("chat_stage_duration") and not points("chat_provider_attempts")
    assert all(
        row["coverage"] == "not_applicable"
        for row, _ in rows(points, "chat_token_coverage")
    )


def test_retrieval_fallback_and_tavily_retry_count_actual_work(points, monkeypatch):
    from langchain_core.messages import HumanMessage

    from backend.workflows.agents.schemas import State
    from backend.workflows.agents.tools import deep_web_research

    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )
    context = ChatTurnContext("visitor", "session", observe_serving=True)
    workflow = object.__new__(LearnerWorkflow)
    workflow.create_messages_to_pass = lambda *args: []

    async def invalid_selection(*args, **kwargs):
        return AIMessage(content="")

    class Retryable(Exception):
        status_code = 503

    calls = []

    def fake_search(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise Retryable("private")
        return {"results": []}

    async def no_wait(_):
        pass

    workflow.call_model = invalid_selection
    search = deep_web_research(SimpleNamespace(search=fake_search), limits)
    monkeypatch.setattr("backend.workflows.agents.tools.asyncio.sleep", no_wait)

    async def run():
        with bind_chat_turn(context):
            update = await workflow.retriever_node(State())
            assert await workflow.orchestrator_node(State(**update)) == {
                "next_step": "__end__"
            }
            miss = State(retriever_empty=True, retrieval_status="topic_mismatch")
            restricted_miss = miss.model_copy(
                update={"messages": [HumanMessage(content="Do not search online.")]}
            )
            limited = await workflow.orchestrator_node(restricted_miss)
            assert limited["retrieval_limitation"] == "local_only_miss"
            assert limited["next_step"] == "__end__"
            assert not points("chat_fallbacks")
            assert await workflow.orchestrator_node(miss) == {"next_step": "researcher"}
            assert not calls
            await search.ainvoke({"topic": "synthetic topic"})

    asyncio.run(run())
    assert (
        context.tavily_attempts == 2
        and context.tavily_logical_searches == context.retries_used == 1
    )
    assert rows(points, "chat_fallbacks") == [({"cause": "topic_mismatch"}, 1)]
    assert {
        (row["kind"], row["provider"], row["attempt"], row["result"]): n
        for row, n in rows(points, "chat_provider_attempts")
    } == {
        ("tool", "tavily", "initial", "failed"): 1,
        ("tool", "tavily", "retry", "success"): 1,
    }


def test_first_useful_record_failure_preserves_success(points, monkeypatch):
    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )
    finished = []
    finish = limits.finish_turn

    async def finish_turn(admission, status):
        finished.append(status)
        await finish(admission, status)

    def fail(*args):
        raise RuntimeError("private-histogram-detail")

    monkeypatch.setattr(limits, "finish_turn", finish_turn)
    monkeypatch.setattr(
        metrics._histograms["chat_first_useful_duration"], "record", fail
    )

    state = asyncio.run(submit(limits))
    assert state.messages[-1].content == "SYNTHETIC_ANSWER"
    assert not state.error_message
    assert not app_state._active_requests
    assert finished == ["success"]
    assert rows(points, "chat_turns")[0][0]["outcome"] == "answer"


@pytest.mark.parametrize("failure", ["counter", "observation"])
def test_terminal_record_failure_preserves_cancellation_and_cleanup(
    failure, points, monkeypatch
):
    from backend.utils.chat_observations import SubmitObservation

    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )
    finished = []
    finish = limits.finish_turn
    waiting = asyncio.Event()

    async def finish_turn(admission, status):
        finished.append(status)
        await finish(admission, status)

    class Workflow:
        async def stream_with_tokens(self, **kwargs):
            waiting.set()
            await asyncio.Future()
            yield  # The cancelled stream never yields an event.

    def fail(*args):
        raise RuntimeError("private-terminal-detail")

    if failure == "counter":
        monkeypatch.setattr(metrics._counters["chat_turns"], "add", fail)
    else:
        monkeypatch.setattr(SubmitObservation, "finish", fail)
    monkeypatch.setattr(limits, "finish_turn", finish_turn)
    monkeypatch.setattr(app_state, "get_chat_limit_service", lambda: limits)
    monkeypatch.setattr(app_state, "get_session_memory_store", SyntheticMemory)
    monkeypatch.setattr(app_state, "get_workflow", Workflow)

    async def run():
        state = app_state.AppState(_reflex_internal_init=True)
        task = asyncio.create_task(state._process_message("Synthetic submit"))
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not state.is_processing
        assert state.executions[-1].outcome == "cancelled"
        assert state.session_id not in app_state._active_requests

    asyncio.run(run())
    assert finished == ["cancelled"]


@pytest.mark.parametrize(
    "provider,usage,expected,stop",
    [
        ("gemini", {"prompt_token_count": 7}, {"input": 7}, "MAX_TOKENS"),
        ("gemini", {"prompt_token_count": 0}, {}, "STOP"),
        (
            "gemini",
            {
                "prompt_token_count": 7,
                "thoughts_token_count": 3,
                "total_token_count": 12,
            },
            {"input": 7, "total": 12},
            "STOP",
        ),
        (
            "gemini",
            {
                "prompt_token_count": 7,
                "candidates_token_count": 2,
                "thoughts_token_count": 3,
                "total_token_count": 12,
            },
            {"input": 7, "output": 5, "total": 12},
            "STOP",
        ),
        ("vllm", {"prompt_tokens": 0}, {"input": 0}, "length"),
        ("vllm", {"prompt_tokens": 7}, {"input": 7}, "stop"),
        ("vllm", None, {}, "stop"),
        (
            "openai",
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            {"input": 0, "output": 0, "total": 0},
            "stop",
        ),
    ],
)
def test_token_coverage_uses_provider_response_evidence(
    provider, usage, expected, stop, points
):
    from backend.utils.chat_observations import ProviderAttempt, SubmitObservation

    if provider == "gemini":
        from google.genai.types import GenerateContentResponse
        from langchain_google_genai.chat_models import _response_to_result

        result = _response_to_result(
            GenerateContentResponse(
                candidates=[
                    {
                        "content": {"role": "model", "parts": [{"text": "synthetic"}]},
                        "finish_reason": stop,
                    }
                ],
                usage_metadata=usage,
            )
        )
    else:
        from langchain_openai import ChatOpenAI

        result = ChatOpenAI._create_chat_result(
            SimpleNamespace(model_name="synthetic"),
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "synthetic"},
                        "finish_reason": stop,
                    }
                ],
                "usage": usage,
            },
        )

    generation = result.generations[0]
    response = generation.message
    response.response_metadata.update(result.llm_output or {})
    response.response_metadata.update(generation.generation_info or {})
    context = ChatTurnContext(
        "visitor", "session", observe_serving=True, llm_provider_attempts=1
    )
    ProviderAttempt(context, "model", provider, "analyst").observe_model_response(
        response
    )
    SubmitObservation(1.0, context=context, submitted=True).finish(
        "empty", "success", 2.0
    )

    if stop in {"MAX_TOKENS", "length"}:
        assert rows(points, "chat_length_stops") == [
            ({"provider": provider, "role": "analyst"}, 1),
        ]
    else:
        assert not points("chat_length_stops")
    assert {
        row["field"]: count for row, count in rows(points, "chat_tokens")
    } == expected
    assert {
        row["field"]: row["coverage"] for row, _ in rows(points, "chat_token_coverage")
    } == {
        field: "observed" if field in expected else "unknown"
        for field in ("input", "output", "total")
    }
