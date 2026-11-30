import asyncio
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import state as app_state
from backend.configs.chat_limits import ChatLimitsSettings
from backend.evaluation.measurements import (
    STREAM_PROMPTS,
    LoadTurn,
    measure_fixed_client_stream,
    measure_load,
    measure_model_stream,
    unavailable_engine_measurement,
)
from backend.evaluation.request_guard import EvaluationGuard
from backend.evaluation.task_benchmark import (
    GeneratedTaskSetup,
    read_task_run,
    run_task_benchmark,
    scripted_turn,
)
from backend.utils.chat_limits import (
    ChatLimitService,
    EvaluationBudgetUnavailable,
    bind_evaluation_budget,
)
from backend.utils.chat_observations import capture_submit_observations
from scripts.smoke_chat_observability import SyntheticMemory, synthetic_workflow


@pytest.mark.parametrize(
    ("values", "token_boundaries", "first", "ttft", "tpot"),
    [
        (["", "two or more tokens", "", "another chunk"], False, 2, None, None),
        (["", "a", "", "b"], True, 2, 2, 2),
        ([], True, None, None, None),
        (["", ""], False, None, None, None),
        (["a"], True, 1, 1, None),
    ],
)
def test_measure_content_stream(values, token_boundaries, first, ttft, tpot):
    async def stream():
        for value in values:
            yield value

    ticks = iter(range(20))
    result = asyncio.run(
        measure_model_stream(
            stream,
            visible_text=str,
            one_token_per_content_event=token_boundaries,
            clock=ticks.__next__,
        )
    )
    assert result["first_content_chunk"] == first
    assert result["ttft"] == ttft
    assert result["tpot"] == tpot
    assert result["inter_content_chunk_gaps"] == ([2] if len(values) == 4 else [])
    assert all(
        item["value"] is None
        for item in unavailable_engine_measurement()["fields"].values()
    )


def test_fixed_model_probe_keeps_the_original_stream_and_excludes_reasoning():
    from langchain_core.messages import AIMessageChunk

    dispatched = []

    class Client:
        async def astream(self, prompt):
            dispatched.append(prompt)
            yield AIMessageChunk(
                content=[{"type": "reasoning", "reasoning": "PRIVATE"}]
            )
            yield AIMessageChunk(
                content=[{"type": "text", "text": "two visible words"}]
            )

    with pytest.raises(ValueError, match="authorization"):
        asyncio.run(measure_fixed_client_stream(Client(), "short"))
    assert not dispatched
    result = asyncio.run(
        measure_fixed_client_stream(Client(), "short", dispatch_approved=True)
    )
    assert dispatched == [STREAM_PROMPTS["short"]]
    assert result["content_events"] == 1 and result["ttft"] is None
    assert "PRIVATE" not in str(result)


@pytest.mark.parametrize("concurrency", [1, 2])
def test_bounded_concurrent_reflex_submits_save_per_observation_timings(
    monkeypatch, concurrency
):
    limits = ChatLimitService(
        settings=ChatLimitsSettings(
            _env_file=None,
            shared_quotas_enabled=False,
        )
    )
    workflow = synthetic_workflow(limits, delay=0.005)
    monkeypatch.setattr(app_state, "get_workflow", lambda: workflow)
    monkeypatch.setattr(app_state, "get_chat_limit_service", lambda: limits)
    monkeypatch.setattr(app_state, "get_session_memory_store", SyntheticMemory)
    active = peak = 0

    async def submit(prompt):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            state = app_state.AppState(_reflex_internal_init=True)
            await state._process_message(prompt)
            assert state.executions[-1].outcome == "answer"
            return LoadTurn("completed", True, 4)
        finally:
            active -= 1

    async def run():
        with capture_submit_observations() as rows:
            load = await measure_load(
                ["one", "two", "three"],
                submit,
                concurrency=concurrency,
                timeout_seconds=3,
            )
        return load, rows

    load, rows = asyncio.run(run())
    assert peak == concurrency
    assert load["offered"] == load["admitted"] == load["counts"]["completed"] == 3
    assert load["output_tokens_per_second"] == 12 / load["elapsed"]
    assert len({row["turn_id"] for row in rows}) == 3
    for row in rows:
        offsets = row["offsets"]
        ordered = [
            offsets[key]
            for key in (
                "history_load_start",
                "history_load_end",
                "admission_start",
                "admission_end",
                "summary_load_start",
                "summary_load_end",
                "workflow_start",
                "first_useful_output",
                "terminal_delivery",
                "persistence_start",
                "persistence_end",
            )
        ]
        assert ordered == sorted(ordered)
        assert row["execution"]["stages"][0]["agent"] == "analyst"
        assert row["tool_invocations"][0]["name"] == "search_knowledge_base"
        assert (
            row["tool_invocations"][0]["end_offset"]
            >= row["tool_invocations"][0]["start_offset"]
        )
        assert "SYNTHETIC_" not in str(row)


def test_generated_episode_reuses_deliveries_and_requires_guard(tmp_path):
    generated = GeneratedTaskSetup(
        comparison_plan_sha256="1" * 64,
        storage_snapshot="index_manifest.json@sha256:" + "2" * 64,
        storage_backend="local",
        environment="3" * 64,
        prompts="4" * 64,
        settings="5" * 64,
        tools="6" * 64,
        evidence_semantics="7" * 64,
        routing_policy="8" * 64,
        verified_storage_manifest_sha256=["2" * 64],
        cache_state="warm",
        timing_boundary="reflex_application",
        task_ids=["explain-to-map"],
    )
    output = tmp_path / "run"
    seen = []

    def simulated_adapter(suite, turn, submission):
        fixture = scripted_turn(suite, turn, submission)
        if seen:
            assert submission.source_response_id or submission.source_artifact_id
        seen.append(submission)
        runtime = fixture.runtime.model_copy(update={"source_mode": "controlled_live"})
        return type(fixture).model_validate(
            {
                **fixture.model_dump(),
                "runtime": runtime.model_dump(),
                "population": "generated_response",
            }
        )

    with pytest.raises(EvaluationBudgetUnavailable):
        run_task_benchmark(
            output,
            execute=simulated_adapter,
            generated_setup=generated,
            private_scratch=tmp_path,
        )
    assert not output.exists() and not seen
    quota = {
        "observed_at": datetime.now(UTC).isoformat(),
        "provider": "openrouter",
        "model": "fixture/model",
        "remaining_requests": 3,
        "demo_reserve": 1,
        "daily_batch_limit": 2,
    }
    with (
        EvaluationGuard(tmp_path / "quota.json", quota=quota, max_attempts=2) as guard,
        bind_evaluation_budget(guard),
    ):
        result = run_task_benchmark(
            output,
            execute=simulated_adapter,
            generated_setup=generated,
            private_scratch=tmp_path,
        )
    assert guard.attempts == 0
    assert read_task_run(output) == result
    assert result["turns"]["planned"] == 20
    observed = [row for row in result["turn_results"] if "checks" in row]
    assert len(observed) == 3
    assert any(
        check["reason"] == "requires_reviewed_semantic_assessment"
        for row in observed
        for check in row["checks"]
    )


def test_debug_examples_default_no_dispatch_and_local_mock(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/local/wp3b_examples.py"
    if not path.is_file():
        pytest.skip("local debugger examples are kept outside Git")
    from backend.workflows.agents.factory import AgentsFactory
    from scripts.local.wp3b_examples import model_example, retrieval_example

    calls = []

    async def invoke(messages):
        calls.append(messages)
        return {
            "raw": object(),
            "parsed": {"next_step": "retriever"},
            "parsing_error": None,
        }

    def factory(settings):
        assert settings.base_url == "http://127.0.0.1:11434"
        return SimpleNamespace(
            with_structured_output=lambda *args, **kwargs: SimpleNamespace(
                ainvoke=invoke
            )
        )

    monkeypatch.setattr(AgentsFactory, "get_llm_by_role", factory)
    with pytest.raises(ValueError, match="approve"):
        retrieval_example(Path("/no-snapshot"), Path("/no-embedder"))
    with pytest.raises(ValueError, match="approve"):
        asyncio.run(model_example("fixture/model"))
    with pytest.raises(ValueError, match="matching reservation guard"):
        asyncio.run(
            model_example("fixture/model", remote_provider="fixture", approved=True)
        )
    assert not calls
    result = asyncio.run(
        model_example(
            "fixture/model",
            installed_models=("fixture/model",),
            approved=True,
        )
    )
    assert len(calls) == 1 and result["parsed"]["next_step"] == "retriever"


def test_retrieval_debug_example_reuses_read_only_tool_entry_points(
    monkeypatch, tmp_path
):
    path = Path(__file__).resolve().parents[1] / "scripts/local/wp3b_examples.py"
    if not path.is_file():
        pytest.skip("local debugger examples are kept outside Git")
    from langchain_core.messages import ToolMessage

    from backend.workflows.agents.factory import AgentsFactory
    from backend.workflows.agents.retrieval_access import RetrievalStoreAccess
    from backend.workflows.agents.tools import KnowledgeSearchInput
    from backend.workflows.learner import LearnerWorkflow
    from scripts import evaluate_retrieval_pipeline
    from scripts.local.wp3b_examples import retrieval_example

    def forbid_dispatch(*args, **kwargs):
        pytest.fail("retrieval example initialized a generative model")

    model_path = tmp_path / "fixture-model"
    settings = SimpleNamespace(analyst_reranker_mode="disabled")
    monkeypatch.setattr(AgentsFactory, "get_llm_by_role", forbid_dispatch)
    monkeypatch.setattr(
        evaluate_retrieval_pipeline,
        "load_indexer",
        lambda args: (SimpleNamespace(kg_search_settings=settings), model_path),
    )
    monkeypatch.setattr(RetrievalStoreAccess, "__init__", lambda *args: None)
    monkeypatch.setattr(
        RetrievalStoreAccess, "docstore_node", lambda self, key: {"id": key}
    )

    def search(tool_call):
        assert KnowledgeSearchInput.model_validate(tool_call["args"]).queries == [
            "Synthetic query"
        ]
        return ToolMessage(content="Synthetic context", tool_call_id="local-debug")

    monkeypatch.setattr(
        LearnerWorkflow,
        "_build_kb_search_tool",
        lambda self: SimpleNamespace(name="search_knowledge_base", invoke=search),
    )
    monkeypatch.setattr(
        LearnerWorkflow,
        "_build_visualizer_tool",
        lambda self: SimpleNamespace(invoke=lambda queries: {**queries, "graph": None}),
    )
    result = retrieval_example(
        tmp_path, model_path, "Synthetic query", chunk_id="fixture-note", approved=True
    )
    assert result["analyst"].content == "Synthetic context"
    assert result["visualizer"].queries == ["Synthetic query"]
    assert result["stored_source"]["id"] == "fixture-note"
    assert result["preview"] is None
