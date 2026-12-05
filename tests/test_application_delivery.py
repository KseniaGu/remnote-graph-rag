"""Exercise the guarded application boundary with scripted models and tools."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from app import state as app_state
from backend.configs.chat_limits import ChatLimitsSettings
from backend.configs.enums import ModelRoleType
from backend.configs.search import KnowledgeGraphSearchSettings
from backend.evaluation.application_delivery import (
    prepared_application_controls,
    run_reflex_task_benchmark,
)
from backend.evaluation.request_guard import EvaluationGuard
from backend.evaluation.saved_run_report import review_saved_case, write_report
from backend.evaluation.task_benchmark import (
    GeneratedTaskSetup,
    read_task_run,
    run_task_benchmark,
)
from backend.utils.chat_limits import (
    ChatLimitService,
    EvaluationBudgetUnavailable,
    bind_evaluation_budget,
)
from backend.workflows.agents.schemas import State
from backend.workflows.learner import LearnerWorkflow
from backend.workflows.learner_reflex import ReflexLearnerWorkflow


def fixture_setup():
    return GeneratedTaskSetup(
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
        approved_review_turn_ids=["explain-to-map.t1"],
        synthetic_application=True,
    )


def test_retrieval_diagnostics_require_approved_review_turns(tmp_path):
    setup = fixture_setup().model_copy(
        update={"capture_retrieval_diagnostics": True, "approved_review_turn_ids": []}
    )
    quota = {
        "observed_at": datetime.now(UTC).isoformat(),
        "provider": "openrouter",
        "model": "fixture/model",
        "remaining_requests": 2,
        "demo_reserve": 1,
        "daily_batch_limit": 1,
    }
    output = tmp_path / "rejected"
    with (
        EvaluationGuard(tmp_path / "quota.json", quota=quota, max_attempts=1) as guard,
        bind_evaluation_budget(guard),
        pytest.raises(ValueError, match="diagnostics require approved review turns"),
    ):
        run_task_benchmark(
            output,
            generated_setup=setup,
            execute=lambda *_: pytest.fail("unexpected execution"),
        )
    assert not output.exists()


def test_loaded_configuration_digest_tracks_only_effective_comparison_fields(tmp_path):
    @tool
    def local_tool(topic: str) -> str:
        """Return a synthetic fixture."""
        return topic

    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "index_manifest.json").write_text("{}")
    role = SimpleNamespace(
        model_dump=lambda **_: {
            "model_name": "fixture/model",
            "provider": "openrouter",
            "prompt_version": "version-one",
            "temperature": 0,
            "reasoning": {"effort": "low"},
        }
    )
    learner = SimpleNamespace(
        prompts={ModelRoleType.analyst: ("Loaded first prompt", {})},
        models_settings=SimpleNamespace(analyst=role),
        tools={local_tool.name: local_tool},
        chat_limits_settings=ChatLimitsSettings(_env_file=None),
        knowledge_graph_indexer=SimpleNamespace(
            path_settings=SimpleNamespace(local_storage_dir=storage),
            kg_search_settings=KnowledgeGraphSearchSettings(_env_file=None),
        ),
    )
    wrapper = SimpleNamespace(_workflow=learner, _web_fixture_sha256="1" * 64)
    initial = prepared_application_controls(wrapper)
    learner.prompts[ModelRoleType.analyst] = ("Loaded second prompt", {})
    changed_prompt = prepared_application_controls(wrapper)
    assert initial != changed_prompt
    assert changed_prompt == {**initial, "prompts": changed_prompt["prompts"]}
    (storage / "index_manifest.json").write_text('{"version": 2}')
    changed_storage = prepared_application_controls(wrapper)
    assert changed_storage["storage_snapshot"] != changed_prompt["storage_snapshot"]
    assert (
        changed_storage["verified_storage_manifest_sha256"]
        != changed_prompt["verified_storage_manifest_sha256"]
    )


@pytest.mark.parametrize(
    ("capacity_stop", "review_enabled"), [(False, True), (False, False), (True, True)]
)
def test_real_application_reconciles_matrix_and_keeps_exact_selected_review(
    tmp_path,
    monkeypatch,
    capacity_stop,
    review_enabled,
):
    fixture = tmp_path / "scripted"
    run_task_benchmark(fixture)
    prior = json.loads((fixture / "task_observations.json").read_bytes())[
        "observations"
    ]
    episode = [
        item for item in prior if item["submission"]["task_id"] == "explain-to-map"
    ]
    assert len(episode) == 3
    calls = []

    @tool
    def fixture_lookup(topic: str) -> dict:
        """Return synthetic evidence for the approved case."""
        return {"summary": topic, "reasoning": "HIDDEN_TOOL_REASONING"}

    def prepare(limits):
        learner = object.__new__(LearnerWorkflow)
        learner.chat_limit_service = limits
        learner.models_settings = SimpleNamespace(
            analyst=SimpleNamespace(provider="openrouter")
        )
        learner.prompts = {ModelRoleType.analyst: ("SYNTHETIC_PRIVATE_TEMPLATE", {})}
        learner.tools = {fixture_lookup.name: fixture_lookup}
        responses = []
        for row in episode:
            response = row.get("response") or {}
            responses.append(
                AIMessage(
                    content=response.get("content", ""),
                    additional_kwargs={
                        "agent": "analyst",
                        "response_evidence": response.get("evidence"),
                        "reasoning_content": "HIDDEN_MODEL_REASONING",
                        "authorization": "NEVER_CAPTURE_TRANSPORT",
                    },
                )
            )
        learner.analyst = FakeMessagesListChatModel(responses=responses)
        original_model = learner.analyst

        async def model(messages, **kw):
            if capacity_stop and len(calls) == 2:
                error = RuntimeError("synthetic 429")
                error.status_code = 429
                raise error
            return await original_model.ainvoke(messages, **kw)

        learner.analyst = SimpleNamespace(ainvoke=model)

        async def analyst(state):
            position = len(calls)
            row = episode[position]
            expected = row["submission"]["input"]
            calls.append(state.messages[-1].content)
            assert state.messages[-1].content == expected["user_message"]
            ahead = await learner.call_model(
                [("system", "SYNTHETIC_EXACT_SYSTEM_PROMPT"), *state.messages],
                ModelRoleType.analyst,
            )
            await fixture_lookup.ainvoke({"topic": "SYNTHETIC_TOOL_QUERY"})
            if row.get("artifact"):
                artifact = {
                    key: value
                    for key, value in row["artifact"].items()
                    if key not in {"session_id", "turn_id", "timestamp"}
                }
                return {"visual_artifacts": [artifact]}
            return {"messages": [ahead]}

        graph = StateGraph(State)
        graph.add_node("analyst", analyst)
        graph.add_edge(START, "analyst")
        graph.add_edge("analyst", END)
        wrapper = ReflexLearnerWorkflow()
        wrapper._workflow = learner
        wrapper._graph = graph.compile()
        return wrapper

    def no_production(*_args, **_kwargs):
        pytest.fail("the in-process adapter reached process-global application state")

    for name in (
        "get_workflow",
        "get_quick_action_cache",
        "get_session_memory_store",
        "get_chat_limit_service",
    ):
        monkeypatch.setattr(app_state, name, no_production)
    limits = ChatLimitService(
        settings=ChatLimitsSettings(
            _env_file=None,
            shared_quotas_enabled=False,
            visitor_cooldown_seconds=0.001,
        )
    )
    quota = {
        "observed_at": datetime.now(UTC).isoformat(),
        "provider": "openrouter",
        "model": "fixture/model",
        "remaining_requests": 6,
        "demo_reserve": 1,
        "daily_batch_limit": 5,
    }
    setup = fixture_setup()
    if not review_enabled:
        setup.approved_review_turn_ids = []
    output = tmp_path / "application"

    def run(*, authorized):
        return run_reflex_task_benchmark(
            output,
            setup=setup,
            prepare_workflow=prepare,
            limits=limits,
            retrieval_settings=KnowledgeGraphSearchSettings(_env_file=None),
            get_document=lambda _: None,
            authorized=authorized,
        )

    with pytest.raises(EvaluationBudgetUnavailable):
        run(authorized=False)
    assert not output.exists() and not calls
    with (
        EvaluationGuard(tmp_path / "quota.json", quota=quota, max_attempts=4) as guard,
        bind_evaluation_budget(guard),
    ):
        if capacity_stop:
            with pytest.raises(EvaluationBudgetUnavailable, match="provider capacity"):
                run(authorized=True)
        else:
            result = run(authorized=True)

    assert guard.attempts == len(calls) == (2 if capacity_stop else 3)
    assert guard.web_attempts == 0
    if capacity_stop:
        assert not (output / "manifest.json").exists()
        saved = read_task_run(output)
        assert saved["collection_status"] == "interrupted"
        saved_turns = {item["turn_id"]: item for item in saved["turn_results"]}
        assert saved_turns["explain-to-map.t2"]["verdict"] == "fail"
        assert saved_turns["explain-to-map.t3"]["reason"] == "provider_capacity_stop"
        return

    assert read_task_run(output) == result
    records = json.loads((output / "task_observations.json").read_bytes())[
        "observations"
    ]
    first, map_turn, followup = records
    assert len({row["submission"]["session_id"] for row in records}) == 1
    assert len({row["submission"]["thread_id"] for row in records}) == 3
    assert (
        map_turn["submission"]["source_response_id"] == first["response"]["response_id"]
    )
    assert (
        followup["submission"]["source_artifact_id"]
        == map_turn["artifact"]["artifact_id"]
    )
    assert all(row["population"] == "fault_injection" for row in records)
    assert all(row["runtime"]["usage"]["provider_attempts"] == 1 for row in records)
    assert first["runtime"]["provenance"]["timing_boundary"] == "reflex_application"
    assert (
        first["runtime"]["provenance"]["application_measurement"]["origin"]
        == "workflow"
    )
    assert first["response"]["content"] == episode[0]["response"]["content"]
    assert map_turn["artifact"]["nodes"] == episode[1]["artifact"]["nodes"]
    assert followup["response"]["content"] == episode[2]["response"]["content"]
    if not review_enabled:
        assert all("private_review" not in row for row in records)
        return
    assert "SYNTHETIC_EXACT_SYSTEM_PROMPT" in str(first["private_review"])
    assert "SYNTHETIC_TOOL_QUERY" in str(first["private_review"])
    assert "HIDDEN_MODEL_REASONING" not in str(first["private_review"])
    assert "HIDDEN_TOOL_REASONING" not in str(first["private_review"])
    assert "NEVER_CAPTURE_TRANSPORT" not in str(first["private_review"])
    assert "private_review" not in map_turn and "private_review" not in followup

    public = tmp_path / "public"
    write_report([output], public)
    projection = (public / "comparison.json").read_text()
    assert "SYNTHETIC_" not in projection
    locator = json.loads(projection)["runs"][0]["rows"][0]["locator"]
    inspected = review_saved_case(output, locator)
    assert inspected["task_observation"]["private_review"] == first["private_review"]
    assert "checks" in inspected["case_result"]
