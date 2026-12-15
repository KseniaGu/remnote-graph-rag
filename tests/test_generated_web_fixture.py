import asyncio
import hashlib
import json

import pytest
from langgraph.graph import END, START, StateGraph

from backend.configs.search import KnowledgeGraphSearchSettings
from backend.evaluation.learner_tasks import (
    load_task_suite,
    obtained_web_evidence_status,
    runtime_scenarios,
)
from backend.evaluation.runtime_evaluation import RuntimeScenario, ScenarioInput
from backend.evaluation.runtime_live import record_live_events
from backend.utils.chat_limits import ChatTurnContext
from backend.workflows.agents.schemas import State
from backend.workflows.learner_reflex import ReflexLearnerWorkflow

LOOKUPS = [
    ("true-local-miss.t1", "RetNet Retentive Network", "web:retnet"),
    ("resolve-term.t2", "Medusa speculative decoding", "web:medusa"),
]


async def _record_lookup(turn, query, fault):
    from backend.evaluation.task_web_fixture import (
        capture_public_web_result,
        public_reference_web_fixture,
    )

    bodies = []

    async def lookup(_state):
        bodies.append(await public_reference_web_fixture.ainvoke({"topic": query}))
        return {"next_step": "__end__"}

    worker = "analyst" if fault == "wrong_worker" else "researcher"
    builder = StateGraph(State)
    builder.add_node(worker, lookup)
    builder.add_edge(START, worker)
    builder.add_edge(worker, END)
    graph = builder.compile()

    async def events():
        async for event in graph.astream_events({"messages": []}, version="v2"):
            kind = event["event"]
            if kind == "on_tool_start" and fault == "missing_start":
                continue
            if kind == "on_tool_start" and fault == "wrong_query":
                event = {**event, "data": {"input": {"topic": query.split()[0]}}}
            if kind == "on_tool_end":
                if fault == "missing_end":
                    continue
                if fault == "split_call":
                    event = {**event, "run_id": "unmatched-tool-end"}
                if fault == "wrong_end_worker":
                    event = {
                        **event,
                        "metadata": {**event["metadata"], "langgraph_node": "analyst"},
                    }
                if fault == "failed":
                    event = {**event, "event": "on_tool_error"}
                if fault in {
                    "wrong_url",
                    "wrong_excerpt",
                    "no_output",
                    "truncated",
                    "unrelated",
                    "empty_capture",
                }:
                    output = event["data"]["output"]
                    corrupted = {
                        "wrong_url": output.replace("arxiv.org", "example.org"),
                        "wrong_excerpt": output.replace("Content: ", "Content: Fact: "),
                        "no_output": None,
                        "truncated": output[:-1],
                        "unrelated": "Another result for the query.",
                        "empty_capture": "No web search results found.",
                    }[fault]
                    event = {**event, "data": {**event["data"], "output": corrupted}}
            yield event

    wrapper = ReflexLearnerWorkflow()
    context = ChatTurnContext(
        visitor_id="visitor", session_id="session", turn_id="turn"
    )
    record = await record_live_events(
        events(),
        RuntimeScenario(
            id=turn.id,
            input=ScenarioInput(user_message="Learner prompt"),
            review_status="reviewed",
            description="Native tool fixture capture",
            expectations=runtime_scenarios(load_task_suite())[turn.id],
        ),
        wrapper,
        context,
        run_id="run",
        thread_id="thread",
        checkpoint_ns="session",
        input_message_count=0,
        repetition=1,
        wire_usage_by_id={},
        settings=KnowledgeGraphSearchSettings(_env_file=None),
        started=0,
        event_clock=lambda: 1,
        capture_web_result=None
        if fault == "unbound_fixture"
        else capture_public_web_result,
    )
    return record, bodies[0]


@pytest.mark.parametrize("turn_id,query,source_id", LOOKUPS)
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "wrong_query",
        "unbound_fixture",
        "wrong_worker",
        "wrong_end_worker",
        "wrong_url",
        "wrong_excerpt",
        "missing_start",
        "missing_end",
        "no_output",
        "split_call",
        "truncated",
        "empty_result",
        "empty_capture",
        "unrelated",
        "failed",
    ],
)
def test_canonical_fixture_capture_requires_same_qualified_successful_call(
    turn_id, query, source_id, fault
):
    from backend.evaluation.task_web_fixture import (
        PUBLIC_WEB_FIXTURE_SHA256,
        PUBLIC_WEB_FIXTURE_VERSION,
    )

    suite = load_task_suite()
    turn = next(t for task in suite.tasks for t in task.turns if t.id == turn_id)
    source = suite.references[source_id].source
    hard_coded_fixture_format = (
        f"[Result 1] (Relevance: 1.00)\nTitle: {source.title}\n"
        f"URL: {source.url}\nContent: {source.excerpt}\n\nTotal sources found: 1"
    )
    if fault == "empty_result":
        query = "ResNet" if source_id == "web:retnet" else "Medusa mythology"
    record, delivered = asyncio.run(_record_lookup(turn, query, fault))
    assert record.usage.tavily_searches == 0
    if fault == "empty_result":
        assert delivered == "No web search results found."
    else:
        assert delivered == hard_coded_fixture_format

    status = obtained_web_evidence_status(
        suite, turn, record, runtime_scenarios(suite)[turn.id]
    )
    if fault:
        assert status != "pass"
        assert all(
            source_id not in call.evidence_ids
            and all(item.fixture_result is None for item in call.bounded_evidence)
            for call in record.tools
        )
        return

    assert status == "pass"
    [call] = record.tools
    [captured] = call.bounded_evidence
    assert call.evidence_ids == [captured.evidence_id] == [source_id]
    assert captured.query == query
    assert captured.excerpt == source.excerpt
    assert captured.fixture_result.version == PUBLIC_WEB_FIXTURE_VERSION
    assert captured.fixture_result.fixture_sha256 == PUBLIC_WEB_FIXTURE_SHA256
    assert (
        captured.fixture_result.body_sha256
        == hashlib.sha256(delivered.encode()).hexdigest()
    )


@pytest.mark.parametrize(
    "query,fail_delivery,branch",
    [
        ("Medusa speculative decoding", True, "retry_with_evidence"),
        ("Medusa", True, "retry_without_evidence"),
        ("Medusa speculative decoding", False, "verification"),
    ],
)
def test_application_selects_and_replays_medusa_follow_up(
    tmp_path, monkeypatch, query, fail_delivery, branch
):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    from backend.configs.chat_limits import ChatLimitsSettings
    from backend.evaluation.application_delivery import (
        prepare_guarded_reflex_workflow,
        run_reflex_task_benchmark,
    )
    from backend.evaluation.evaluation_reporting import TASK_RUN_CHECKPOINT
    from backend.evaluation.request_guard import EvaluationGuard
    from backend.evaluation.saved_run_report import review_saved_case, write_report
    from backend.evaluation.task_benchmark import (
        OBSERVATIONS,
        GeneratedTaskSetup,
        TaskRun,
        read_task_run,
    )
    from backend.evaluation.task_web_fixture import public_reference_web_fixture
    from backend.utils.chat_errors import AIServiceUnavailable
    from backend.utils.chat_limits import ChatLimitService, bind_evaluation_budget
    from backend.workflows.learner import LearnerWorkflow

    source = load_task_suite().references["web:medusa"].source
    admitted = source.model_dump(exclude={"excerpt"})
    admitted.update(source_id=f"web:{source.url}", title="Medusa")
    follow_ups = []
    bodies = []
    prefixes = []
    search = KnowledgeGraphSearchSettings(_env_file=None)
    indexer = SimpleNamespace(
        kg_search_settings=search,
        path_settings=SimpleNamespace(local_storage_dir=tmp_path),
    )

    def fixture_learner(
        self,
        *_args,
        chat_limit_service,
        prepared_indexer,
        web_search_tool,
    ):
        assert web_search_tool is public_reference_web_fixture
        self.chat_limit_service = chat_limit_service
        self.knowledge_graph_indexer = prepared_indexer

        def use_researcher(state):
            prompt = state.messages[-1].content
            return "researcher" if prompt.startswith("Yes, please look") else "analyst"

        async def researcher(_state):
            value = await web_search_tool.ainvoke({"topic": query})
            bodies.append(value)
            return {"context": value}

        async def analyst(state):
            prompt = state.messages[-1].content
            if use_researcher(state) == "researcher":
                if fail_delivery:
                    raise AIServiceUnavailable()
                answer = (
                    "Medusa uses prediction heads. The base model checks proposals."
                )
                evidence = {"sources": [admitted]}
            elif len(state.messages) == 1:
                answer = (
                    "Medusa is a speculative decoding method. Want me to look it up?"
                )
                evidence = None
            else:
                follow_ups.append(prompt)
                checkpoint = TaskRun.model_validate_json(
                    (output / TASK_RUN_CHECKPOINT).read_bytes()
                )
                prefixes.append((checkpoint, read_task_run(output)))
                answer = "Let's review how Medusa proposes and checks tokens."
                evidence = None
            return {
                "messages": [
                    AIMessage(
                        content=answer,
                        additional_kwargs={
                            "agent": "analyst",
                            "response_evidence": evidence,
                        },
                    )
                ],
                "next_step": "__end__",
            }

        self.workflow = StateGraph(State)
        self.workflow.add_node("researcher", researcher)
        self.workflow.add_node("analyst", analyst)
        self.workflow.add_conditional_edges(
            START, use_researcher, ["analyst", "researcher"]
        )
        self.workflow.add_edge("researcher", "analyst")
        self.workflow.add_edge("analyst", END)

    monkeypatch.setattr(LearnerWorkflow, "__init__", fixture_learner)
    limits = ChatLimitService(
        settings=ChatLimitsSettings(
            _env_file=None,
            shared_quotas_enabled=False,
            visitor_cooldown_seconds=0.001,
        )
    )
    setup = GeneratedTaskSetup(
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
        task_ids=["resolve-term"],
        approved_review_turn_ids=[f"resolve-term.t{i}" for i in range(1, 4)],
        capture_retrieval_diagnostics=False,
        baseline_controls={},
        synthetic_application=True,
    )
    quota = {
        "provider": "openrouter",
        "model": "fixture/model",
        "observed_at": datetime.now(UTC).isoformat(),
        "remaining_requests": 1,
        "demo_reserve": 0,
        "daily_batch_limit": 1,
    }

    def prepare(service):
        return prepare_guarded_reflex_workflow(
            service,
            models_settings=None,
            path_settings=indexer.path_settings,
            storage_settings=None,
            indexer=indexer,
        )

    output = tmp_path / "episode"
    with (
        EvaluationGuard(tmp_path / "ledger.json", quota=quota, max_attempts=1) as guard,
        bind_evaluation_budget(guard),
    ):
        result = run_reflex_task_benchmark(
            output,
            setup=setup,
            prepare_workflow=prepare,
            limits=limits,
            retrieval_settings=search,
            get_document=lambda _: None,
            authorized=True,
        )

    assert guard.attempts == guard.web_attempts == 0
    assert read_task_run(output) == result
    run = TaskRun.model_validate_json((output / OBSERVATIONS).read_bytes())
    first, looked_up, recovered = run.observations
    [(checkpoint, prefix)] = prefixes
    assert checkpoint.observations == [first, looked_up]
    assert checkpoint.in_flight.input == recovered.submission.input
    assert checkpoint.in_flight.branch == recovered.submission.branch
    assert prefix["registered"] is False
    assert prefix["turn_results"][:2] == result["turn_results"][:2]
    assert looked_up.submission.source_response_id == first.response.response_id
    assert (
        recovered.submission.source_turn_id == looked_up.submission.presentation_turn_id
    )
    assert recovered.submission.branch == branch
    assert follow_ups == [recovered.submission.input.user_message]
    assert [row.runtime.usage.tavily_searches for row in run.observations] == [
        0,
        0,
        0,
    ]
    [body] = bodies
    [call] = looked_up.runtime.tools
    if query == "Medusa":
        assert body == "No web search results found."
        assert "web:medusa" not in call.evidence_ids
        assert follow_ups[0].startswith("The answer didn’t come through. Did you find")
    else:
        assert f"URL: {source.url}\nContent: {source.excerpt}" in body
        assert call.evidence_ids == ["web:medusa"]
        if fail_delivery:
            assert follow_ups[0].startswith(
                "The answer didn’t come through. Can you use"
            )
    if fail_delivery:
        assert looked_up.runtime.output_modality == "error"
        assert looked_up.admitted_response_evidence is None
    else:
        [actual] = looked_up.response.evidence.sources
        assert actual.source_id == admitted["source_id"]
        assert actual.excerpt is None
        [retained] = looked_up.admitted_response_evidence["sources"]
        assert retained == actual.model_dump(mode="json")

        report_dir = tmp_path / "case-projection"
        write_report([output], report_dir)
        projection = (report_dir / "comparison.json").read_text()
        assert (
            actual.url not in projection
            and looked_up.response.content not in projection
        )
        locators = json.loads(projection)["runs"][0]["rows"]
        [row] = [item for item in locators if item["source_line"] == 2]
        selected = review_saved_case(output, row["locator"])["task_observation"]
        review = selected["private_review"]
        assert selected["submission"]["input"] == looked_up.submission.input.model_dump(
            mode="json"
        )
        history = review["prior_delivered_history"]["value"]["messages"]
        assert [message["content"] for message in history] == [
            first.submission.input.user_message,
            first.response.content,
        ]
        assert (
            review["rendered_responses"]["value"][0]["response_id"]
            == looked_up.response.response_id
        )
        assert review["admitted_evidence"]["value"][looked_up.response.response_id][
            "sources"
        ] == [retained]
        assert (
            selected["runtime"]["tools"][0]["bounded_evidence"][0]["evidence_id"]
            == "web:medusa"
        )
