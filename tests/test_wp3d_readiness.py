"""Guarded, deterministic application and saved-judge fixtures for WP3D."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from math import sqrt
from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from llama_index.core.graph_stores.types import ChunkNode, EntityNode, Relation
from llama_index.core.indices.property_graph.retriever import PGRetriever
from llama_index.core.vector_stores.simple import (
    SimpleVectorStore,
    SimpleVectorStoreData,
)
from llama_index.core.vector_stores.types import VectorStoreQueryResult

from backend.configs.chat_limits import ChatLimitsSettings
from backend.configs.enums import ModelRoleType
from backend.configs.search import KnowledgeGraphSearchSettings
from backend.evaluation.application_delivery import (
    prepared_application_controls,
    run_reflex_task_benchmark,
)
from backend.evaluation.evaluation_reporting import TASK_RUN_CHECKPOINT, content_sha256
from backend.evaluation.private_review import ApplicationReview
from backend.evaluation.request_guard import EvaluationGuard
from backend.evaluation.runtime_evaluation import (
    RuntimeExpectations,
    RuntimeScenario,
    ScenarioInput,
)
from backend.evaluation.saved_run_report import review_saved_case, write_report
from backend.evaluation.task_benchmark import run_task_benchmark
from backend.knowledge_graph.indexer import KnowledgeGraphIndexer
from backend.utils.chat_limits import (
    CONTEXT_TRUNCATION_MARKER,
    ChatLimitService,
    bind_evaluation_budget,
)
from backend.workflows.agents import retrieval_diagnostics as diagnostics
from backend.workflows.agents.factory import AgentsFactory
from backend.workflows.agents.schemas import State
from backend.workflows.agents.tools import get_subgraphs_to_visualize
from backend.workflows.agents.visualizer_retrieval import VisualizerRetrievalPipeline
from backend.workflows.learner import LearnerWorkflow
from backend.workflows.learner_reflex import ReflexLearnerWorkflow
from scripts import evaluate_runtime_workflow as judge_cli
from tests.test_application_delivery import fixture_setup
from tests.test_visualizer_retrieval import (
    FakeGraphNode,
    FakeGraphStore,
    FakeRelation,
    FakeTextNode,
    FakeVectorStore,
    make_indexer,
    make_source_metadata,
)

CASE = "local-explanation.t1"
ANSWER = "Self-attention uses other tokens. Position represents token order."
MIXED = "Flax and Transformer are separate topics. " * 180
MULTILINGUAL = "Transformer " + "Ж" * 7_000
SOURCE_ID = "note:chunk_fixture"
QUERIES = ["Transformer", "Transformer position", "Transformer tokens"]


def quota():
    return {
        "observed_at": datetime.now(UTC).isoformat(),
        "provider": "openrouter",
        "model": "fixture/model",
        "remaining_requests": 4,
        "demo_reserve": 1,
        "daily_batch_limit": 3,
    }


def collect(
    root,
    *,
    capture=None,
    generated=False,
    repeated=True,
    approved=True,
    mixed=MIXED,
    case=CASE,
):
    root.mkdir(mode=0o700)
    storage = root / "storage"
    storage.mkdir()
    (storage / "index_manifest.json").write_text("{}")
    calls = []
    selected = []
    chunk = ChunkNode(text=mixed, id_="chunk_fixture")
    concept = EntityNode(name="Transformer")
    relation = Relation(
        label="MENTIONS",
        source_id=chunk.id,
        target_id=concept.id,
        properties={
            "evidence_chunk_ids": [chunk.id],
            "postprocess_relation_id": "rel_fixture",
        },
    )

    class RecordingVectorStore(SimpleVectorStore):
        def query(self, query, **kwargs):
            calls.append(
                ("vector", query.query_embedding, query.similarity_top_k, query.filters)
            )
            result = super().query(query, **kwargs)
            assert result.nodes is None
            return result

    vector = RecordingVectorStore(
        data=SimpleVectorStoreData(
            embedding_dict={
                identifier: [similarity, sqrt(1 - similarity**2)]
                for identifier, similarity in (
                    ("missing_graph_id", 0.98),
                    (chunk.id, 0.72),
                    (concept.id, 0.4),
                )
            },
            metadata_dict={
                chunk.id: {
                    "docstore_node_kind": "postprocessed_embedding_passage",
                    "parent_chunk_id": "chunk_parent",
                }
            },
        )
    )

    async def aget(*, ids):
        calls.append(("graph_get", list(ids)))
        return [value for value in (chunk, concept) if value.id in ids]

    async def aget_rel_map(nodes, **options):
        calls.append(("graph_expand", [node.id for node in nodes], options))
        return [(chunk, relation, concept)]

    async def aget_agg_embedding_from_queries(_queries):
        return [1.0, 0.0]

    indexer = object.__new__(KnowledgeGraphIndexer)
    indexer.index = SimpleNamespace(
        property_graph_store=SimpleNamespace(aget=aget, aget_rel_map=aget_rel_map),
        vector_store=vector,
        as_retriever=lambda sub_retrievers, **_: PGRetriever(sub_retrievers),
    )
    indexer.embedder = SimpleNamespace(
        aget_agg_embedding_from_queries=aget_agg_embedding_from_queries
    )
    indexer.kg_search_settings = KnowledgeGraphSearchSettings(
        _env_file=None,
        analyst_retrieval_mode="legacy_vector_context",
        retriever_params={
            "VectorContextRetriever": {
                "include_text": False,
                "include_properties": True,
                "similarity_top_k": 5,
            }
        },
    )
    indexer.path_settings = SimpleNamespace(local_storage_dir=storage)
    indexer.storage_context = SimpleNamespace(
        docstore=SimpleNamespace(get_document=lambda *_a, **_kw: None)
    )

    limits = ChatLimitService(
        settings=ChatLimitsSettings(
            _env_file=None,
            shared_quotas_enabled=False,
            visitor_cooldown_seconds=0.001,
        )
    )
    setup = fixture_setup().model_copy(
        update={
            "task_ids": [case.split(".")[0]],
            "approved_review_turn_ids": [case] if approved else [],
            **(
                {"capture_retrieval_diagnostics": capture}
                if capture is not None
                else {}
            ),
            "synthetic_application": not generated,
            "comparison_fixture": generated,
        }
    )
    learner = object.__new__(LearnerWorkflow)
    learner.chat_limit_service = limits
    learner.chat_limits_settings = limits.settings
    learner.knowledge_graph_indexer = indexer
    learner.models_settings = SimpleNamespace(
        analyst=SimpleNamespace(
            provider="openrouter",
            model_dump=lambda **_: {
                "model_name": "fixture/model",
                "provider": "openrouter",
            },
        )
    )
    user_template = (
        "<ground_truth_context>\n{context}\n</ground_truth_context>\n{input_text}"
    )
    learner.prompts = {
        ModelRoleType.analyst: (
            user_template,
            {"system_instruction": "Answer from the provided evidence."},
        )
    }
    learner.analyst = FakeMessagesListChatModel(responses=[AIMessage(content=ANSWER)])
    learner.tools = {"search_knowledge_base": learner._build_kb_search_tool()}

    def prepare(_limits):
        # Build the same legacy LlamaIndex path after the evaluation observer is bound.
        learner.tools = {"search_knowledge_base": learner._build_kb_search_tool()}

        async def retriever(_state):
            for number in range(2 if repeated else 1):
                results = await learner.call_tools(
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "search_knowledge_base",
                                "id": f"fixture-call-{number}",
                                "args": {
                                    "queries": QUERIES,
                                    "topic_policy": "named",
                                    "required_topics": [["Transformer"]],
                                },
                            }
                        ],
                    )
                )
            message = results["search_knowledge_base"]
            context = json.dumps(
                {"search_knowledge_base": message.content}, ensure_ascii=False
            )
            selected.append(message.content)
            return {"context": context, "context_evidence": message.artifact}

        graph = StateGraph(State)
        graph.add_node("retriever", retriever)
        graph.add_node("analyst", learner.analyst_node)
        graph.add_edge(START, "retriever")
        graph.add_edge("retriever", "analyst")
        graph.add_edge("analyst", END)
        wrapper = ReflexLearnerWorkflow()
        wrapper._workflow = learner
        wrapper._graph = graph.compile()
        wrapper._evaluation_guard = guard
        wrapper._web_fixture_sha256 = "a" * 64
        return wrapper

    output = root / "run"
    with (
        EvaluationGuard(root / "quota.json", quota=quota(), max_attempts=2) as guard,
        bind_evaluation_budget(guard),
    ):
        if generated:
            controls = prepared_application_controls(
                SimpleNamespace(_workflow=learner, _web_fixture_sha256="a" * 64)
            )
            setup = setup.model_copy(update=controls)
        result = run_reflex_task_benchmark(
            output,
            setup=setup,
            prepare_workflow=prepare,
            limits=limits,
            retrieval_settings=indexer.kg_search_settings,
            get_document=lambda _: None,
            authorized=True,
            private_scratch=root,
        )
    return output, result, selected[0], calls, guard.attempts


def inspect(run, directory, *, source_run=None):
    write_report([run], directory)
    report = json.loads((directory / "comparison.json").read_bytes())
    locator = report["runs"][0]["rows"][0]["locator"]
    return review_saved_case(run, locator, source_run=source_run)


def test_legacy_diagnostics_follow_store_calls_to_the_exact_capped_context(tmp_path):
    off, _, off_context, off_calls, off_attempts = collect(
        tmp_path / "off", capture=False
    )
    on, _, context, calls, attempts = collect(tmp_path / "on", capture=True)
    baseline = inspect(off, tmp_path / "off_report")
    reviewed = inspect(on, tmp_path / "on_report")
    before = baseline["task_observation"]["private_review"]
    after = reviewed["task_observation"]["private_review"]
    assert attempts == off_attempts == 1
    assert calls == off_calls and len(calls) == 18
    assert context == off_context and context.endswith(CONTEXT_TRUNCATION_MARKER)
    assert (
        "[RELATION]" in context and "MENTIONS" in context and MIXED.strip() in context
    )
    assert before["retrieval_diagnostics"] == {"availability": "disabled"}
    diagnostics = after["retrieval_diagnostics"]["value"]
    assert diagnostics["storage_snapshot"]
    events = diagnostics["events"]
    hits = [event for event in events if event["stage"] == "vector_response"]
    assert len({event["invocation"] for event in hits}) == 2
    assert [event["query_ordinal"] for event in hits] == [1, 2, 3] * 2
    first_hits = hits[0]["result"]["value"]["hits"]
    assert first_hits[1]["raw_similarity"]["value"] == pytest.approx(0.72)
    assert first_hits[1]["original_rank"] == 2
    assert first_hits[1]["record_type"]["value"] == "postprocessed_embedding_passage"
    assert first_hits[1]["parent_chunk_id"] == "chunk_parent"
    assert first_hits[0]["record_type"]["availability"] == "unavailable"
    resolutions = [
        e["result"]["value"] for e in events if e["stage"] == "graph_resolution"
    ]
    assert resolutions[0]["missing_ids"] == ["missing_graph_id"]
    edges = [e["result"]["value"] for e in events if e["stage"] == "graph_edges"]
    assert edges[0]["per_seed_traversal"] == "unavailable"
    assert edges[0]["edges"][0]["source_chunk_ids"] == ["chunk_fixture"]
    assert edges[0]["edges"][0]["relation_id"] == "rel_fixture"
    assert edges[0]["edges"][0]["predicate"] == "MENTIONS"
    rendering = next(
        e["result"]["value"] for e in events if e["stage"] == "legacy_format_candidate"
    )
    assert rendering["render_rank"] == 1 and rendering[
        "expanded_score"
    ] == pytest.approx(0.72)
    cap = next(e for e in events if e["stage"] == "context_cap")
    assert (
        cap["result"]["value"]["final_context_sha256"]
        == sha256(context.encode()).hexdigest()
    )
    assert cap["result"]["value"]["before_chars"] > 20_000
    assert cap["invocation"] in {
        e["invocation"] for e in after["events"] if e["kind"] == "on_tool_end"
    }

    def inputs(review):
        return [
            e["application_payload"]
            for e in review["events"]
            if e["kind"] == "on_chat_model_start"
        ]

    assert inputs(before) == inputs(after)
    assert (
        reviewed["execution"]["final_response"]
        == baseline["execution"]["final_response"]
        == ANSWER
    )
    assert reviewed["case_result"]["checks"] == baseline["case_result"]["checks"]
    assert (
        reviewed["execution"]["worker_sequence"]
        == baseline["execution"]["worker_sequence"]
    )
    assert (
        "missing_graph_id"
        not in (tmp_path / "on_report" / "comparison.json").read_text()
    )


def test_registered_generated_text_declares_verified_saved_model_input(tmp_path):
    run, _, context, _, _ = collect(
        tmp_path / "generated", capture=False, generated=True, repeated=False
    )
    reviewed = inspect(run, tmp_path / "generated_report")
    observation = reviewed["task_observation"]
    assert reviewed["provenance"]["comparison_fixture"] is True
    assert observation["population"] == "generated_response"
    sources = observation["admitted_response_evidence"]["sources"]
    assert sources and all(not item["excerpt"] for item in sources)
    reference = reviewed["execution"]["provenance"]["application_judge_evidence"]
    assert reference["availability"] == "verified"
    exact = json.dumps({"search_knowledge_base": context}, ensure_ascii=False)
    assert reference["context_sha256"] == sha256(exact.encode()).hexdigest()
    assert reference["source_ids"] == [SOURCE_ID]


@pytest.mark.parametrize(
    "capture,approved,enabled",
    [
        (None, True, True),
        (True, True, True),
        (False, True, False),
        (None, False, False),
    ],
)
def test_generated_manifest_records_effective_capture_mode(
    tmp_path, capture, approved, enabled
):
    run, _, _, _, _ = collect(
        tmp_path / "capture",
        capture=capture,
        approved=approved,
        generated=True,
        repeated=False,
    )
    manifest = json.loads((run / "manifest.json").read_bytes())
    assert manifest["retrieval_diagnostics"] == {
        "mode": "enabled" if enabled else "disabled",
        "turn_ids": [CASE] if enabled else [],
    }
    saved = inspect(run, tmp_path / "report")
    review = saved["task_observation"].get("private_review")
    if approved:
        assert review["retrieval_diagnostics"]["availability"] == (
            "captured" if enabled else "disabled"
        )
        assert (
            saved["execution"]["provenance"]["application_judge_evidence"][
                "availability"
            ]
            == "verified"
        )
    else:
        assert review is None


def test_response_binding_capture_failure_preserves_guarded_delivery(
    tmp_path, monkeypatch
):
    def fail_capture(*_args):
        raise RuntimeError("binding fixture failure")

    monkeypatch.setattr(ApplicationReview, "retain_response_binding", fail_capture)
    run, _, _, _, attempts = collect(
        tmp_path / "generated", capture=False, generated=True, repeated=False
    )
    saved = inspect(run, tmp_path / "report")
    assert attempts == 1
    assert saved["execution"]["trace_status"] == "success"
    assert saved["execution"]["final_response"] == ANSWER
    assert saved["execution"]["provenance"]["application_judge_evidence"] == {
        "availability": "unavailable",
        "reason": "response_binding_capture_failed",
    }


def test_capture_failure_does_not_interrupt_the_guarded_turn(tmp_path, monkeypatch):
    def invalid_score(_):
        raise RuntimeError("synthetic diagnostic projection failure")

    monkeypatch.setattr(diagnostics, "_number", invalid_score)
    run, _, context, store_calls, attempts = collect(
        tmp_path / "failed_capture", capture=True, repeated=False
    )
    saved = inspect(run, tmp_path / "failed_capture_report")
    assert attempts == 1 and len(store_calls) == 9
    assert context.endswith(CONTEXT_TRUNCATION_MARKER)
    assert saved["execution"]["final_response"] == ANSWER
    events = saved["task_observation"]["private_review"]["retrieval_diagnostics"][
        "value"
    ]["events"]
    assert any(
        event["stage"] == "vector_response"
        and event["result"] == {"availability": "capture_failed"}
        for event in events
    )


def test_diagnostics_share_the_private_review_budget_and_privacy(monkeypatch):
    monkeypatch.setenv("FIXTURE_SECRET", "sensitive_fixture_marker")
    review = ApplicationReview()
    with (
        diagnostics.capture_retrieval_review(review.observe_retrieval),
        diagnostics.retrieval_tool("search_knowledge_base"),
        diagnostics.retrieval_query(1, "fixture"),
    ):
        diagnostics.vector_response(
            VectorStoreQueryResult(ids=["untyped-id", None], similarities=None),
            component="fixture",
            backend="fixture",
        )
        diagnostics.vector_response(
            VectorStoreQueryResult(ids=[], similarities=[]),
            component="fixture",
            backend="fixture",
        )
        diagnostics.observe_retrieval("sensitive", lambda: ["sensitive_fixture_marker"])
        diagnostics.observe_retrieval("oversized", lambda: "x" * 50_000)
    review.finish_retrieval(enabled=True, snapshot="synthetic")
    events = review.data["retrieval_diagnostics"]["value"]["events"]
    first, second = [
        event["result"]["value"]
        for event in events
        if event["stage"] == "vector_response"
    ]
    assert first["hits"][0]["raw_similarity"]["availability"] == "unavailable"
    assert first["hits"][0]["text_locator"]["value"]["id"] == "untyped-id"
    assert first["hits"][1]["text_locator"]["availability"] == "unavailable"
    assert second["hits"] == [] and second["availability"] == "captured"
    assert events[-2]["result"] == {"availability": "omitted_sensitive"}
    assert events[-1]["result"] == {"availability": "omitted_size_limit"}
    assert "sensitive_fixture_marker" not in json.dumps(review.data)

    review.bytes_left = 64
    assert review.field("retained-model-input")["availability"] == "captured"
    review.finish_retrieval(enabled=True, snapshot="synthetic")
    assert review.data["retrieval_diagnostics"] == {
        "availability": "omitted_size_limit"
    }


def test_graph_diagnostics_keep_predicate_separate_from_stable_identity():
    source, target = EntityNode(name="source"), EntityNode(name="target")
    properties = [
        {"postprocess_relation_id": "rel_prepared", "relation_id": "rel_fallback"},
        {},
    ]
    triplets = [
        (
            source,
            Relation(
                label="IS_A", source_id=source.id, target_id=target.id, properties=props
            ),
            target,
        )
        for props in properties
    ]
    review = ApplicationReview()
    with (
        diagnostics.capture_retrieval_review(review.observe_retrieval),
        diagnostics.retrieval_tool("search_knowledge_base"),
    ):
        diagnostics.graph_edges(
            [source], triplets, component="legacy", operation="relation_map"
        )
    review.finish_retrieval(enabled=True, snapshot="synthetic")
    [event] = review.data["retrieval_diagnostics"]["value"]["events"]
    edges = event["result"]["value"]["edges"]
    assert [edge["predicate"] for edge in edges] == ["IS_A", "IS_A"]
    assert [edge["relation_id"] for edge in edges] == ["rel_prepared", None]
    assert [edge["derived_seed_endpoint_ids"] for edge in edges] == [
        ["source"],
        ["source"],
    ]


def test_optimized_visualizer_records_returned_edges_and_source_resolution():
    left = FakeGraphNode(
        "concept_transformer", "Transformer", source_chunk_ids=["chunk_fixture"]
    )
    right = FakeGraphNode(
        "concept_attention", "Attention", source_chunk_ids=["chunk_fixture"]
    )
    relation = FakeRelation(
        "USES", {"relation_id": "rel_fixture", "evidence_chunk_ids": ["chunk_fixture"]}
    )
    vector = FakeVectorStore(
        ids_by_kind={"postprocessed_embedding_passage": ["passage_fixture"]}
    )
    docs = {
        "chunk_fixture": FakeTextNode(
            "chunk_fixture",
            "Transformer uses attention.",
            make_source_metadata(),
        ),
        "passage_fixture": FakeTextNode(
            "passage_fixture",
            "Transformer uses attention.",
            make_source_metadata(
                docstore_node_kind="postprocessed_embedding_passage",
                parent_chunk_id="chunk_fixture",
            ),
        ),
    }
    pipeline = VisualizerRetrievalPipeline(
        make_indexer(
            vector, FakeGraphStore([left, right], [(left, relation, right)]), docs
        )
    )
    tool = get_subgraphs_to_visualize(visualizer_pipeline=pipeline, structured=True)
    review = ApplicationReview()
    with (
        diagnostics.capture_retrieval_review(review.observe_retrieval),
        diagnostics.retrieval_tool(tool.name) as config,
    ):
        result = tool.invoke({"queries": ["Transformer"]}, config=config)
    review.finish_retrieval(enabled=True, snapshot="synthetic")
    events = review.data["retrieval_diagnostics"]["value"]["events"]
    assert len(vector.queries) == 1
    assert (
        next(e for e in events if e["stage"] == "vector_response")["query_ordinal"] == 1
    )
    resolved = next(
        e["result"]["value"] for e in events if e["stage"] == "visualizer_source_hit"
    )
    assert (
        resolved["id"] == "passage_fixture"
        and resolved["parent_chunk_id"] == "chunk_fixture"
    )
    edge = next(e for e in result["graph"]["edges"] if e["predicate"] == "USES")
    delivered = next(
        e["result"]["value"] for e in events if e["stage"] == "visualizer_tool_graph"
    )
    assert delivered["edge_sources"][edge["id"]] == [SOURCE_ID]
    assert any(e["stage"] == "graph_edges" and e["query_ordinal"] == 1 for e in events)


def judge_args(
    root, run, *, budget=25_000, declared=True, stock=True, case=CASE, named=False
):
    scenario_path = root / "scenarios.json"
    if not stock:
        scene = RuntimeScenario(
            id=case,
            version=1,
            description="Synthetic relationship-only delivery",
            review_status="reviewed",
            input=ScenarioInput(user_message="Scenario placeholder"),
            expectations=RuntimeExpectations(judge_dimensions=["claim_faithfulness"]),
        )
        scenario_path.write_text(json.dumps([scene.model_dump(mode="json")]))
    setup_path = root / "judge_setup.json"
    manifest_path = run / "manifest.json"
    setup_path.write_text(
        json.dumps(
            {
                "plan_sha256": "a" * 64,
                "source_manifest_sha256": (
                    sha256(manifest_path.read_bytes()).hexdigest()
                    if manifest_path.exists()
                    else "b" * 64
                ),
                "human_labels_sha256": "c" * 64,
                "application_context_max_bytes": budget,
            }
        )
    )
    return judge_cli.parse_args(
        [
            "judge",
            *(
                ["--source-run", run.name, "--evaluation-root", str(root)]
                if named
                else ["--records", str(run / "runtime_records.jsonl")]
            ),
            "--case-id",
            case,
            "--dimension",
            "claim_faithfulness",
            *([] if stock else ["--scenarios", str(scenario_path)]),
            "--output-dir",
            str(root / "judge"),
            "--private-scratch",
            str(root),
            "--judge-provider",
            "openrouter",
            "--judge-model",
            "fixture/model",
            "--confirm-provider-calls",
            *(["--comparison-setup", str(setup_path)] if declared else []),
        ]
    )


@pytest.mark.parametrize(
    "mixed,budget", [(MIXED, 25_000), (MULTILINGUAL, 55_000)], ids=["ascii", "cyrillic"]
)
def test_saved_judge_invokes_mock_with_complete_private_context_and_resolves_verdict(
    tmp_path,
    monkeypatch,
    mixed,
    budget,
):
    run, _, context, _, attempts = collect(
        tmp_path / "runs", capture=False, generated=True, repeated=False, mixed=mixed
    )
    args = judge_args(tmp_path, run, budget=budget, named=True)
    received = []

    class Judge:
        def with_structured_output(self, _schema, **_settings):
            return self

        def invoke(self, messages):
            payload = json.loads(messages[-1].content)
            received.append(payload)
            return {
                "parsed": {
                    "claims": [
                        {
                            "claim": "A fixture claim.",
                            "verdict": "supported",
                            "evidence_ids": [payload["evidence"][0]["evidence_id"]],
                        }
                    ]
                }
            }

    monkeypatch.setattr(AgentsFactory, "get_llm_by_role", lambda _settings: Judge())
    judge_guard = EvaluationGuard(
        tmp_path / "judge_quota.json", quota=quota(), max_attempts=1
    )
    monkeypatch.setattr(judge_cli, "_evaluation_session", lambda _args: judge_guard)
    assert judge_cli.run_judge(args) == 0
    assert judge_guard.attempts == attempts == 1
    assert args.output_dir.stat().st_mode & 0o777 == 0o700
    reviewed = inspect(args.output_dir, tmp_path / "judge_report", source_run=run)
    original = inspect(run, tmp_path / "original_report")
    assert reviewed["task_observation"] == original["task_observation"]
    [payload] = received
    assert (
        payload["request"]
        == original["task_observation"]["submission"]["input"]["user_message"]
    )
    assert payload["response"] == ANSWER
    [evidence] = payload["evidence"]
    assert evidence["excerpt"] == json.dumps(
        {"search_knowledge_base": context}, ensure_ascii=False
    )
    assert len(evidence["excerpt"]) > 20_000
    if mixed == MULTILINGUAL:
        assert len(evidence["excerpt"].encode()) > 25_000
    assert evidence["source_ids"] == [SOURCE_ID]
    verdict = reviewed["judgments"]["claim_faithfulness"]
    assert verdict["status"] == "success"
    assert verdict["judge_evidence_sha256"] == content_sha256(evidence)
    assert reviewed["provenance"]["comparison_fixture"] is True
    assert not (args.output_dir / "task_observations.json").exists()
    report = json.loads((tmp_path / "judge_report" / "comparison.json").read_bytes())
    [row] = report["runs"][0]["rows"]
    assert row["metrics"]["claim_faithfulness"]["source_bound"] is True
    with pytest.raises(ValueError, match="select the original"):
        review_saved_case(args.output_dir, row["locator"])
    with pytest.raises(ValueError, match="source manifest is unavailable"):
        review_saved_case(
            args.output_dir, row["locator"], source_run=tmp_path / "missing"
        )
    other, *_ = collect(
        tmp_path / "other", capture=False, generated=True, repeated=False
    )
    with pytest.raises(ValueError, match="matching registered run"):
        review_saved_case(args.output_dir, row["locator"], source_run=other)
    assert (
        "Flax and Transformer"
        not in (tmp_path / "judge_report" / "comparison.json").read_text()
    )


@pytest.mark.parametrize(
    "mode", ["explicit", "default", "symlink", "permissive_scratch"]
)
def test_private_judge_rejects_trackable_outputs_before_dispatch(
    tmp_path, monkeypatch, mode
):
    run, _, _, _, _ = collect(
        tmp_path / "generated", capture=False, generated=True, repeated=False
    )
    trackable = judge_cli.ROOT / "docs" / "private-judge-fixture"
    args = judge_args(tmp_path, run)
    if mode == "default":
        args.output_dir, args.evaluation_root = None, trackable
    elif mode == "symlink":
        link = tmp_path / "external-link"
        link.symlink_to(trackable, target_is_directory=True)
        args.output_dir = link / "judge"
    elif mode == "permissive_scratch":
        scratch = tmp_path / "permissive"
        scratch.mkdir(mode=0o755)
        args.private_scratch = scratch
        args.output_dir = scratch / "judge"
    else:
        args.output_dir = trackable / "judge"
    monkeypatch.setattr(
        judge_cli, "_evaluation_session", lambda _: pytest.fail("budget entered")
    )
    monkeypatch.setattr(
        AgentsFactory, "get_llm_by_role", lambda _: pytest.fail("judge constructed")
    )
    with pytest.raises(ValueError, match="approved private scratch"):
        judge_cli.run_judge(args)
    assert not trackable.exists()


@pytest.mark.parametrize("stock", [True, False], ids=["stock", "scenario_override"])
def test_stock_judge_uses_saved_contract_to_reject_a_turn_without_dimensions(
    tmp_path, monkeypatch, stock
):
    case = "scope-refusal.t1"
    run, _, _, _, _ = collect(
        tmp_path / "generated", capture=False, generated=True, repeated=False, case=case
    )
    args = judge_args(tmp_path, run, stock=stock, case=case)
    monkeypatch.setattr(
        judge_cli, "_evaluation_session", lambda _: pytest.fail("budget entered")
    )
    with pytest.raises(
        ValueError, match=f"does not opt into requested judge dimension: {case}"
    ):
        judge_cli.run_judge(args)


@pytest.mark.parametrize("capture_fits", [True, False])
def test_multilingual_preflight_distinguishes_budget_from_capture_limit(
    tmp_path, monkeypatch, capture_fits
):
    mixed = MULTILINGUAL if capture_fits else "Transformer " + "漢" * 7_000
    run, _, context, _, _ = collect(
        tmp_path / "generated",
        capture=False,
        generated=True,
        repeated=False,
        mixed=mixed,
    )
    saved = inspect(run, tmp_path / "report")
    reference = saved["execution"]["provenance"]["application_judge_evidence"]
    if capture_fits:
        size = len(
            json.dumps({"search_knowledge_base": context}, ensure_ascii=False).encode()
        )
        assert size > 25_000 and reference["context_bytes"] == size
        message = rf"{size} bytes.*25.?000 bytes"
    else:
        assert reference == {
            "availability": "unavailable",
            "reason": "private_capture_size_limit",
        }
        message = "private capture size limit"
    args = judge_args(tmp_path, run)
    monkeypatch.setattr(
        judge_cli, "_evaluation_session", lambda _: pytest.fail("budget entered")
    )
    with pytest.raises(ValueError, match=message):
        judge_cli.run_judge(args)


def rewrite_observation(run, change):
    observations_path = run / "task_observations.json"
    bundle = json.loads(observations_path.read_bytes())
    [observation] = bundle["observations"]
    change(observation)
    observations_path.write_text(json.dumps(bundle))
    records_path = run / "runtime_records.jsonl"
    record = json.loads(records_path.read_bytes())
    record["provenance"]["task_observation_sha256"] = content_sha256(observation)
    records_path.write_text(json.dumps(record) + "\n")
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    for path in (observations_path, records_path):
        manifest["artifact_sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    "defect",
    [
        "wrong_invocation",
        "wrong_turn",
        "wrong_response",
        "preview_only",
        "missing_capture",
        "ambiguous_tool",
        "out_of_budget",
        "no_approval",
        "no_declared_approval",
        "unregistered",
        "tampered",
        "fault_injection",
        "scripted",
        "interrupted",
    ],
)
def test_ineligible_application_judge_evidence_is_rejected_before_dispatch(
    tmp_path,
    monkeypatch,
    defect,
):
    def unexpected(*_args):
        pytest.fail("ineligible evidence reached judge construction or budget")

    monkeypatch.setattr(AgentsFactory, "get_llm_by_role", unexpected)
    monkeypatch.setattr(judge_cli, "_evaluation_session", unexpected)
    if defect == "scripted":
        run = tmp_path / "scripted"
        run_task_benchmark(run)
        observations = json.loads((run / "task_observations.json").read_bytes())[
            "observations"
        ]
        scripted = next(
            item["runtime"]
            for item in observations
            if item["submission"]["turn_id"] == CASE
        )
        (run / "runtime_records.jsonl").write_text(json.dumps(scripted) + "\n")
    elif defect == "interrupted":
        private = tmp_path / "runs"
        private.mkdir(mode=0o700)
        run = private / "interrupted"
        setup = fixture_setup().model_copy(
            update={
                "task_ids": ["local-explanation"],
                "approved_review_turn_ids": [CASE],
            }
        )

        def interrupt(*_args):
            raise KeyboardInterrupt

        with (
            EvaluationGuard(
                private / "quota.json", quota=quota(), max_attempts=1
            ) as guard,
            bind_evaluation_budget(guard),
            pytest.raises(KeyboardInterrupt),
        ):
            run_task_benchmark(
                run, generated_setup=setup, execute=interrupt, private_scratch=private
            )
        checkpoint = json.loads((run / TASK_RUN_CHECKPOINT).read_bytes())
        assert (
            checkpoint["status"] == "interrupted"
            and checkpoint["in_flight"]["turn_id"] == CASE
        )
    else:
        run, _, _, _, _ = collect(
            tmp_path / "candidate",
            capture=False,
            generated=defect != "fault_injection",
            repeated=defect == "ambiguous_tool",
            approved=defect != "no_approval",
        )

    if defect in {
        "wrong_invocation",
        "wrong_turn",
        "wrong_response",
        "preview_only",
        "missing_capture",
    }:

        def change(observation):
            review = observation["private_review"]
            if defect == "wrong_turn":
                review["submission"]["value"]["presentation_turn_id"] = "different-turn"
            elif defect == "wrong_response":
                binding = next(iter(review["response_bindings"].values()))
                binding["value"]["answer_sha256"] = "d" * 64
            elif defect == "wrong_invocation":
                for event in review["events"]:
                    if event["kind"] == "on_chat_model_start":
                        event["invocation"] = "unrelated-invocation"
            elif defect == "preview_only":
                for event in review["events"]:
                    if event["kind"] == "on_chat_model_start":
                        event["application_payload"]["value"]["messages"][0][-1][
                            "content"
                        ] = "A UI preview"
            else:
                observation.pop("private_review")

        rewrite_observation(run, change)

    if defect == "unregistered":
        (run / "manifest.json").unlink()
    elif defect == "tampered":
        with (run / "task_observations.json").open("ab") as handle:
            handle.write(b"\n")
    args = judge_args(
        tmp_path,
        run,
        budget=1_000 if defect == "out_of_budget" else 25_000,
        declared=defect != "no_declared_approval",
        stock=defect != "scripted",
    )
    if defect == "interrupted":
        args.records = None
        args.source_run = run.name
        args.evaluation_root = tmp_path
    expected = {
        "ambiguous_tool": "verified Analyst evidence is unavailable",
        "out_of_budget": "exceeds the approved context budget",
        "no_approval": "verified Analyst evidence is unavailable",
        "no_declared_approval": "requires a declared judge setup",
        "unregistered": "source manifest is unavailable",
        "tampered": "does not match its registered artifacts",
        "fault_injection": "verified Analyst evidence is unavailable",
        "scripted": "exact admitted evidence is unverified",
        "interrupted": "runtime source run is incomplete",
    }.get(defect, "does not match the registered delivery")
    with pytest.raises(ValueError, match=expected):
        judge_cli.run_judge(args)
    assert not args.output_dir.exists()
