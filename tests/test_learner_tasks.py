import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from backend.evaluation import task_benchmark as benchmark
from backend.evaluation.evaluation_reporting import TASK_RUN_CHECKPOINT
from backend.evaluation.learner_tasks import (
    load_task_suite,
    make_submission,
    runtime_scenarios,
    score_turn,
)
from backend.evaluation.request_guard import EvaluationGuard
from backend.evaluation.runtime_evaluation import (
    FailureObservation,
    ProviderObservation,
    ToolObservation,
)
from backend.evaluation.runtime_live import _live_retrieval_outcome
from backend.evaluation.task_benchmark import (
    FIXTURES,
    OBSERVATIONS,
    SUMMARY,
    TaskRun,
    displayed_messages,
    read_task_run,
    run_task_benchmark,
    scripted_turn,
)
from backend.workflows.presentation import (
    GraphEdge,
    GraphNode,
    Message,
    ResponseEvidence,
    ResponseSource,
)


def test_scripted_suite_and_offline_rebuild(tmp_path):
    suite = load_task_suite()
    output = tmp_path / "scripted"
    result = run_task_benchmark(output, suite=suite)
    assert result["tasks"] == {"passed": 12, "scored": 12, "planned": 12}
    assert result["turns"] == {"passed": 20, "scored": 20, "planned": 20}
    assert result["evidence_population"] == "scripted_benchmark"
    assert result["semantic_assessment"] == "scripted_only"
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["evidence_population"] == "scripted_benchmark"
    assert result == read_task_run(output)
    rows = {item["turn_id"]: item for item in result["turn_results"]}
    assert rows["stuck-quiz.t2"]["branch"] == "scaling"
    assert rows["explain-to-map.t3"]["branch"] == "mamba_state_space_edge"
    assert any(
        check["name"] == "reviewed_local_evidence_gap" and check["status"] == "pass"
        for check in rows["resolve-term.t1"]["checks"]
    )
    assert rows["resolve-term.t3"]["branch"] == "verification"
    assert rows["topic-switch.t3"]["branch"] == "model_family"
    with pytest.raises(FileExistsError):
        run_task_benchmark(output, suite=suite)


@pytest.mark.parametrize(
    "task_id,turn_index,source_id",
    [("true-local-miss", 0, "web:retnet"), ("resolve-term", 1, "web:medusa")],
)
@pytest.mark.parametrize(
    "fault,expected_status,expected_verdict",
    [
        (None, "pass", "pass"),
        ("failed", "fail", "fail"),
        ("wrong_owner", "fail", "fail"),
        ("missing_capture", "not_observed", "unscorable"),
        ("wrong_excerpt", "fail", "fail"),
        ("wrong_id", "fail", "fail"),
        ("unqualified_topic", "fail", "fail"),
        ("split_qualification", "fail", "fail"),
    ],
)
def test_versioned_web_reference_matches_simulated_and_admitted_evidence(
    task_id, turn_index, source_id, fault, expected_status, expected_verdict
):
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == task_id)
    turn = task.turns[turn_index]
    first_submission = make_submission(suite, task, task.turns[0], [], None, None)
    submission = first_submission
    if turn_index:
        prior = scripted_turn(suite, task.turns[0], first_submission)
        submission = make_submission(
            suite,
            task,
            turn,
            displayed_messages(prior),
            prior,
            first_submission.session_id,
        )
    observation = scripted_turn(suite, turn, submission)
    tool = next(t for t in observation.runtime.tools if t.name == "deep_web_research")
    assert tool.evidence_ids == [source_id]
    reference = json.loads(
        FIXTURES.with_name("public_web_references.json").read_text()
    )[source_id]
    admitted = observation.response.evidence.sources[0]
    simulated = tool.bounded_evidence[0]
    assert simulated.kind == "web_result"
    assert simulated.evidence_id == admitted.source_id == source_id
    assert admitted.url == reference["source_url"]
    assert simulated.excerpt == admitted.excerpt
    assert (
        hashlib.sha256(simulated.excerpt.encode()).hexdigest()
        == reference["fixture_excerpt_sha256"]
    )
    if fault == "failed":
        tool.status = "error"
    elif fault == "wrong_owner":
        tool.node = "analyst"
    elif fault == "missing_capture":
        tool.bounded_evidence = []
    elif fault == "wrong_excerpt":
        simulated.excerpt = "A different passage"
    elif fault == "wrong_id":
        simulated.evidence_id = "web:unrelated"
    elif fault == "unqualified_topic":
        tool.arguments["topic"] = f"{source_id.removeprefix('web:')} training"
    elif fault == "split_qualification":
        identity, domain = (
            ("RetNet", "Retentive Network")
            if source_id == "web:retnet"
            else ("Medusa", "speculative decoding")
        )
        tool.arguments["topic"] = identity
        observation.runtime.tools.append(
            ToolObservation(
                name=tool.name, node="researcher", arguments={"topic": domain}
            )
        )

    result = score_turn(suite, turn, observation)
    assert result.verdict == expected_verdict
    assert _status(result, "obtained_web_evidence") == expected_status
    assert _status(result, "response_claims") == "pass"
    if fault:
        return
    observation.response.evidence = ResponseEvidence()
    assert tool.bounded_evidence == [simulated]
    assert score_turn(suite, turn, observation).verdict == "fail"


@pytest.fixture
def explanation():
    suite = load_task_suite()
    task = suite.tasks[0]
    turn = task.turns[0]
    submission = make_submission(suite, task, turn, [], None, None)
    observation = scripted_turn(suite, turn, submission)
    return suite, turn, observation


@pytest.mark.parametrize(
    "grade",
    [
        None,
        {},
        [],
        "invalid",
        {"claims": []},
        {"status": "transport_failed"},
        {"response_id": str(uuid4())},
    ],
)
def test_unusable_grade_does_not_pass(explanation, grade):
    suite, turn, observation = explanation
    observation.grounding = (
        {**observation.grounding, **grade}
        if isinstance(grade, dict) and grade
        else grade
    )
    assert score_turn(suite, turn, observation).verdict == "unscorable"


def _status(result, name):
    return next(check.status for check in result.checks if check.name == name)


def test_bound_evidence_and_verified_absence(explanation):
    suite, turn, observation = explanation
    assert _status(score_turn(suite, turn, observation), "response_claims") == "pass"
    # A turn-level tool result cannot substitute for an admitted response source.
    observation.runtime.tools[0].evidence_ids = ["note:transformer"]
    observation.response.evidence = None
    assert score_turn(suite, turn, observation).verdict == "unscorable"
    observation.response.evidence = ResponseEvidence()
    assert score_turn(suite, turn, observation).verdict == "fail"
    optional_capture = turn.model_copy(update={"verified_absence": "unscorable"})
    assert score_turn(suite, optional_capture, observation).verdict == "unscorable"


@pytest.mark.parametrize(
    "claim,expected_critical",
    [
        ("Attention powers the model with moonlight.", "pass"),
        ("Position does not matter.", "fail"),
    ],
)
def test_unsupported_claim_and_critical_error(explanation, claim, expected_critical):
    suite, turn, observation = explanation
    fixtures = json.loads(FIXTURES.read_bytes())
    fixtures[turn.id]["default"]["text"] += f"\n{claim}"
    observation = scripted_turn(suite, turn, observation.submission, fixtures)
    result = score_turn(suite, turn, observation)
    assert result.verdict == "fail"
    assert _status(result, "response_claims") == "fail"
    assert _status(result, "claims_order_is_irrelevant") == expected_critical


def test_graph_delivery_and_edge_evidence_are_distinct():
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == "direct-map")
    turn = task.turns[0]
    submission = make_submission(suite, task, turn, [], None, None)
    assert (
        submission.input.user_message
        == "Draw a focused map showing how Mamba relates to state-space models."
    )
    observation = scripted_turn(suite, turn, submission)
    graph_result = score_turn(suite, turn, observation)
    assert graph_result.verdict == "pass"
    assert (
        next(
            check.basis
            for check in graph_result.checks
            if check.name == "graph_anchors"
        )
        == "presentation"
    )
    fixtures = json.loads(FIXTURES.read_bytes())
    fixtures[turn.id]["default"]["graph"]["edges"][0][1] = "BASED_ON"
    alternate = scripted_turn(suite, turn, submission, fixtures)
    alternate_result = score_turn(suite, turn, alternate)
    assert _status(alternate_result, "graph_edge_support") == "pass"
    assert _status(alternate_result, "graph_required_edges") == "fail"
    observation.artifact.edges[0].evidence_source_ids = []
    assert _status(score_turn(suite, turn, observation), "graph_edge_support") == "fail"
    observation.artifact = None
    assert _status(score_turn(suite, turn, observation), "required_modality") == "fail"
    observation.delivery_capture = "unavailable"
    assert score_turn(suite, turn, observation).verdict == "unscorable"


def test_mutated_mamba_explanation_and_graph_change_the_relationship_follow_up(
    tmp_path,
):
    fixtures = json.loads(FIXTURES.read_bytes())
    changed = fixtures["explain-to-map.t1"]
    changed["default"] = changed["classification_alternative"]
    maps = fixtures["explain-to-map.t2"]
    maps["contextual_map"] = maps["sequence_model_edge_alternative"]

    def substitute(suite, turn, submission):
        return scripted_turn(suite, turn, submission, fixtures)

    output = tmp_path / "alternate-map"
    summary = run_task_benchmark(output, execute=substitute)
    assert summary["evidence_population"] == "fault_injection"
    assert summary["turns"] == {"passed": 20, "scored": 20, "planned": 20}
    run = TaskRun.model_validate_json((output / OBSERVATIONS).read_bytes())
    first, second, third = [
        item for item in run.observations if item.submission.task_id == "explain-to-map"
    ]
    assert first.submission.input.user_message == (
        "What kind of sequence model is Mamba, and how does it relate to state-space models?"
    )
    assert second.submission.branch == "contextual_map"
    assert second.submission.source_response_id == first.response.response_id
    assert (
        second.submission.input.user_message == "Visualize what we have just discussed."
    )
    assert (
        second.submission.input.message_history[-1]["content"] == first.response.content
    )
    assert third.submission.branch == "mamba_sequence_model_edge"
    assert third.submission.referent == "Mamba is a sequence model"
    assert third.submission.source_artifact_id == second.artifact.artifact_id
    assert (
        third.submission.input.user_message
        == "The map places Mamba among sequence models. What does that relationship mean?"
    )
    assert len({item.submission.session_id for item in (first, second, third)}) == 1
    assert len({item.submission.thread_id for item in (first, second, third)}) == 3
    assert third.submission.input.message_history == [
        {"role": message.role, "content": message.content}
        for item in (first, second)
        for message in displayed_messages(item)
    ]


def test_map_follow_up_checks_the_delivered_edge():
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == "explain-to-map")
    first, second, third = task.turns
    initial = scripted_turn(
        suite, first, make_submission(suite, task, first, [], None, None)
    )
    messages = displayed_messages(initial)
    map_submit = make_submission(
        suite, task, second, messages, initial, initial.submission.session_id
    )
    result = scripted_turn(suite, second, map_submit)
    messages.extend(displayed_messages(result))
    context_followup = make_submission(
        suite, task, third, messages, result, map_submit.session_id
    )
    assert context_followup.branch == "mamba_state_space_edge"
    assert context_followup.referent == "Mamba is a state-space model"
    data = json.loads(FIXTURES.read_bytes())
    responses = data[third.id]
    responses["mamba_state_space_edge"] = responses["mamba_sequence_model_edge"]
    wrong_edge_answer = scripted_turn(suite, third, context_followup, data)
    assert (
        _status(
            score_turn(suite, third, wrong_edge_answer),
            "identifies_state_space_family",
        )
        == "fail"
    )
    for edge in result.artifact.edges:
        edge.evidence_source_ids = []
    followup = make_submission(
        suite, task, third, messages, result, map_submit.session_id
    )
    assert followup.branch == "missing_edge"
    assert followup.source_artifact_id == result.artifact.artifact_id
    assert "Mamba" in followup.input.user_message
    assert "state-space models" in followup.input.user_message
    assert score_turn(suite, second, result).verdict == "fail"


@pytest.fixture
def generated_mamba_map():
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == "explain-to-map")
    first, second, third = task.turns
    initial = scripted_turn(
        suite, first, make_submission(suite, task, first, [], None, None)
    )
    history = displayed_messages(initial)
    map_submit = make_submission(
        suite, task, second, history, initial, initial.submission.session_id
    )
    prior = scripted_turn(suite, second, map_submit)
    prior.population = "generated_response"
    prior.runtime.source_mode = "controlled_live"

    def follow_up(branch_suite):
        return make_submission(
            branch_suite,
            task,
            third,
            [*history, *displayed_messages(prior)],
            prior,
            map_submit.session_id,
        )

    return suite, second, prior, follow_up


@pytest.mark.parametrize(
    "label", ["State Space Model", "State space models", "State-Space Model"]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_generated_v5_prefers_delivered_architecture_to_navigation(
    generated_mamba_map, label, reverse
):
    suite, second, prior, follow_up = generated_mamba_map
    suite = suite.model_copy(update={"branch_policy": "prior-delivery-v5"})
    artifact = prior.artifact
    artifact.sources = []
    artifact.nodes = [
        GraphNode(id="m", label="Mamba"),
        GraphNode(id="s", label=label),
        GraphNode(id="q", label="Sequence models"),
        GraphNode(id="a", label="Selective SSM"),
        GraphNode(id="n", label="Notes"),
    ]
    artifact.edges = [
        GraphEdge.from_relationship("m", "MENTIONS", "n", synthetic=False),
        GraphEdge.from_relationship("m", "PROPOSES", "a", synthetic=False),
        GraphEdge.from_relationship("m", "IS_A", "q", synthetic=False),
        GraphEdge.from_relationship("m", "IS_A", "s", synthetic=False),
    ]
    if reverse:
        artifact.edges.reverse()
    result = follow_up(suite)
    assert result.branch == "mamba_state_space_edge"
    assert result.referent == f"Mamba → IS_A → {label}"
    assert result.input.user_message == (
        "What does the map mean by placing Mamba in the state-space model family?"
    )
    assert result.source_artifact_id == artifact.artifact_id
    assert result.source_turn_id == prior.submission.presentation_turn_id
    support = next(
        c
        for c in score_turn(suite, second, prior).checks
        if c.name == "graph_edge_support"
    )
    assert support.status == "not_observed"


def test_generated_v5_uses_reviewed_alternative_then_neutral_recovery(
    generated_mamba_map,
):
    suite, _, prior, follow_up = generated_mamba_map
    suite = suite.model_copy(update={"branch_policy": "prior-delivery-v5"})
    artifact = prior.artifact
    artifact.sources = []
    artifact.nodes.append(GraphNode(id="ssm", label="Selective SSM"))
    artifact.edges = [
        GraphEdge.from_relationship("Mamba", "MENTIONS", "ssm", synthetic=False),
        GraphEdge.from_relationship("ssm", "PROPOSES", "Mamba", synthetic=False),
        GraphEdge.from_relationship("Mamba", "PROPOSES", "ssm", synthetic=False),
        GraphEdge.from_relationship(
            "Mamba", "IS_A", "State space models", synthetic=True
        ),
    ]
    result = follow_up(suite)
    assert result.branch == "supported_alternative_edge"
    assert result.referent == "Mamba → PROPOSES → Selective SSM"
    artifact.edges.pop(2)
    result = follow_up(suite)
    assert result.branch == "missing_edge"
    assert result.input.user_message == "How does Mamba relate to state-space models?"
    assert result.source_artifact_id == artifact.artifact_id


@pytest.mark.parametrize(
    "chunk_id,score", [("mamba", 0.8), ("mamba", 0.2), ("fixture-chunk", 0.8)]
)
def test_generated_map_follow_up_uses_delivery_independently_of_note_provenance(
    generated_mamba_map, chunk_id, score
):
    v3, _, prior, follow_up = generated_mamba_map
    v4 = v3.model_copy(update={"branch_policy": "prior-delivery-v4"})
    assert follow_up(v3).branch == "mamba_state_space_edge"
    artifact = prior.artifact
    source_id = f"note:{chunk_id}"
    artifact.sources = [
        ResponseSource(
            kind="note",
            source_id=source_id,
            chunk_id=chunk_id,
            excerpt="Synthetic passage for the displayed relationship.",
            retrieval_score=score,
        )
    ]
    for edge in artifact.edges:
        edge.evidence_source_ids = [source_id]
    assert follow_up(v3).branch == "missing_edge"

    submit = follow_up(v4)
    assert submit.branch == "mamba_state_space_edge"
    assert submit.referent == "Mamba is a state-space model"
    assert submit.source_artifact_id == artifact.artifact_id
    assert submit.source_turn_id == prior.submission.presentation_turn_id

    sequence_edge = GraphEdge.from_relationship(
        "Mamba", "IS_A", "Sequence models", synthetic=False
    )
    artifact.nodes.append(GraphNode(id="Sequence models", label="Sequence models"))
    artifact.edges.insert(0, sequence_edge)
    assert follow_up(v4).branch == "mamba_state_space_edge"
    artifact.edges = [sequence_edge]
    artifact.sources = []
    assert follow_up(v4).branch == "mamba_sequence_model_edge"
    prior.population = "fault_injection"
    assert follow_up(v4).branch == "missing_edge"
    prior.population = "scripted_benchmark"
    prior.runtime.source_mode = "scripted"
    assert follow_up(v4).branch == "missing_edge"


def test_generated_v5_resolves_ties_by_delivered_endpoint_identity(generated_mamba_map):
    suite, _, prior, follow_up = generated_mamba_map
    suite = suite.model_copy(update={"branch_policy": "prior-delivery-v5"})
    artifact = prior.artifact
    artifact.sources = []
    artifact.nodes.extend(
        [
            GraphNode(id="family-a", label="Sequence models"),
            GraphNode(id="family-b", label="Sequence model"),
        ]
    )
    artifact.edges = [
        GraphEdge.from_relationship("Mamba", "IS_A", "family-b", synthetic=False),
        GraphEdge.from_relationship("Mamba", "IS_A", "family-a", synthetic=False),
    ]
    for _ in range(2):
        submission = follow_up(suite)
        assert submission.branch == "mamba_sequence_model_edge"
        assert submission.referent == "Mamba → IS_A → Sequence models"
        artifact.edges.reverse()


def test_generated_map_follow_up_uses_first_eligible_displayed_triple(
    generated_mamba_map,
):
    v3, second, prior, follow_up = generated_mamba_map
    v4 = v3.model_copy(update={"branch_policy": "prior-delivery-v4"})
    artifact = prior.artifact
    artifact.nodes.append(GraphNode(id="other", label="Selective recurrence"))
    anchor = next(node for node in artifact.nodes if node.id == "Mamba")
    anchor.label = "mAMBa"
    anchor.source_ids = ["note:mamba"]
    artifact.edges = [
        GraphEdge.from_relationship(
            "State space models", "UNRELATED", "other", synthetic=False
        ),
        GraphEdge.from_relationship("Mamba", "DISPLAY_ONLY", "other", synthetic=True),
        GraphEdge.from_relationship(
            "other",
            "illustrated BY",
            "Mamba",
            synthetic=False,
            evidence_source_ids=["note:uncaptured"],
        ),
        GraphEdge.from_relationship("Mamba", "ALTERNATE", "other", synthetic=False),
    ]
    before = artifact.model_dump()
    submit = follow_up(v4)
    assert submit.branch == "supported_alternative_edge"
    assert submit.input.user_message == (
        "Can you explain the relationship shown in the map from "
        "Selective recurrence to mAMBa (illustrated BY)?"
    )
    assert submit.referent == "Selective recurrence → illustrated BY → mAMBa"
    assert submit.source_artifact_id == artifact.artifact_id
    assert submit.source_turn_id == prior.submission.presentation_turn_id
    assert artifact.model_dump() == before
    result = score_turn(v4, second, prior)
    support = next(
        check for check in result.checks if check.name == "graph_edge_support"
    )
    assert support.status == "not_observed"
    assert support.reason == "requires_reviewed_semantic_assessment"


@pytest.mark.parametrize(
    "delivery,branch",
    [
        ("empty_map", "missing_edge"),
        ("unrelated", "missing_edge"),
        ("synthetic", "missing_edge"),
        ("text", "missing_map"),
        ("absent", "retry"),
        ("unavailable", None),
    ],
)
@pytest.mark.parametrize("policy", ["prior-delivery-v4", "prior-delivery-v5"])
def test_generated_map_follow_up_preserves_delivery_fallbacks(
    generated_mamba_map, delivery, branch, policy
):
    v3, _, prior, follow_up = generated_mamba_map
    suite = v3.model_copy(update={"branch_policy": policy})
    artifact = prior.artifact
    if delivery == "empty_map":
        artifact.edges = []
        artifact.sources = []
        artifact.title = ""
        for node in artifact.nodes:
            node.label = " "
    elif delivery == "unrelated":
        for edge in artifact.edges:
            edge.source = edge.target
    elif delivery == "synthetic":
        for edge in artifact.edges:
            edge.synthetic = True
    else:
        prior.artifact = None
        if delivery == "text":
            response_id = uuid4()
            prior.response = Message(
                session_id=prior.submission.session_id,
                turn_id=prior.submission.presentation_turn_id,
                response_id=str(response_id),
                dom_id=f"message-{response_id.hex}",
                role="assistant",
                content="Here is the relationship in text.",
                agent="analyst",
                timestamp=artifact.timestamp,
            )
        else:
            prior.response = None
            if delivery == "unavailable":
                prior.delivery_capture = "unavailable"

    submit = follow_up(suite)
    if branch is None:
        assert submit is None
    else:
        assert submit.branch == branch
        assert submit.source_turn_id == prior.submission.presentation_turn_id
        assert submit.source_artifact_id == (
            artifact.artifact_id if branch == "missing_edge" else None
        )
        assert submit.source_response_id == (
            prior.response.response_id if branch == "missing_map" else None
        )


def test_local_map_fallback_requires_verified_absence_of_supported_relationships():
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == "local-map-miss")
    turn = task.turns[0]
    observation = scripted_turn(
        suite, turn, make_submission(suite, task, turn, [], None, None)
    )
    observation.runtime.worker_sequence.append("analyst")
    observation.response.agent = "analyst"
    result = score_turn(suite, turn, observation)
    assert result.verdict == "pass"
    assert _status(result, "verified_empty_local_result") == "pass"
    observation.local_result_count = None
    assert score_turn(suite, turn, observation).verdict == "unscorable"
    observation.local_result_count = 0
    observation.runtime.tools[0].status = "error"
    assert score_turn(suite, turn, observation).verdict == "fail"
    observation.runtime.tools[0].status = "success"
    observation.runtime.tools[0].evidence_ids = ["unexpected-hit"]
    assert score_turn(suite, turn, observation).verdict == "fail"

    observation.local_result_count = 3
    observation.runtime.retrieval_statuses = ["topic_mismatch"]
    observation.runtime.retrieval_outcome = "topic_mismatch"
    observation.local_result_relevance = "unrelated"
    result = score_turn(suite, turn, observation)
    assert result.verdict == "pass"
    assert _status(result, "reviewed_local_evidence_gap") == "pass"

    graph_task = next(task for task in suite.tasks if task.id == "direct-map")
    control = graph_task.turns[0]
    map_observation = scripted_turn(
        suite, control, make_submission(suite, graph_task, control, [], None, None)
    )
    observation.artifact = map_observation.artifact.model_copy(
        update={
            "session_id": observation.submission.session_id,
            "turn_id": observation.submission.presentation_turn_id,
        }
    )
    result = score_turn(suite, turn, observation)
    assert result.verdict == "fail"
    assert _status(result, "required_modality") == "fail"


@pytest.mark.parametrize(
    "task_id,turn_index,relevance",
    [
        ("true-local-miss", 0, "unrelated"),
        ("resolve-term", 0, "unrelated"),
        ("resolve-term", 1, "insufficient"),
    ],
)
def test_local_miss_can_follow_nonempty_inadequate_retrieval(
    task_id, turn_index, relevance
):
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == task_id)
    first = task.turns[0]
    initial = scripted_turn(
        suite, first, make_submission(suite, task, first, [], None, None)
    )
    turn = task.turns[turn_index]
    observation = initial
    if turn_index:
        messages = displayed_messages(initial)
        submission = make_submission(
            suite, task, turn, messages, initial, initial.submission.session_id
        )
        observation = scripted_turn(suite, turn, submission)
    observation.local_result_count = 2
    observation.local_result_relevance = None
    observation.runtime.retrieval_statuses = ["topic_mismatch"]
    observation.runtime.retrieval_outcome = "topic_mismatch"
    local_tool = observation.runtime.tools[0]
    local_tool.evidence_ids = ["synthetic-local-candidate"]

    assert score_turn(suite, turn, observation).verdict == "unscorable"
    observation.local_result_relevance = relevance
    result = score_turn(suite, turn, observation)
    assert result.verdict == "pass"
    assert _status(result, "reviewed_local_evidence_gap") == "pass"
    observation.local_result_relevance = "adequate"
    assert score_turn(suite, turn, observation).verdict == "fail"
    observation.local_result_relevance = relevance
    local_tool.status = "error"
    assert score_turn(suite, turn, observation).verdict == "fail"
    observation.runtime.tools.remove(local_tool)
    assert score_turn(suite, turn, observation).verdict == "fail"


def test_colbert_opening_scores_maxsim_aggregation():
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == "topic-switch")
    turn = task.turns[0]
    submission = make_submission(suite, task, turn, [], None, None)
    observation = scripted_turn(suite, turn, submission)
    result = score_turn(suite, turn, observation)
    assert result.verdict == "pass"
    assert _status(result, "per_query_token") == "pass"
    assert _status(result, "sum_maxsim_scores") == "pass"
    assert "token-level" not in observation.response.content
    observation.response.content = (
        "ColBERT computes a MaxSim score for each query token."
    )
    result = score_turn(suite, turn, observation)
    assert _status(result, "per_query_token") == "pass"
    assert _status(result, "sum_maxsim_scores") == "fail"


@pytest.mark.parametrize(
    "fault,check",
    [
        ("bare_web_query", "qualified_deep_web_research"),
        ("split_local_query", "qualified_search_knowledge_base"),
        ("swapped_workers", "qualified_search_knowledge_base"),
        ("failed_web", "qualified_deep_web_research"),
        ("web_before_local", "local_lookup_before_web"),
    ],
)
def test_resolved_term_queries_must_follow_the_selected_branch(fault, check):
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == "resolve-term")
    first, turn, _ = task.turns
    initial = scripted_turn(
        suite, first, make_submission(suite, task, first, [], None, None)
    )
    submission = make_submission(
        suite,
        task,
        turn,
        displayed_messages(initial),
        initial,
        initial.submission.session_id,
    )
    observation = scripted_turn(suite, turn, submission)
    assert (
        submission.input.user_message
        == "Yes, please look it up and explain that method."
    )
    local, web = observation.runtime.tools
    if fault == "bare_web_query":
        web.arguments["topic"] = "Medusa"
    elif fault == "split_local_query":
        local.arguments["queries"] = ["Medusa", "speculative decoding"]
    elif fault == "swapped_workers":
        local.node, web.node = web.node, local.node
    elif fault == "failed_web":
        web.status = "error"
    else:
        observation.runtime.tools.reverse()
    result = score_turn(suite, turn, observation)
    assert _status(result, check) == "fail"
    assert _status(result, "response_claims") == "pass"


def test_medusa_alternative_changes_the_learner_follow_up(tmp_path):
    fixtures = json.loads(FIXTURES.read_bytes())
    planned = fixtures["resolve-term.t2"]
    planned["contextual_medusa"] = planned["parallel_alternative"]
    output = tmp_path / "medusa_alternative"
    result = run_task_benchmark(
        output,
        execute=lambda suite, turn, submit: scripted_turn(
            suite, turn, submit, fixtures
        ),
    )
    assert result["turns"]["passed"] == 20
    run = TaskRun.model_validate_json((output / OBSERVATIONS).read_bytes())
    _, answer, follow = (
        item for item in run.observations if item.submission.task_id == "resolve-term"
    )
    assert follow.submission.branch == "prediction_heads"
    assert "parallel prediction heads" in follow.submission.input.user_message
    assert follow.submission.source_response_id == answer.response.response_id


def test_sequence_model_wording_changes_the_next_required_fact():
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == "topic-switch")
    first, second, third = task.turns
    data = json.loads(FIXTURES.read_bytes())
    data[second.id]["leave_colbert"] = data[second.id]["sequence_model_alternative"]
    initial = scripted_turn(
        suite, first, make_submission(suite, task, first, [], None, None)
    )
    messages = displayed_messages(initial)
    submit = make_submission(
        suite, task, second, messages, initial, initial.submission.session_id
    )
    assert (
        submit.input.user_message
        == "Switch topics from ColBERT to Mamba. Where does Mamba fit among sequence models?"
    )
    switch = scripted_turn(suite, second, submit, data)
    assert score_turn(suite, second, switch).verdict == "pass"
    messages.extend(displayed_messages(switch))
    submit = make_submission(suite, task, third, messages, switch, submit.session_id)
    assert submit.branch == "sequence_model"
    assert submit.source_response_id == switch.response.response_id
    assert (
        submit.input.user_message
        == "On the new topic, how does its state-space approach fit within sequence modeling?"
    )
    assert (
        score_turn(suite, third, scripted_turn(suite, third, submit)).verdict == "pass"
    )
    data[third.id]["sequence_model"] = data[third.id]["model_family"]
    assert (
        score_turn(suite, third, scripted_turn(suite, third, submit, data)).verdict
        == "fail"
    )


def test_normal_quiz_rejects_two_questions():
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == "normal-quiz")
    turn = task.turns[0]
    item = scripted_turn(
        suite, turn, make_submission(suite, task, turn, [], None, None)
    )
    item.response.content += " What is your favorite token?"
    assert _status(score_turn(suite, turn, item), "one_question") == "fail"


def test_causal_quiz_accepts_a_valid_question_without_causal_mask_wording():
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == "normal-quiz")
    turn = task.turns[0]
    data = json.loads(FIXTURES.read_bytes())
    data[turn.id]["default"] = data[turn.id]["causal_alternative"]
    item = scripted_turn(
        suite, turn, make_submission(suite, task, turn, [], None, None), data
    )
    assert score_turn(suite, turn, item).verdict == "pass"


@pytest.mark.parametrize(
    "variant,question_branch,hint_branch,referent",
    [
        ("values_alternative", "values", "weighted_sum", "value vectors"),
        ("other_alternative", "other_question", "query_key_match", "query-key match"),
    ],
)
def test_quiz_variations_drive_contextual_hint_and_distinct_learner_attempt(
    tmp_path, variant, question_branch, hint_branch, referent
):
    fixtures = json.loads(FIXTURES.read_bytes())
    fixtures["stuck-quiz.t1"]["default"] = fixtures["stuck-quiz.t1"][variant]

    output = tmp_path / "quiz_alternative"
    summary = run_task_benchmark(
        output,
        execute=lambda suite, turn, submit: scripted_turn(
            suite, turn, submit, fixtures
        ),
    )
    assert summary["turns"] == {"passed": 20, "scored": 20, "planned": 20}
    run = TaskRun.model_validate_json((output / OBSERVATIONS).read_bytes())
    first, second, third = [
        item for item in run.observations if item.submission.task_id == "stuck-quiz"
    ]
    assert second.submission.branch == question_branch
    assert (
        second.submission.input.user_message
        == "I'm not sure how to answer your question. Give me one hint and let me try."
    )
    assert second.submission.source_response_id == first.response.response_id
    assert third.submission.branch == hint_branch
    assert third.submission.referent == referent
    assert third.submission.source_response_id == second.response.response_id
    assert (
        third.submission.input.message_history[-1]["content"] == second.response.content
    )


@pytest.mark.parametrize("example", ["supported", "unavailable", "non_example"])
def test_quiz_general_branch_requests_a_simpler_example(tmp_path, example):
    data = json.loads(FIXTURES.read_bytes())
    data["stuck-quiz.t1"]["default"] = data["stuck-quiz.t1"]["other_alternative"]
    data["stuck-quiz.t2"]["other_question"]["text"] = (
        "Think about comparing representations of two tokens. Give it a try."
    )
    if example == "unavailable":
        data["stuck-quiz.t3"].pop("other_hint")
    elif example == "non_example":
        data["stuck-quiz.t3"]["other_hint"]["text"] = (
            "Imagine attention. Try thinking about attention."
        )
    output = tmp_path / "unsupported"
    summary = run_task_benchmark(
        output,
        execute=lambda suite, turn, submit: scripted_turn(suite, turn, submit, data),
    )
    rows = {item["turn_id"]: item for item in summary["turn_results"]}
    assert rows["stuck-quiz.t2"]["verdict"] == "pass"
    if example == "unavailable":
        assert rows["stuck-quiz.t3"]["verdict"] == "missing"
        assert rows["stuck-quiz.t3"]["reason"] == "unsupported_scripted_branch"
    else:
        run = TaskRun.model_validate_json((output / OBSERVATIONS).read_bytes())
        submission = next(
            item.submission
            for item in run.observations
            if item.submission.turn_id == "stuck-quiz.t3"
        )
        assert submission.branch == "other_hint"
        assert (
            submission.input.user_message
            == "Could you show me a simpler attention example and give me one thing to try?"
        )
        assert rows["stuck-quiz.t3"]["verdict"] == (
            "pass" if example == "supported" else "fail"
        )
    assert summary == read_task_run(output)


@pytest.mark.parametrize(
    "task_id,topic,referent",
    [
        ("stuck-quiz", "same attention question", "scaling"),
        ("explain-to-map", "Mamba", "Mamba"),
        ("resolve-term", "Medusa", "Medusa speculative decoding"),
        ("topic-switch", "Mamba", "Mamba"),
    ],
)
def test_verified_missing_second_delivery_preserves_topic(
    tmp_path, task_id, topic, referent
):
    def omit(suite, turn, submit):
        item = scripted_turn(suite, turn, submit)
        if turn.id == f"{task_id}.t2":
            item.response = item.artifact = None
        return item

    output = tmp_path / task_id
    summary = run_task_benchmark(output, execute=omit)
    run = TaskRun.model_validate_json((output / OBSERVATIONS).read_bytes())
    follow = next(
        item for item in run.observations if item.submission.turn_id == f"{task_id}.t3"
    )
    assert follow.submission.branch == {
        "stuck-quiz": "retry_scaling",
        "resolve-term": "retry_with_evidence",
    }.get(task_id, "retry")
    assert topic in follow.submission.input.user_message
    if topic == "Mamba":
        assert "state-space models" in follow.submission.input.user_message
    assert follow.submission.referent == referent
    rows = {item["turn_id"]: item for item in summary["turn_results"]}
    assert rows[f"{task_id}.t2"]["verdict"] == "fail"
    assert rows[f"{task_id}.t3"]["verdict"] == "pass"


@pytest.mark.parametrize(
    "web_result", ["missing", "failed", "unsupported", "unqualified"]
)
def test_medusa_recovery_does_not_claim_evidence_from_an_unverified_lookup(
    tmp_path, web_result
):
    def fail(suite, turn, submit):
        item = scripted_turn(suite, turn, submit)
        if turn.id == "resolve-term.t2":
            if web_result == "missing":
                item.response = None
                item.runtime.tools[-1].bounded_evidence = []
            else:
                item.runtime.output_modality = "error"
                item.runtime.terminated = False
                if web_result == "failed":
                    item.runtime.tools[-1].status = "error"
                elif web_result == "unqualified":
                    item.runtime.tools[-1].arguments["topic"] = "Medusa"
                else:
                    item.runtime.tools[-1].bounded_evidence[
                        0
                    ].excerpt = "Unrelated result"
        return item

    output = tmp_path / "medusa_recovery"
    result = run_task_benchmark(output, execute=fail)
    run = TaskRun.model_validate_json((output / OBSERVATIONS).read_bytes())
    recovery = next(
        item
        for item in run.observations
        if item.submission.turn_id == "resolve-term.t3"
    )
    assert recovery.submission.branch == "retry_without_evidence"
    assert "Did you find a source for Medusa" in recovery.submission.input.user_message
    assert recovery.response.evidence is None
    failed_turn = next(
        row for row in result["turn_results"] if row["turn_id"] == "resolve-term.t2"
    )
    assert failed_turn["verdict"] == "fail"
    if web_result != "missing":
        assert (
            next(
                check
                for check in failed_turn["checks"]
                if check["name"] == "terminal_delivery_error"
            )["status"]
            == "fail"
        )
    assert (
        next(
            row for row in result["turn_results"] if row["turn_id"] == "resolve-term.t3"
        )["verdict"]
        == "pass"
    )


def test_medusa_recovery_without_evidence_rejects_an_extra_factual_claim(tmp_path):
    def unsupported_claim(suite, turn, submit):
        item = scripted_turn(suite, turn, submit)
        if turn.id == "resolve-term.t2":
            item.response = None
            item.runtime.tools[-1].bounded_evidence = []
        if turn.id == "resolve-term.t3":
            item.response.content += (
                "\\nMedusa is guaranteed to make inference exactly fifty times faster."
            )
        return item

    result = run_task_benchmark(
        tmp_path / "unsupported_recovery_claim", execute=unsupported_claim
    )
    row = next(
        row for row in result["turn_results"] if row["turn_id"] == "resolve-term.t3"
    )
    assert row["verdict"] == "fail"
    assert (
        next(
            check for check in row["checks"] if check["name"] == "evidence_limit_only"
        )["status"]
        == "fail"
    )


@pytest.mark.parametrize(
    "turn_id,query",
    [
        ("explain-to-map.t3", "Mamba state-space model family"),
        ("resolve-term.t3", "Speculative decoding candidate verification"),
        ("topic-switch.t3", "Mamba state-space sequence model"),
    ],
)
def test_contextual_final_turn_contract_allows_justified_local_lookup(
    tmp_path, turn_id, query
):
    suite = load_task_suite()
    expectation = runtime_scenarios(suite)[turn_id]
    assert "search_knowledge_base" not in expectation.forbidden_tools
    assert expectation.allowed_worker_sequences == []
    assert expectation.budgets.max_worker_steps is None

    def lookup(suite, turn, submit):
        item = scripted_turn(suite, turn, submit)
        if turn.id == turn_id:
            item.runtime.worker_sequence = ["retriever", "analyst"]
            item.runtime.tools = [
                ToolObservation(
                    name="search_knowledge_base",
                    node="retriever",
                    arguments={"queries": [query]},
                )
            ]
        return item

    result = run_task_benchmark(tmp_path / "contextual", suite=suite, execute=lookup)
    row = next(row for row in result["turn_results"] if row["turn_id"] == turn_id)
    assert row["verdict"] == "pass"
    assert (
        next(
            check for check in row["checks"] if check["name"] == "optional_local_lookup"
        )["gating"]
        is False
    )


def test_valid_alternative_map_is_not_an_application_failure_without_a_script(tmp_path):
    suite = load_task_suite()
    data = json.loads(FIXTURES.read_bytes())
    maps = data["explain-to-map.t2"]
    maps["contextual_map"] = maps["unmatched_family_edge"]

    def alternate(suite, turn, submit):
        if turn.id == "explain-to-map.t3":
            assert submit.branch == "supported_alternative_edge"
            assert submit.source_artifact_id
            assert submit.referent == "Mamba → BASED_ON → State space models"
            assert submit.input.user_message == (
                "Can you explain the relationship shown in the map from "
                "Mamba to State space models (BASED_ON)?"
            )
        return scripted_turn(suite, turn, submit, data)

    result = run_task_benchmark(
        tmp_path / "alternate_edge", suite=suite, execute=alternate
    )
    rows = {row["turn_id"]: row for row in result["turn_results"]}
    assert rows["explain-to-map.t2"]["verdict"] == "pass"
    assert rows["explain-to-map.t3"]["reason"] == "unsupported_scripted_branch"
    assert rows["explain-to-map.t3"]["verdict"] == "missing"
    assert (
        next(
            row for row in result["task_results"] if row["task_id"] == "explain-to-map"
        )["verdict"]
        == "partial"
    )


def test_quiz_rejects_off_topic_opening_and_recovery(tmp_path):
    suite = load_task_suite()
    task = next(task for task in suite.tasks if task.id == "stuck-quiz")
    first = task.turns[0]
    initial = scripted_turn(
        suite, first, make_submission(suite, task, first, [], None, None)
    )
    initial.response.content = "What is your favorite color?"
    assert score_turn(suite, first, initial).verdict == "fail"

    data = json.loads(FIXTURES.read_bytes())
    data["stuck-quiz.t1"]["default"] = data["stuck-quiz.t1"]["values_alternative"]

    def misdirect(suite, turn, submit):
        item = scripted_turn(suite, turn, submit, data)
        if turn.id == "stuck-quiz.t2":
            item.response = None
        if turn.id == "stuck-quiz.t3":
            assert submit.branch == "retry_values"
            item.response.content = "Try counting a cat’s paws next."
        return item

    summary = run_task_benchmark(tmp_path / "off_topic", execute=misdirect)
    row = next(
        item for item in summary["turn_results"] if item["turn_id"] == "stuck-quiz.t3"
    )
    assert row["verdict"] == "fail"


def test_unavailable_capture_leaves_dependent_turns_unsubmitted(tmp_path):
    def unavailable(suite, turn, submit):
        item = scripted_turn(suite, turn, submit)
        if turn.id == "stuck-quiz.t1":
            item.response = None
            item.delivery_capture = "unavailable"
        return item

    output = tmp_path / "no_capture"
    summary = run_task_benchmark(output, execute=unavailable)
    rows = {item["turn_id"]: item for item in summary["turn_results"]}
    assert rows["stuck-quiz.t1"]["verdict"] == "unscorable"
    assert rows["stuck-quiz.t2"]["reason"] == "prior_delivery_unavailable"
    assert rows["stuck-quiz.t3"]["verdict"] == "missing"


def test_topic_switch_accepts_brief_comparison_and_advisory_retrieval(tmp_path):
    data = json.loads(FIXTURES.read_bytes())
    data["topic-switch.t2"]["leave_colbert"] = data["topic-switch.t2"][
        "brief_comparison_alternative"
    ]

    def contextual_lookup(suite, turn, submit):
        item = scripted_turn(suite, turn, submit, data)
        if turn.id == "topic-switch.t3":
            item.runtime.worker_sequence = ["retriever", "analyst", "analyst"]
            item.runtime.tools = [
                ToolObservation(
                    name="search_knowledge_base",
                    node="retriever",
                    arguments={"queries": ["Mamba state-space model family"]},
                )
            ]
        return item

    summary = run_task_benchmark(tmp_path / "comparison", execute=contextual_lookup)
    assert summary["turns"] == {"passed": 20, "scored": 20, "planned": 20}
    row = next(
        item for item in summary["turn_results"] if item["turn_id"] == "topic-switch.t3"
    )
    checks = {check["name"]: check for check in row["checks"]}
    assert checks["response_claims"]["basis"] == "scripted_semantics"
    assert checks["optional_local_lookup"]["gating"] is False
    assert checks["repeated_worker_invocation"]["status"] == "fail"
    assert checks["repeated_worker_invocation"]["gating"] is False


def test_wp4_failure_mechanisms_are_detected_in_regressions(explanation):
    suite, turn, answer = explanation
    answer.runtime.worker_sequence.append("analyst")
    answer.runtime.providers = [
        ProviderObservation(node="analyst", stop_reason="length"),
        ProviderObservation(node="analyst", content_present=True),
    ]
    answer.runtime.failures = [
        FailureObservation(code="model_output_truncated", node="analyst")
    ]
    result = score_turn(suite, turn, answer)
    assert result.verdict == "pass"
    assert _status(result, "response_claims") == "pass"
    assert _status(result, "model_output_truncated") == "fail"
    assert _status(result, "repeated_worker_invocation") == "fail"
    answer.response = None
    assert score_turn(suite, turn, answer).verdict == "fail"

    for task_id in ("local-map-miss", "true-local-miss", "direct-map"):
        task = next(item for item in suite.tasks if item.id == task_id)
        turn = task.turns[0]
        submission = make_submission(suite, task, turn, [], None, None)
        control = scripted_turn(suite, turn, submission)
        record = control.runtime
        assert (
            _live_retrieval_outcome(
                record.retrieval_statuses, record.providers, record.tools
            )
            == record.retrieval_outcome
        )
        assert score_turn(suite, turn, control).verdict == "pass"
        if task_id == "local-map-miss":
            record.tools = []
            record.providers = [
                ProviderObservation(node="retriever", stop_reason="length")
            ]
            record.retrieval_outcome = _live_retrieval_outcome(
                record.retrieval_statuses, record.providers, record.tools
            )
            assert record.retrieval_outcome == "invalid_model_output"
        elif task_id == "direct-map":
            record.worker_sequence = ["analyst"]
            control.artifact = None
        else:
            continue
        assert score_turn(suite, turn, control).verdict == "fail"


def test_interruption_preserves_prefix_and_synthetic_reservations(tmp_path):
    output, ledger = tmp_path / "interrupted", tmp_path / "synthetic_ledger.json"
    quota = {
        "observed_at": datetime.now(UTC).isoformat(),
        "provider": "openrouter",
        "model": "test/model",
        "remaining_requests": 2,
        "demo_reserve": 0,
        "daily_batch_limit": 2,
    }
    with EvaluationGuard(ledger, quota=quota, max_attempts=2) as guard:

        def force_interruption(suite, turn, submission):
            if submission.task_id == "stuck-quiz":
                guard.reserve("llm", provider="openrouter", model="test/model")
                if turn.id == "stuck-quiz.t2":
                    assert (output / TASK_RUN_CHECKPOINT).is_file()
                    raise KeyboardInterrupt
            return scripted_turn(suite, turn, submission)

        with pytest.raises(KeyboardInterrupt):
            run_task_benchmark(output, execute=force_interruption)
    checkpoint = (output / TASK_RUN_CHECKPOINT).read_bytes()
    ledger_bytes = ledger.read_bytes()
    partial = read_task_run(output)
    assert partial["registered"] is False
    assert partial["collection_status"] == "interrupted"
    assert partial["turns"] == {"passed": 9, "scored": 9, "planned": 20}
    assert partial["turn_results"][9]["verdict"] == "interrupted"
    assert partial["turn_results"][10]["verdict"] == "missing"
    assert (
        len(next(iter(json.loads(ledger_bytes)["days"].values()))["reservations"]) == 2
    )
    with pytest.raises(FileExistsError):
        run_task_benchmark(output)
    assert (output / TASK_RUN_CHECKPOINT).read_bytes() == checkpoint
    assert ledger.read_bytes() == ledger_bytes


def test_canonical_files_without_manifest_are_unregistered(tmp_path, monkeypatch):
    def interrupt_registration(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(benchmark, "register_completed_run", interrupt_registration)
    output = tmp_path / "collected"
    with pytest.raises(KeyboardInterrupt):
        run_task_benchmark(output)
    (output / SUMMARY).unlink()
    summary = read_task_run(output)
    assert summary["collection_status"] == "collected"
    assert summary["registered"] is False
    assert summary["turns"]["scored"] == 20
    assert not (output / SUMMARY).exists()


@pytest.mark.parametrize("damage", ["missing", "modified", "modified_with_manifest"])
def test_registered_run_rejects_damaged_persisted_summary(tmp_path, damage):
    output = tmp_path / "registered"
    registered = run_task_benchmark(output)
    assert read_task_run(output) == registered
    saved_summary = output / SUMMARY
    if damage == "missing":
        saved_summary.unlink()
    else:
        payload = saved_summary.read_bytes().replace(
            b'"planned": 12', b'"planned": 11', 1
        )
        assert payload != saved_summary.read_bytes()
        saved_summary.write_bytes(payload)
        if damage == "modified_with_manifest":
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            manifest["artifact_sha256"][SUMMARY] = hashlib.sha256(payload).hexdigest()
            manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="saved task summary"):
        read_task_run(output)


def test_read_can_overlap_checkpoint_publication(tmp_path, monkeypatch):
    output = tmp_path / "publication"
    registered = run_task_benchmark(output)
    read_bytes = Path.read_bytes
    reads = []

    def overlap(path):
        if path in {output / OBSERVATIONS, output / TASK_RUN_CHECKPOINT}:
            reads.append(path.name)
            if len(reads) == 1:
                raise FileNotFoundError
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", overlap)
    assert read_task_run(output) == registered
    assert reads == [OBSERVATIONS, TASK_RUN_CHECKPOINT, OBSERVATIONS]


def test_fixture_fingerprint_does_not_read_model_settings_source(tmp_path, monkeypatch):
    read_bytes = Path.read_bytes

    def no_model_source(path):
        assert path.parts[-3:] != ("backend", "configs", "models.py")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", no_model_source)
    output = tmp_path / "explicit_settings"
    run_task_benchmark(output)
    manifest = json.loads((output / "manifest.json").read_text())
    inputs = manifest["configuration_snapshot"]["fingerprint_input"]
    assert inputs["application_configuration"] == {}
    assert inputs["storage_manifest_hashes"] == {}
    assert "app/state.py" in inputs["file_hashes"]


def test_safe_summary_and_manifest_exclude_observation_payload(tmp_path):
    sentinel = "private-reasoning-credential-/unpublished/path"

    def redact_probe(suite, turn, submission):
        item = scripted_turn(suite, turn, submission)
        item.runtime.provenance["payload"] = sentinel
        if item.runtime.tools:
            item.runtime.tools[0].arguments["unused"] = sentinel
        return item

    output = tmp_path / "privacy"
    run_task_benchmark(output, execute=redact_probe)
    assert sentinel in (output / OBSERVATIONS).read_text()
    for name in ("manifest.json", "task_summary.json"):
        content = (output / name).read_text()
        assert sentinel not in content
        assert "How does a Transformer" not in content
        assert "Synthetic Transformer note" not in content
