"""Offline checks for saved application semantic judging."""

import json
import stat
import sys
from copy import deepcopy
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5

import pytest

from backend.evaluation import semantic_pilot
from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.saved_run_report import write_report
from backend.evaluation.semantic_pilot import run_pilot
from backend.workflows.presentation import (
    GraphArtifact,
    GraphEdge,
    GraphNode,
    GraphPayload,
    ResponseSource,
)
from tests.test_wp3d_readiness import collect, inspect


@pytest.fixture
def synthetic_span_archive(tmp_path, monkeypatch):
    """Exercise the pinned loader without depending on ignored experiment archives."""
    scripts = {
        "spans": """
from hashlib import sha256

def registry(parts, prefix):
    records, offset = [], 0
    for number, part in enumerate(parts, 1):
        end = offset + len(part.encode())
        records.append({"id": f"{prefix}{number:03d}", "text": part,
                        "start": offset, "end": end, "citable": bool(part.strip())})
        offset = end
    return {"spans": records, "registry_sha256": sha256("".join(parts).encode()).hexdigest()}

def build(_case_id, passages):
    return registry(passages, "S")

def verify(case_id, passages, expected):
    return build(case_id, passages) == expected
""",
        "answer_spans": """
import re
from spans import registry

def build(answer):
    return registry(re.findall(r"[^.!?]+[.!?]|[^.!?]+$", answer), "A")
""",
    }
    archive = tmp_path / "reviewed-span-fixture"
    archive.mkdir()
    digests = {}
    for name, script in scripts.items():
        data = script.encode()
        (archive / f"{name}.py").write_bytes(data)
        digests[name] = sha256(data).hexdigest()
    semantic_pilot._span_modules.cache_clear()
    monkeypatch.setattr(semantic_pilot, "ARCHIVE", archive)
    monkeypatch.setattr(semantic_pilot, "PINNED_SPANS", digests)
    yield
    semantic_pilot._span_modules.cache_clear()


@pytest.fixture
def saved_text(tmp_path):
    run, *_ = collect(
        tmp_path / "generated", capture=False, generated=True, repeated=False
    )
    reviewed = inspect(run, tmp_path / "report")
    return run, reviewed


def selection(saved_text, dimension, **extra):
    _, review = saved_text
    return {
        "locator": review["locator"],
        "task": "local-explanation",
        "turn": "local-explanation.t1",
        "dimension": dimension,
        **extra,
    }


def plan(saved_text, *rows):
    return {
        "version": "wp3d-semantic-pilot-v1",
        "source_manifest_sha256": saved_text[1]["provenance"]["manifest_sha256"],
        "rows": list(rows),
    }


def test_locator_to_receipt_preserves_invalid_and_owner_review(saved_text):
    run, _ = saved_text
    rows = [
        selection(
            saved_text,
            "completeness",
            criteria={
                "requirements": [
                    {
                        "essential_id": "order",
                        "requirement": "Explain what positioning represents",
                        "acceptable_equivalents": ["token order"],
                        "reference_evidence": ["Position represents token order."],
                    }
                ]
            },
        ),
        selection(saved_text, "relevance"),
        selection(saved_text, "continuity"),
    ]
    responses = [
        '{"judgments":[{"essential_id":"order","verdict":"met","reason":"It explains that position encodes order."}]}',
        '{"score":7,"reason":"Invalid score even though the reply stays on topic."}',
    ]
    result = run_pilot(
        run,
        plan(saved_text, *rows),
        responses,
        audits={
            "local-explanation.t1/completeness": {
                "reviewer": "fixture-owner",
                "initial_assessment": "fail",
                "verdict": "fail",
                "evidence_reference": "fixture-check",
                "criticality": "critical",
                "disagreement": True,
                "disposition": "The criterion should have required an example.",
            },
        },
    )
    assert result["counts"]["completeness"] == {
        "planned": 1,
        "applicable": 1,
        "attempted": 1,
        "valid": 1,
        "reviewed": 1,
        "withheld": 0,
    }
    assert result["rows"][0]["raw_result"]["verdict"] == "pass"
    assert result["rows"][0]["owner_audit"]["verdict"] == "fail"
    assert [attempt["raw"] for attempt in result["attempts"]] == responses
    assert result["rows"][1]["reason"] == "invalid_response"
    assert result["rows"][2]["reason"] == "no_prior_antecedent"
    assert (
        result["attempts"][0]["request_sha256"]
        != result["attempts"][1]["request_sha256"]
    )


def test_unapproved_transfer_has_zero_dispatches(saved_text):
    run, _ = saved_text
    result = run_pilot(
        run,
        plan(saved_text, selection(saved_text, "faithfulness")),
        [],
        transfer_requested=True,
    )
    assert result["rows"][0]["reason"] == "exact_payload_transfer_not_authorized"
    assert result["attempts"] == []


def test_verified_context_is_complete_and_invalid_extraction_stops_dependency(
    saved_text,
    synthetic_span_archive,
):
    run, _ = saved_text
    chosen = plan(saved_text, selection(saved_text, "faithfulness"))
    result = run_pilot(
        run, chosen, ['{"claims":[{"claim":"Fake","answer_span_ids":["A999"]}]}']
    )
    assert result["rows"][0]["reason"] == "invalid_answer_span_reference"
    assert len(result["attempts"]) == 1
    assert "search_knowledge_base" not in json.dumps(result["attempts"][0]["request"])
    completed = run_pilot(
        run,
        chosen,
        [
            '{"claims":[{"claim":"Self-attention uses other tokens.","answer_span_ids":["A001"]},{"claim":"Position represents token order.","answer_span_ids":["A002"]}]}',
            '{"judgments":[{"group_id":"x01","verdict":"unsupported","evidence_ids":[],"reason":"No support for this assertion is present."}]}',
        ],
    )
    assert completed["rows"][0]["reason"] == "incomplete_claim_judgments"
    assert len(completed["attempts"]) == 2
    evidence = completed["attempts"][1]["request"]["input"]["evidence"]
    assert "RETRIEVER RESULTS:" in "".join(text for _, text in evidence)
    assert (
        completed["rows"][0]["verified_context"]["context_sha256"]
        == (
            saved_text[1]["execution"]["provenance"]["application_judge_evidence"][
                "context_sha256"
            ]
        )
    )


def test_plan_rejects_a_mismatched_manifest(saved_text):
    run, _ = saved_text
    chosen = plan(saved_text, selection(saved_text, "relevance"))
    chosen["source_manifest_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="manifest"):
        run_pilot(run, chosen, [])


def _register_fixture(root, *sources):
    """Join verified synthetic cases and apply the regular registered artifact hashes."""
    root.mkdir()
    execution = [item["execution"] for item in sources]
    cases = [item["case_result"] for item in sources]
    observations = [item["task_observation"] for item in sources]
    for record, observation in zip(execution, observations, strict=True):
        record["provenance"]["task_observation_sha256"] = content_sha256(observation)
    artifacts = {
        "runtime_records.jsonl": "".join(json.dumps(item) + "\n" for item in execution),
        "case_results.jsonl": "".join(json.dumps(item) + "\n" for item in cases),
        "task_observations.json": json.dumps({"observations": observations}),
    }
    for name, text in artifacts.items():
        (root / name).write_text(text)
    manifest = {
        "run_kind": "live",
        "status": "completed",
        "run_id": "semantic-fixture",
        "comparison_fixture": True,
        "artifact_sha256": {
            name: sha256(text.encode()).hexdigest() for name, text in artifacts.items()
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    write_report([root], root.parent / f"{root.name}-report")
    return json.loads(
        (root.parent / f"{root.name}-report/comparison.json").read_bytes()
    )["runs"][0]


def _fixture_case(
    donor, turn, *, response=None, graph=False, missing_excerpt=False, attempt_text=None
):
    copied = deepcopy(donor)
    source = copied["task_observation"]
    submission = source["submission"]
    submission["task_id"], submission["turn_id"] = turn.split(".")[0], turn
    for value in (source["runtime"], copied["execution"], copied["case_result"]):
        value["scenario_id"] = turn
        value["run_id"] = str(uuid5(NAMESPACE_URL, turn))
    submission["thread_id"] = copied["execution"]["run_id"]
    source["private_review"] = {}
    review = source["private_review"]
    if response is not None:
        source["response"]["content"] = response
        for record in (source["runtime"], copied["execution"]):
            record["final_response"] = response
    if turn.endswith(".t2"):
        prior_turn = str(uuid5(NAMESPACE_URL, f"{turn}/prior"))
        submission.update(
            source_turn_id=prior_turn, branch="follow_up", referent="blue marker"
        )
        prior = {
            **source["response"],
            "turn_id": prior_turn,
            "dom_id": f"message-{uuid5(NAMESPACE_URL, f'{turn}/user').hex}",
            "role": "user",
            "content": "Please select blue.",
            "response_id": None,
            "evidence": None,
            "invocation_id": None,
        }
        earlier_reply = {
            **source["response"],
            "turn_id": prior_turn,
            "dom_id": f"message-{uuid5(NAMESPACE_URL, f'{turn}/assistant').hex}",
            "response_id": str(uuid5(NAMESPACE_URL, f"{turn}/prior-response")),
            "content": "I will use a blue marker.",
        }
        submission["source_response_id"] = earlier_reply["response_id"]
        review["prior_delivered_history"] = _captured(
            {"messages": [prior, earlier_reply], "artifacts": []}
        )
    if attempt_text is not None:
        source["response"]["agent"] = "mentor"
        submission["input"]["user_message"] = attempt_text
        for record in (source["runtime"], copied["execution"]):
            record["input"]["user_message"] = attempt_text
    if graph:
        payload = GraphPayload(
            artifact_id=str(uuid5(NAMESPACE_URL, "semantic-graph")),
            title="Fixture Query Title",
            nodes=[
                GraphNode(
                    id="private-mamba", label="Mamba", source_ids=["local-note-id"]
                ),
                GraphNode(id="private-selective", label="Selective SSM"),
            ],
            edges=[
                GraphEdge(
                    id=str(uuid5(NAMESPACE_URL, "semantic-edge")),
                    source="private-mamba",
                    target="private-selective",
                    predicate="PROPOSES",
                    synthetic=False,
                    evidence_source_ids=["local-note-id"],
                )
            ],
            sources=[
                ResponseSource(
                    kind="note",
                    source_id="local-note-id",
                    excerpt=None
                    if missing_excerpt
                    else "Mamba proposes a selective state-space model.",
                )
            ],
        )
        graph_data = {
            **payload.model_dump(mode="json"),
            "retrieval_queries": ["private fixture query"],
        }
        source["artifact"] = GraphArtifact(
            **graph_data,
            session_id=submission["session_id"],
            turn_id=submission["presentation_turn_id"],
            timestamp="12:05",
        ).model_dump(mode="json")
        review["events"] = [
            {
                "kind": "on_tool_end",
                "name": "get_subgraphs_to_visualize",
                "invocation": "fixture-tool-call",
                "application_payload": _captured(
                    {
                        "queries": ["private fixture query"],
                        "graph": payload.model_dump(mode="json"),
                    }
                ),
            }
        ]
        for record in (source["runtime"], copied["execution"]):
            record["output_modality"] = "graph"
    review["submission"] = _captured(submission)
    review["rendered_responses"] = _captured([source["response"]])
    review["rendered_artifacts"] = _captured([source["artifact"]] if graph else [])
    return copied


def _captured(value):
    return {"availability": "captured", "value": value}


@pytest.fixture
def twelve_generation_source(tmp_path, saved_text):
    first, second_case = saved_text[1], "local-comparison.t1"
    second_run, *_ = collect(
        tmp_path / "second",
        capture=False,
        generated=True,
        repeated=False,
        case=second_case,
    )
    second = inspect(second_run, tmp_path / "second-report")
    held_topic = _fixture_case(first, "topic-switch.t2", response="I will use blue.")
    mentor = _fixture_case(
        first,
        "stuck-quiz.t2",
        response="Which tokens can a causal decoder see?",
        attempt_text="I think it can see later tokens.",
    )
    map_case = _fixture_case(first, "direct-map.t1", graph=True)
    run = tmp_path / "combined"
    projection = _register_fixture(run, first, second, held_topic, mentor, map_case)
    cases = (first, second, held_topic, mentor, map_case)
    locators = {
        cases[row["source_line"] - 1]["execution"]["scenario_id"]: row["locator"]
        for row in projection["rows"]
    }
    complete_criteria = {
        "requirements": [
            {
                "essential_id": "P1",
                "requirement": "Explain position.",
                "acceptable_equivalents": ["Token order"],
                "reference_evidence": ["Position describes the sequence order."],
            }
        ]
    }
    graph_criteria = {
        "anchors": ["Mamba"],
        "concepts_and_alternatives": [
            "Mamba and state-space models; a supported selective SSM relationship is acceptable.",
        ],
    }
    pedagogy_criteria = {
        "teaching_move": "Give a hint for the learner's attempt",
        "learner_level": "Beginning causal attention learner",
        "learner_attempt": "I think it can see later tokens.",
    }
    matrix = [
        ("local-explanation.t1", "completeness", complete_criteria),
        (second_case, "completeness", complete_criteria),
        ("local-explanation.t1", "faithfulness", {}),
        (second_case, "faithfulness", {}),
        ("local-explanation.t1", "relevance", {}),
        ("topic-switch.t2", "relevance", {}),
        ("topic-switch.t2", "continuity", {}),
        ("stuck-quiz.t2", "continuity", {}),
        ("stuck-quiz.t2", "pedagogy", pedagogy_criteria),
        ("direct-map.t1", "graph", graph_criteria),
    ]
    chosen = {
        "version": "wp3d-semantic-pilot-v1",
        "source_manifest_sha256": projection["provenance"]["manifest_sha256"],
        "rows": [
            {
                "task": case.split(".")[0],
                "turn": case,
                "locator": locators[case],
                "dimension": dimension,
                "criteria": criteria,
            }
            for case, dimension, criteria in matrix
        ],
    }
    grade = (
        '{"score":10,"reason":"The synthetic control follows the intended request."}'
    )
    complete = '{"judgments":[{"essential_id":"P1","verdict":"met","reason":"Position represents order."}]}'
    extracted = '{"claims":[{"claim":"Position represents token order.","answer_span_ids":["A002"]}]}'
    verified = '{"judgments":[{"group_id":"x01","verdict":"unsupported","evidence_ids":[],"reason":"The passage does not state the asserted position effect."}]}'
    continuity = (
        '{"verdict":"met","reason":"It responds using the prior request for blue."}'
    )
    replies = [
        complete,
        complete,
        extracted,
        verified,
        extracted,
        verified,
        grade,
        grade,
        continuity,
        continuity,
        grade,
        grade,
    ]
    return run, chosen, replies, first


def test_all_six_dimensions_use_twelve_reserved_fixture_generations(
    tmp_path, twelve_generation_source, synthetic_span_archive
):
    run, chosen, replies, first = twelve_generation_source
    result = run_pilot(run, chosen, replies)
    assert [item["sequence"] for item in result["attempts"]] == list(range(1, 13))
    assert result["offline_reservations"] == 12
    assert result["hosted_dispatches"] == 0
    assert all(
        count["planned"] == count["valid"] for count in result["counts"].values()
    )
    assert len(result["worksheet"]) == 10
    graph = result["attempts"][-1]["request"]["input"]
    assert graph["graph"]["edges"][0]["predicate"] == "PROPOSES"
    assert graph["graph"]["edges"][0]["evidence_ids"] == ["S1"]
    assert "private" not in json.dumps(graph)
    assert "local-note-id" not in json.dumps(graph)

    missing = _fixture_case(first, "direct-map.t1", graph=True, missing_excerpt=True)
    missing_run = tmp_path / "missing-evidence"
    projection = _register_fixture(missing_run, missing)
    row = {**chosen["rows"][-1], "locator": projection["rows"][0]["locator"]}
    withheld = run_pilot(
        missing_run,
        {
            **chosen,
            "rows": [row],
            "source_manifest_sha256": projection["provenance"]["manifest_sha256"],
        },
        [],
    )
    assert withheld["rows"][0]["graph_structure"]["edges_missing_evidence"] == ["E1"]
    assert withheld["rows"][0]["reason"] == "graph_edge_evidence_unavailable"
    assert withheld["attempts"] == []


def test_oversized_and_sensitive_evidence_are_withheld_before_reservation(saved_text):
    run, _ = saved_text
    criteria = {
        "requirements": [
            {
                "essential_id": "ordering",
                "requirement": "Explain token order.",
                "acceptable_equivalents": ["Sequence positioning"],
                "reference_evidence": ["Position represents order. " + ("字" * 9000)],
            }
        ]
    }
    chosen = plan(saved_text, selection(saved_text, "completeness", criteria=criteria))
    oversized = run_pilot(run, chosen, [])
    assert oversized["rows"][0]["reason"] == "rendered_input_exceeds_envelope"
    assert oversized["attempts"] == []

    criteria["requirements"][0]["reference_evidence"] = ["sk-testfixtureinvalid"]
    sensitive = run_pilot(run, chosen, [])
    assert sensitive["rows"][0]["reason"] == "sensitive_evaluator_payload"
    assert sensitive["attempts"] == []


def test_cli_writes_only_fresh_owner_private_scratch(tmp_path, saved_text, monkeypatch):
    run, _ = saved_text
    choose = tmp_path / "selection.json"
    choose.write_text(json.dumps(plan(saved_text, selection(saved_text, "relevance"))))
    scratch = tmp_path / "private"
    scratch.mkdir(mode=0o700)
    destination = scratch / "receipt.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "semantic_pilot",
            str(run),
            str(choose),
            str(destination),
            "--private-scratch",
            str(scratch),
        ],
    )
    semantic_pilot.main()
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert (
        json.loads(destination.read_bytes())["rows"][0]["reason"]
        == "offline_responses_not_selected"
    )
    with pytest.raises(FileExistsError):
        semantic_pilot.main()
    assert json.loads(destination.read_bytes())["hosted_dispatches"] == 0
