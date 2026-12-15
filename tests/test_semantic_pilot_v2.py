"""Regression coverage for the revised saved-output scoring protocol."""

import json
from importlib.metadata import PackageNotFoundError, version

import pytest

from backend.evaluation.semantic_pilot import run_pilot
from tests import test_semantic_pilot as fixtures

saved_text = fixtures.saved_text
twelve_generation_source = fixtures.twelve_generation_source
synthetic_span_archive = fixtures.synthetic_span_archive
plan = fixtures.plan
selection = fixtures.selection


V2 = "wp3d-semantic-pilot-v2"


def _continuous_plan(run, *rows):
    return {**plan(run, *rows), "version": V2}


def _reply(score):
    return json.dumps(
        {"score": score, "reason": "The delivered answer responds to token order."}
    )


@pytest.mark.parametrize(
    ("raw", "normalized", "adequacy"),
    [
        (0, 0, "below_threshold"),
        (4, 0.4, "below_threshold"),
        (6.5, 0.65, "below_threshold"),
        (7, 0.7, "adequate"),
        (8, 0.8, "adequate"),
        (10, 1, "adequate"),
    ],
)
def test_continuous_score_and_declared_boundary(saved_text, raw, normalized, adequacy):
    source, _ = saved_text
    selected = _continuous_plan(saved_text, selection(saved_text, "relevance"))
    receipt = run_pilot(source, selected, [_reply(raw)])
    result = receipt["rows"][0]["raw_result"]
    assert result["score"] == raw
    assert result["normalized_score"] == normalized
    assert result["adequacy"] == adequacy
    assert "verdict" not in result
    assert receipt["attempts"][0]["raw"] == _reply(raw)


@pytest.mark.parametrize(
    "response",
    [
        '{"score":true,"reason":"Present"}',
        '{"score":"8","reason":"Present"}',
        '{"score":NaN,"reason":"Present"}',
        '{"score":Infinity,"reason":"Present"}',
        '{"score":-1,"reason":"Present"}',
        '{"score":10.1,"reason":"Present"}',
        '{"score":8,"reason":"  "}',
    ],
)
def test_invalid_continuous_grades_are_withheld(saved_text, response):
    source, _ = saved_text
    receipt = run_pilot(
        source,
        _continuous_plan(saved_text, selection(saved_text, "relevance")),
        [response],
    )
    assert receipt["rows"][0]["reason"] == "invalid_response"
    assert receipt["attempts"][0]["schema"] == "invalid"
    assert receipt["counts"]["relevance"]["attempted"] == 1
    assert receipt["counts"]["relevance"]["valid"] == 0


def test_partial_credit_and_claim_coverage(
    twelve_generation_source, synthetic_span_archive
):
    source, selected, responses, _ = twelve_generation_source
    selected["version"] = V2
    requirements = selected["rows"][0]["criteria"]["requirements"]
    requirements[0]["critical"] = True
    requirements.append(
        {
            "essential_id": "P2",
            "requirement": "Give a worked example",
            "acceptable_equivalents": ["Illustrate an example"],
            "reference_evidence": ["A worked example would illustrate the ordering."],
        }
    )
    responses[0] = (
        '{"judgments":[{"essential_id":"P1","verdict":"met","reason":"Order is explicit."},'
        '{"essential_id":"P2","verdict":"missing","reason":"No example is given."}]}'
    )
    responses[1] = responses[0]
    responses[2] = (
        '{"claims":[{"claim":"Self-attention uses other tokens.","answer_span_ids":["A001"]},'
        '{"claim":"Position represents token order.","answer_span_ids":["A002"]}]}'
    )
    responses[3] = (
        '{"judgments":[{"group_id":"x01","verdict":"supported","evidence_ids":["R001"],'
        '"reason":"This synthetic pointer covers token interaction."},'
        '{"group_id":"x02","verdict":"insufficient_evidence","evidence_ids":[],'
        '"reason":"The supplied source cannot resolve the positioning claim."}]}'
    )
    receipt = run_pilot(source, selected, responses)
    completeness = receipt["rows"][0]["raw_result"]
    assert completeness["normalized_score"] == 0.5
    assert completeness["essential_counts"] == {"met": 1, "missing": 1, "incorrect": 0}
    assert completeness["critical_essentials"] == {"met": 1, "planned": 1}
    faithfulness = receipt["rows"][2]
    assert faithfulness["reason"] == "insufficient_evidence"
    assert "raw_result" not in faithfulness
    diagnostic = faithfulness["claim_diagnostics"]
    assert diagnostic["assessable_claims"] == 1
    assert diagnostic["total_claims"] == 2
    assert diagnostic["support_among_assessable"] == 1
    assert diagnostic["counts"]["insufficient_evidence"] == 1
    assert receipt["rows"][3]["reason"] == "claim_coverage_incomplete"


def _has_geval():
    try:
        return version("deepeval") == "4.3.6"
    except PackageNotFoundError:
        return False


@pytest.mark.skipif(
    not _has_geval(), reason="Optional cached DeepEval 4.3.6 is unavailable"
)
def test_all_three_actual_geval_rubrics_survive_replay_and_audit(
    twelve_generation_source,
    synthetic_span_archive,
):
    from backend.evaluation.semantic_pilot import project_semantic_report

    source, selected, _, _ = twelve_generation_source
    selected["version"] = V2
    selected["rows"] = [
        row
        for row in selected["rows"]
        if row["dimension"] in {"relevance", "pedagogy", "graph"}
    ]
    replies = [_reply(score) for score in (4, 0, 6.5, 8)]
    audits = {
        "stuck-quiz.t2/pedagogy": {
            "reviewer": "fixture-owner-private",
            "initial_assessment": "6.5 independently",
            "verdict": "adequate",
            "evidence_reference": "fixture-evidence-private",
            "criticality": "routine",
            "disagreement": True,
            "disposition": "Reviewed the learner's exact attempt.",
            "corrected_raw_score": 7,
        }
    }
    receipt = run_pilot(source, selected, replies, audits=audits, use_geval=True)
    assert receipt == run_pilot(
        source, selected, replies, audits=audits, use_geval=True
    )
    assert [attempt["raw"] for attempt in receipt["attempts"]] == replies
    assert all(
        attempt["wire_request"]["schema"]["properties"]["score"]["maximum"] == 10
        for attempt in receipt["attempts"]
    )
    assert receipt["rows"][2]["raw_result"]["score"] == 6.5
    assert receipt["rows"][2]["owner_audit"]["corrected_normalized_score"] == 0.7

    report = project_semantic_report(receipt)
    assert report["dimensions"]["relevance"]["mean_score"] == 0.2
    assert report["dimensions"]["pedagogy"]["mean_score"] == 0.65
    assert report["dimensions"]["graph"]["mean_score"] == 0.8
    assert report["rows"][2]["corrected_normalized_score"] == 0.7
    for attempt in receipt["attempts"]:
        prompt = attempt["wire_request"]["messages"][0]["content"]
        assert "an integer between" not in prompt
        assert "which may be fractional" in prompt
        assert "0:" in prompt and "2:" in prompt and "5:" in prompt
        assert "8:" in prompt and "10:" in prompt
    encoded = json.dumps(report)
    assert "fixture-owner-private" not in encoded
    assert "fixture-evidence-private" not in encoded
    assert "The delivered answer" not in encoded
    assert "wire_request" not in encoded
    assert "locator" not in encoded

    boundary = {**selected, "rows": selected["rows"][:1]}
    maximum = run_pilot(source, boundary, [_reply(10)], use_geval=True)
    assert maximum["rows"][0]["raw_result"]["normalized_score"] == 1
    invalid = run_pilot(source, boundary, [_reply(True)], use_geval=True)
    assert invalid["rows"][0]["reason"] == "invalid_response"
    assert invalid["offline_reservations"] == 1


def test_report_comparison_withholds_changed_controls_and_unavailable_rows(saved_text):
    from backend.evaluation.semantic_scoring import (
        compare_semantic_reports,
        project_semantic_report,
    )

    source, _ = saved_text
    selected = _continuous_plan(
        saved_text,
        selection(saved_text, "relevance"),
        selection(saved_text, "continuity"),
    )
    left = project_semantic_report(run_pilot(source, selected, [_reply(4)]))
    right = project_semantic_report(run_pilot(source, selected, [_reply(8)]))
    result = compare_semantic_reports(left, right)
    assert result["matched"] == 1
    assert result["pairs"][0]["delta"] == 0.4
    assert result["withheld"][0]["reason"] == "row_grade_unavailable"
    assert left["dimensions"]["continuity"]["eligible"] == 0
    assert left["dimensions"]["continuity"]["met_fraction"] is None
    right["judge_identity"] = "different"
    with pytest.raises(ValueError, match="identical grading controls"):
        compare_semantic_reports(left, right)
