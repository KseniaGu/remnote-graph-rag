import pytest

from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.request_guard import EvaluationGuardUnavailable
from scripts import run_wp3d_baseline as launcher

TASK_IDS = ["local-explanation", "local-comparison", "explain-to-map"]
TURN_IDS = [
    "local-explanation.t1",
    "local-comparison.t1",
    "explain-to-map.t1",
    "explain-to-map.t2",
    "explain-to-map.t3",
]


def test_candidate_selects_complete_tasks_from_the_frozen_suite():
    full_suite, full_selection = launcher.suite_selection()
    suite, selection = launcher.suite_selection(TASK_IDS)

    assert suite == full_suite
    assert selection == {
        "contract_sha256": full_selection["contract_sha256"],
        "tasks": TASK_IDS,
        "turns": TURN_IDS,
    }


@pytest.mark.parametrize(
    "task_ids",
    [[], [TURN_IDS[0]], TASK_IDS[::-1], TASK_IDS + TASK_IDS[:1]],
)
def test_candidate_rejects_empty_partial_reordered_or_duplicate_tasks(task_ids):
    with pytest.raises(EvaluationGuardUnavailable, match="whole tasks in suite order"):
        launcher.suite_selection(task_ids)


def candidate_plan(selection):
    retrieval = {
        "sha256": "1" * 64,
        "analyst_variant": "optimized",
        "visualizer_variant": "optimized",
        "reranker": "disabled",
    }
    return {
        "schema_version": "wp3d-analyst-candidate-plan-v1",
        "status": "reviewed",
        "caps": launcher.CAPS,
        "selection": selection,
        "capture_turn_ids": selection["turns"],
        "diagnostic_turn_ids": [
            turn for turn in launcher.DIAGNOSTIC_TURNS if turn in TURN_IDS
        ],
        "effective_controls": {"retrieval_configuration": retrieval},
        "comparison": {
            "schema_version": "evaluation-comparison-declaration-v2",
            "kind": "runtime",
            "question": "Does optimized Analyst retrieval improve delivery?",
            "contract_sha256": selection["contract_sha256"],
            "candidate_task_ids": TASK_IDS.copy(),
            "treatment": {
                "field": "retrieval_configuration",
                "left": "2" * 64,
                "right": content_sha256(retrieval),
            },
            "baseline": {"manifest_sha256": "3" * 64, "artifacts": {}},
        },
    }


def test_reviewed_candidate_has_a_distinct_comparison_plan():
    suite, selection = launcher.suite_selection(TASK_IDS)
    plan = candidate_plan(selection)

    assert launcher.reviewed_selection(plan) == (
        suite,
        selection,
        content_sha256(plan["comparison"]),
    )
    assert content_sha256(plan["comparison"]) != content_sha256(plan)


@pytest.mark.parametrize("changed", ["treatment", "selection", "diagnostics", "schema"])
def test_candidate_rejects_unbound_controls(changed):
    _, selection = launcher.suite_selection(TASK_IDS)
    plan = candidate_plan(selection)
    if changed == "treatment":
        plan["comparison"]["treatment"]["right"] = "4" * 64
    elif changed == "selection":
        plan["comparison"]["candidate_task_ids"].pop()
    elif changed == "diagnostics":
        plan["diagnostic_turn_ids"] = []
    else:
        plan["schema_version"] = "wp3d-full-baseline-plan-v1"

    with pytest.raises(EvaluationGuardUnavailable):
        launcher.reviewed_selection(plan)
