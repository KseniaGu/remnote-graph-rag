import os
import subprocess
import sys

import pytest

from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.request_guard import EvaluationGuardUnavailable
from scripts import run_wp3d_baseline as launcher


@pytest.fixture
def prompt_plan():
    _, selection = launcher.suite_selection(["local-explanation", "explain-to-map"])
    return {
        "schema_version": launcher.ANSWER_DEPTH_PLAN,
        "status": "reviewed",
        "caps": launcher.CAPS,
        "trial_id": "pair-1-v6",
        "analyst_prompt_version": "v6",
        "selection": selection,
        "capture_turn_ids": selection["turns"].copy(),
        "diagnostic_turn_ids": ["local-explanation.t1", "explain-to-map.t2"],
        "effective_controls": {"prompts": "1" * 64},
        "comparison": {
            "schema_version": "evaluation-comparison-declaration-v1",
            "kind": "runtime",
            "question": "Does adaptive answer depth improve delivery?",
            "treatment": {"field": "prompts", "left": "1" * 64, "right": "2" * 64},
        },
    }


def test_prompt_only_arms_bind_the_same_comparison(prompt_plan):
    _, selection, left = launcher.reviewed_selection(prompt_plan)
    _, _, right = launcher.reviewed_selection(
        prompt_plan
        | {
            "trial_id": "pair-1-v7",
            "analyst_prompt_version": "v7",
            "effective_controls": {"prompts": "2" * 64},
        }
    )
    assert left == right == content_sha256(prompt_plan["comparison"])
    assert selection["turns"] == [
        "local-explanation.t1",
        "explain-to-map.t1",
        "explain-to-map.t2",
        "explain-to-map.t3",
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"trial_id": "pair-1-v7"},
        {"analyst_prompt_version": "v4"},
        {"effective_controls": {"prompts": "2" * 64}},
        {"capture_turn_ids": ["local-explanation.t1"]},
        {"diagnostic_turn_ids": []},
    ],
)
def test_prompt_only_plan_rejects_unbound_selection_and_treatment(prompt_plan, change):
    with pytest.raises(EvaluationGuardUnavailable):
        launcher.reviewed_selection(prompt_plan | change)


def test_answer_depth_environment_adds_only_the_fixed_seed(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "37")
    default = launcher.environment()
    seeded = launcher.environment(launcher.ANSWER_DEPTH_PLAN)
    assert "PYTHONHASHSEED" not in default["environment"]
    assert seeded == default | {
        "environment": default["environment"] | {"PYTHONHASHSEED": "0"}
    }


@pytest.mark.parametrize(
    ("seed", "flags", "accepted"),
    [(None, [], False), ("1", [], False), ("0", ["-R"], False), ("0", [], True)],
)
def test_answer_depth_checks_effective_interpreter_startup(seed, flags, accepted):
    environment = dict(os.environ)
    environment.pop("PYTHONHASHSEED", None)
    if seed is not None:
        environment["PYTHONHASHSEED"] = seed
    result = subprocess.run(
        [
            sys.executable,
            *flags,
            "-c",
            "from scripts.run_wp3d_baseline import checked_answer_depth_startup; "
            "print(checked_answer_depth_startup())",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if accepted:
        assert result.returncode == 0, result.stderr
        assert "'hash_randomization': 0" in result.stdout
    else:
        assert result.returncode != 0
        assert "Analyst worker requires PYTHONHASHSEED=0 at interpreter startup" in (
            result.stderr
        )
