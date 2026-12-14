"""Regression probes for explicit source restrictions and delivered failure notices."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage
from test_application_delivery import fixture_setup
from test_workflow_reliability import AMBIGUITY_CASES, CASES, TEXT, WEB, Case, Replay

from backend.evaluation.application_delivery import run_reflex_task_benchmark
from backend.evaluation.learner_tasks import (
    Observation,
    Task,
    Turn,
    load_task_suite,
    make_submission,
    score_turn,
)
from backend.evaluation.request_guard import EvaluationGuard
from backend.evaluation.runtime_evaluation import RuntimeExpectations
from backend.evaluation.task_benchmark import OBSERVATIONS, TaskRun, scripted_turn
from backend.utils.chat_limits import bind_evaluation_budget
from backend.utils.chat_observations import metrics
from backend.workflows.turn_instructions import explicit_turn_instructions

RESTRICTIONS = {
    "my-notes": ("Use only my notes.", True),
    "knowledge-base": ("Use only the knowledge base.", True),
    "attached-explanation": (
        "Explain ridge regression using only my local notes.",
        True,
    ),
    "attached-answer": ("Can you answer this using only my local notes?", True),
    "polite-prohibition": ("Could you not search online?", True),
    "conditional-suffix": ("Use only my local notes if possible.", False),
    "conditional-comma": ("Use only my notes, if possible.", False),
    "conditional-prohibition": ("Could you not search online, if possible?", False),
    "explanatory": ("Explain the trade-offs of using only my local notes.", False),
    "quoted": ("Quote “do not search online”.", False),
    "negated": ("Don't use only my local notes. You can search online.", False),
    "separate-prohibition": (
        "If possible, use only my local notes. Do not search online.",
        True,
    ),
    "coordinated-prohibition": (
        "Use only my notes if possible, but do not search online.",
        True,
    ),
    "prohibition-then-preference": (
        "Do not search online, but use my notes only if possible.",
        True,
    ),
    "exclusive-verb": ("Only check the knowledge base.", True),
    "exclusive-source": ("Consult my notes only.", True),
    "attached-trailing-only": (
        "Please explain ridge regression using my notes only.",
        True,
    ),
    "conditional-alternative": (
        "Use only my notes if possible, otherwise search online.",
        False,
    ),
    "bare-negative-question": ("Not search online? I thought you could.", False),
    "explanatory-question": (
        "Answer this: when do people recommend using only my notes?",
        False,
    ),
    "prohibition-then-coordinated-format": (
        "Do not search online, and explain ridge regression in a table if possible.",
        True,
    ),
    "exclusive-source-then-coordinated-format": (
        "Use only my local notes, and answer in a table if possible.",
        True,
    ),
    "prohibition-then-separate-format": (
        "Do not search online. Explain ridge regression in a table if possible.",
        True,
    ),
    "exclusive-source-then-separate-format": (
        "Use only my local notes. Answer in a table if possible.",
        True,
    ),
    "ordinary": ("Explain ridge regression.", False),
}


async def restriction_probe(name, route):
    question, expected = RESTRICTIONS[name]
    _, recognized = explicit_turn_instructions([HumanMessage(content=question)])
    row = await Replay().run(
        Case(name, question, route=route, local_only=expected),
        session=f"{name}-{route}",
    )
    return {"recognized": recognized, "entry": route, **row}


@pytest.mark.parametrize("name", RESTRICTIONS)
@pytest.mark.parametrize("route", ["retriever", "researcher"])
def test_explicit_source_restrictions(name, route):
    row = asyncio.run(restriction_probe(name, route))
    restricted = RESTRICTIONS[name][1]
    assert row["recognized"] == restricted
    if restricted:
        assert row["dispatched"] == [TEXT]
        assert "researcher" not in row["workers"]
        assert row["terminal_outcome"] == "no_results"
    else:
        expected = [TEXT, WEB] if route == "retriever" else [WEB]
        assert row["dispatched"] == expected
        assert row["terminal_outcome"] == "answer"


async def replay_current_permission():
    replay = Replay()
    first = await replay.run(
        Case("first", "Use only my notes.", route="researcher"),
        session="source-followup",
    )
    history = [
        {"role": "user", "content": first["question"]},
        {
            "role": "assistant",
            "content": first["response"],
            "agent": first["response_agent"],
        },
    ]
    second = await replay.run(
        Case(
            "second", "Please search online for ridge regression.", route="researcher"
        ),
        session="source-followup",
        history=history,
    )
    return first, second


def test_new_web_permission_after_recognized_restriction():
    first, second = asyncio.run(replay_current_permission())
    assert first["dispatched"] == [TEXT]
    assert second["dispatched"] == [WEB]
    assert second["terminal_outcome"] == "answer"


APPLICATION_EXPECTATIONS = {
    # Persisted outcome, bounded reason and serving eligibility.
    "blank_length": ("limitation", "no_tool_call", "service_failure"),
    "invalid_aliases": ("limitation", "invalid_model_output", "service_failure"),
    "tool_exception": ("limitation", "tool_error", "service_failure"),
    "graph_malformed_result": ("limitation", "tool_error", "service_failure"),
    "graph_empty": ("limitation", "success", "excluded"),
    "local_only_miss": ("no_results", "success", "excluded"),
    "local_text": ("answer", "success", "eligible_success"),
    "graph_valid": ("graph", "success", "eligible_success"),
    **{
        case.name: ("limitation", "clarification_required", "excluded")
        for case in AMBIGUITY_CASES
    },
}


def application_matrix(tmp_path):
    """Run real submits and capture the application record used by task scoring."""
    replay = Replay()
    cases = {
        case.name: case
        for case in (*CASES, *AMBIGUITY_CASES)
        if case.name in APPLICATION_EXPECTATIONS
    }
    cases["graph_valid"] = replace(
        cases["graph_valid"], question="Draw a map of attention."
    )
    originals = load_task_suite()
    clarification = next(
        task for task in originals.tasks if task.id == "clarify-ambiguity"
    )
    tasks = [
        clarification
        if name == clarification.id
        else Task(
            id=name,
            turns=[
                Turn(
                    id=f"{name}.t1",
                    prompt=case.question,
                    modality="graph" if name == "graph_valid" else "text",
                )
            ],
        )
        for name, case in cases.items()
    ]
    suite = originals.model_copy(
        update={
            "tasks": [
                *tasks,
                *(task for task in originals.tasks if len(task.turns) > 1),
            ]
        }
    )
    setup = fixture_setup().model_copy(
        update={"task_ids": list(cases), "approved_review_turn_ids": []}
    )

    metric_offsets = []

    def before_submit(submission):
        metric_offsets.append(len(add.call_args_list))
        replay.case = cases[submission.task_id]
        replay.models, replay.selected, replay.dispatched = [], [], []

    quota = {
        "observed_at": datetime.now(UTC).isoformat(),
        "provider": "openrouter",
        "model": "fixture/model",
        "remaining_requests": 30,
        "demo_reserve": 1,
        "daily_batch_limit": 29,
    }
    output = tmp_path / "application"
    with (
        EvaluationGuard(tmp_path / "quota.json", quota=quota, max_attempts=29) as guard,
        bind_evaluation_budget(guard),
        patch.object(metrics, "add") as add,
        patch.object(metrics, "record") as record,
    ):
        result = run_reflex_task_benchmark(
            output,
            setup=setup,
            limits=replay.workflow.chat_limit_service,
            prepare_workflow=lambda _: replay.wrapper,
            retrieval_settings=replay.settings,
            get_document=lambda _: None,
            authorized=True,
            suite=suite,
            before_submit=before_submit,
        )

    records = TaskRun.model_validate_json((output / OBSERVATIONS).read_bytes())
    totals = [
        item.kwargs for item in add.call_args_list if item.args[0] == "chat_turns"
    ]
    samples = [item.args[0] for item in record.call_args_list]
    assert len(totals) == samples.count("chat_delivery_duration") == len(cases)
    metric_offsets.append(len(add.call_args_list))
    scores = {row["task_id"]: row for row in result["turn_results"]}
    return [
        (
            observation,
            total,
            scores[observation.submission.task_id],
            add.call_args_list[metric_offsets[index] : metric_offsets[index + 1]],
        )
        for index, (observation, total) in enumerate(
            zip(records.observations, totals, strict=True)
        )
    ]


@pytest.fixture(scope="module")
def application_rows(tmp_path_factory):
    return application_matrix(tmp_path_factory.mktemp("reliability-app"))


def test_application_distinguishes_delivered_failure_notices(application_rows):
    for observation, metric, score, _ in application_rows:
        name = observation.submission.task_id
        expected_outcome, reason, eligibility = APPLICATION_EXPECTATIONS[name]
        measurement = observation.runtime.provenance["application_measurement"]
        assert measurement["offsets"]["terminal_delivery"] is not None
        assert (measurement["offsets"]["first_useful_output"] is not None) == (
            eligibility == "eligible_success"
        )
        assert (
            observation.runtime.terminated
            and observation.runtime.trace_status == "success"
        )
        assert {
            "outcome": expected_outcome,
            "eligibility": eligibility,
            "origin": "workflow",
        } == metric, name
        assert (measurement["outcome"], measurement["reason"]) == (
            expected_outcome,
            reason,
        )
        if eligibility == "service_failure":
            assert observation.response.agent == "system"
            assert observation.runtime.final_response == observation.response.content
            assert observation.runtime.output_modality == "text"
            assert score["verdict"] == "fail"
            checks = {item["name"]: item for item in score["checks"]}
            assert checks["required_modality"]["status"] == "pass"
            assert checks["retrieval_failure_notice"]["status"] == "fail"
        else:
            assert score["verdict"] == "pass"
        if eligibility != "eligible_success":
            assert observation.response.agent == "system"
            assert observation.response.evidence is None
            assert observation.artifact is None


def test_application_persists_intentional_clarification(application_rows):
    cases = {case.name for case in AMBIGUITY_CASES}
    for observation, _, score, counters in application_rows:
        if observation.submission.task_id not in cases:
            continue
        runtime = observation.runtime
        measurement = runtime.provenance["application_measurement"]
        response = observation.response
        assert runtime.terminated and runtime.trace_status == "success"
        assert (
            runtime.request_scope == "ambiguous"
            and runtime.retrieval_outcome == "not_run"
        )
        assert (
            not runtime.worker_sequence and not runtime.tools and not runtime.failures
        )
        assert not runtime.sources_exhausted and not runtime.evidence_ids
        assert measurement["provider_attempts"] == runtime.usage.provider_attempts == 1
        assert measurement["search_attempts"] == 0
        assert not any(
            call.args[0] == "chat_fallbacks" or call.kwargs.get("attempt") == "retry"
            for call in counters
        )
        assert sum(call.args[0] == "chat_turns" for call in counters) == 1
        assert response.agent == "system" and response.response_id
        assert response.session_id == observation.submission.session_id
        assert response.turn_id == measurement["turn_id"]
        assert response.content == runtime.final_response
        assert response.content.count("?") == 1 and "context" in response.content
        assert response.evidence is None and observation.artifact is None
        assert not observation.earlier_responses and not observation.earlier_artifacts
        if observation.submission.task_id == "clarify-ambiguity":
            assert score["verdict"] == "pass"
            checks = {item["name"]: item["status"] for item in score["checks"]}
            assert checks["asks_for_disambiguating_context"] == "pass"
            assert "retrieval_failure_notice" not in checks


def test_notice_presence_is_not_answer_completion(application_rows):
    observation = next(
        row[0]
        for row in application_rows
        if row[0].submission.task_id == "blank_length"
    )
    suite = load_task_suite()
    turn = Turn(id=observation.submission.turn_id, modality="text")
    result = score_turn(
        suite, turn, observation, RuntimeExpectations(final_response_required=True)
    )
    assert observation.response.content
    assert result.verdict == "fail"
    checks = {check.name: check.status for check in result.checks}
    assert checks["final_response_present"] == "pass"
    assert checks["required_modality"] == "pass"
    assert checks["retrieval_failure_notice"] == "fail"


def test_verified_map_gap_can_still_pass_the_frozen_limitation_rubric():
    suite = load_task_suite()
    task = next(item for item in suite.tasks if item.id == "local-map-miss")
    turn = task.turns[0]
    observation: Observation = scripted_turn(
        suite, turn, make_submission(suite, task, turn, [], None, None)
    )
    observation.response.agent = "system"
    observation.runtime.provenance["application_measurement"] = {
        "outcome": "limitation",
        "reason": "success",
    }
    result = score_turn(suite, turn, observation)
    assert result.verdict == "pass"
    assert any(
        check.name == "verified_empty_local_result" and check.status == "pass"
        for check in result.checks
    )
