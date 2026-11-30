"""Collect and reread learner-task fixtures without initializing provider clients."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field

from backend.evaluation.evaluation_reporting import (
    TASK_RUN_CHECKPOINT,
    _hash_file,
    _write_json,
    register_completed_run,
)
from backend.evaluation.learner_tasks import (
    CASE_DIR,
    SCENARIOS,
    Observation,
    Population,
    StrictModel,
    Submission,
    TaskSuite,
    Turn,
    load_task_suite,
    make_submission,
    response_statements,
    runtime_scenarios,
    score_turn,
    text_digest,
)
from backend.evaluation.runtime_evaluation import RuntimeRecord, RuntimeUsage
from backend.workflows.presentation import (
    GraphArtifact,
    GraphEdge,
    GraphNode,
    Message,
    ResponseEvidence,
    ResponseSource,
)

OBSERVATIONS = "task_observations.json"
SUMMARY = "task_summary.json"
FIXTURES = CASE_DIR / "scripted_responses.json"
FIXED_TIME = "2000-01-01T00:00:00Z"
StopReason = Literal[
    "prior_delivery_unavailable",
    "no_matching_prior_delivery_branch",
    "execution_interrupted",
    "unsupported_scripted_branch",
]


class UnsupportedScriptedBranch(ValueError):
    """A selected learner prompt has no independently authored response fixture."""


class TaskRun(StrictModel):
    schema_version: Literal["learner-task-run-v1"] = "learner-task-run-v1"
    evidence_population: Population
    contract_sha256: str
    fixture_sha256: str
    status: Literal["collecting", "interrupted", "collected"] = "collecting"
    observations: list[Observation] = Field(default_factory=list)
    in_flight: Submission | None = None
    stops: dict[str, StopReason] = Field(default_factory=dict)


def contract_digest(suite: TaskSuite) -> str:
    return text_digest(suite.model_dump_json() + "\n" + _hash_file(SCENARIOS))


def displayed_messages(observation: Observation) -> list[Message]:
    submission = observation.submission
    prompt = Message(
        session_id=submission.session_id,
        turn_id=submission.presentation_turn_id,
        dom_id=f"message-{submission.presentation_turn_id.replace('-', '')}",
        role="user",
        content=submission.input.user_message,
        agent="",
        timestamp=FIXED_TIME,
    )
    return [prompt, observation.response] if observation.response else [prompt]


def scripted_turn(
    suite: TaskSuite, turn: Turn, submission: Submission, fixtures=None
) -> Observation:
    if fixtures is None:
        fixtures = json.loads(FIXTURES.read_bytes())
    outputs = fixtures[turn.id]
    fixture = outputs.get(
        "default" if submission.branch == "initial" else submission.branch
    )
    if fixture is None:
        raise UnsupportedScriptedBranch("selected branch has no scripted response")
    identity = {
        "session_id": submission.session_id,
        "turn_id": submission.presentation_turn_id,
    }
    response = artifact = grounding = None
    sources = [
        ResponseSource.model_validate(item) for item in fixture.get("sources", [])
    ]
    source_ids = [source.source_id for source in sources]
    if content := fixture.get("text"):
        response_id = uuid4()
        evidence = ResponseEvidence(sources=sources) if "sources" in fixture else None
        response = Message(
            **identity,
            role="assistant",
            response_id=str(response_id),
            dom_id=f"message-{response_id.hex}",
            content=content,
            agent=fixture["agent"],
            timestamp=FIXED_TIME,
            evidence=evidence,
        )
        if evidence is not None:
            claims = []
            for statement in response_statements(response):
                supporting_ids = [
                    key
                    for key in source_ids
                    if key in suite.references
                    and statement in suite.references[key].statements
                ]
                claims.append(
                    {
                        "statement": statement,
                        "source_ids": supporting_ids,
                        "verdict": "supported" if supporting_ids else "unsupported",
                    }
                )
            grounding = {
                "status": "graded",
                "response_id": response.response_id,
                "response_sha256": text_digest(content),
                "evidence_sha256": text_digest(evidence.model_dump_json()),
                "claims": claims,
            }
    if graph := fixture.get("graph"):
        artifact = GraphArtifact(
            **identity,
            artifact_id=str(uuid4()),
            title=graph["title"],
            timestamp=FIXED_TIME,
            nodes=[GraphNode(id=label, label=label) for label in graph["nodes"]],
            edges=[
                GraphEdge.from_relationship(
                    source, predicate, target, synthetic=False, evidence_source_ids=keys
                )
                for source, predicate, target, keys in graph["edges"]
            ],
            sources=sources,
        )
    runtime = RuntimeRecord(
        scenario_id=turn.id,
        scenario_version=1,
        run_id=submission.thread_id,
        source_mode="scripted",
        input=submission.input,
        usage=RuntimeUsage(
            provider_attempts=0, retries=0, usage_method="no_provider_dispatch"
        ),
        **fixture["runtime"],
    )
    return Observation(
        submission=submission,
        population="scripted_benchmark",
        runtime=runtime,
        delivery_capture="captured",
        local_result_count=fixture.get("local_result_count"),
        local_result_relevance=fixture.get("local_result_relevance"),
        response=response,
        artifact=artifact,
        grounding=grounding,
    )


def summarize_run(suite: TaskSuite, run: TaskRun) -> dict:
    if run.contract_sha256 != contract_digest(suite):
        raise ValueError("saved run uses a different learner contract")
    expectations = runtime_scenarios(suite)
    observations = {item.submission.turn_id: item for item in run.observations}
    planned_ids = set(expectations)
    if (
        len(observations) != len(run.observations)
        or not observations.keys() <= planned_ids
        or not run.stops.keys() <= planned_ids - observations.keys()
        or (
            run.in_flight
            and (
                run.status == "collected"
                or run.in_flight.turn_id not in planned_ids - observations.keys()
            )
        )
        or any(
            item.population != run.evidence_population for item in observations.values()
        )
    ):
        raise ValueError("invalid task observation population or identity")
    threads, sessions, presentation_turns = set(), set(), set()
    turn_rows, task_rows = [], []
    for task in suite.tasks:
        messages, prior, session, missing_seen = [], None, None, False
        verdicts = []
        for turn in task.turns:
            observation = observations.get(turn.id)
            if observation is None:
                interrupted = bool(run.in_flight and run.in_flight.turn_id == turn.id)
                if interrupted and (
                    missing_seen
                    or run.in_flight
                    != make_submission(
                        suite,
                        task,
                        turn,
                        messages,
                        prior,
                        session or run.in_flight.session_id,
                        identities=run.in_flight,
                    )
                ):
                    raise ValueError(
                        "interrupted submit does not follow the saved episode"
                    )
                missing_seen = True
                turn_rows.append(
                    {
                        "task_id": task.id,
                        "turn_id": turn.id,
                        "verdict": "interrupted" if interrupted else "missing",
                        "reason": run.stops.get(
                            turn.id,
                            "interrupted_before_checkpoint"
                            if interrupted
                            else "run_interrupted_before_submit"
                            if run.status == "interrupted"
                            else "not_submitted",
                        ),
                    }
                )
                continue
            actual = observation.submission
            if (
                missing_seen
                or actual.thread_id in threads
                or actual.presentation_turn_id in presentation_turns
                or (session is None and actual.session_id in sessions)
            ):
                raise ValueError(
                    "saved task observations do not form isolated episode prefixes"
                )
            expected = make_submission(
                suite,
                task,
                turn,
                messages,
                prior,
                session or actual.session_id,
                identities=actual,
            )
            if actual != expected:
                raise ValueError(
                    "saved observation has inconsistent input or prior-delivery binding"
                )
            session = actual.session_id
            sessions.add(session)
            threads.add(actual.thread_id)
            presentation_turns.add(actual.presentation_turn_id)
            messages.extend(displayed_messages(observation))
            prior = observation
            result = score_turn(suite, turn, observation, expectations[turn.id])
            verdicts.append(result.verdict)
            turn_rows.append(result.model_dump(mode="json"))
        task_verdict = (
            "fail"
            if "fail" in verdicts
            else "missing"
            if not verdicts
            else "partial"
            if len(verdicts) < len(task.turns)
            else "unscorable"
            if "unscorable" in verdicts
            else "pass"
        )
        task_rows.append(
            {
                "task_id": task.id,
                "verdict": task_verdict,
                "completed_turns": len(verdicts),
                "planned_turns": len(task.turns),
            }
        )

    def coverage(rows):
        return {
            "passed": sum(row["verdict"] == "pass" for row in rows),
            "scored": sum(row["verdict"] in {"pass", "fail"} for row in rows),
            "planned": len(rows),
        }

    return {
        "schema_version": "learner-task-summary-v1",
        "suite_version": suite.version,
        "branch_policy": suite.branch_policy,
        "evidence_population": run.evidence_population,
        "response_origin": "scripted",
        "semantic_assessment": "scripted_only",
        "execution_boundary": "finalized_presentation_fixture",
        "fixture_controls": ["tool_observations", "response_and_artifact"],
        "collection_status": run.status,
        "tasks": coverage(task_rows),
        "turns": coverage(turn_rows),
        "task_results": task_rows,
        "turn_results": turn_rows,
    }


def run_task_benchmark(
    output: Path,
    *,
    suite: TaskSuite | None = None,
    execute: Callable[[TaskSuite, Turn, Submission], Observation] | None = None,
) -> dict:
    """Claim a fresh directory and checkpoint each finalized turn before the next submit."""
    suite = suite or load_task_suite()
    runtime_scenarios(suite)  # Validate inherited expectations before claiming output.
    fixture_bytes = FIXTURES.read_bytes()
    fixtures = json.loads(fixture_bytes)
    population = "scripted_benchmark" if execute is None else "fault_injection"
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    checkpoint = output / TASK_RUN_CHECKPOINT
    run = TaskRun(
        evidence_population=population,
        contract_sha256=contract_digest(suite),
        fixture_sha256=text_digest(fixture_bytes.decode()),
    )

    def save():
        _write_json(checkpoint, run.model_dump(mode="json"))

    save()
    try:
        for task in suite.tasks:
            session, messages, prior = str(uuid4()), [], None
            for index, turn in enumerate(task.turns):
                submission = make_submission(
                    suite, task, turn, messages, prior, session
                )
                if submission is None:
                    for remaining in task.turns[index:]:
                        run.stops[remaining.id] = (
                            "prior_delivery_unavailable"
                            if prior.delivery_capture == "unavailable"
                            else "no_matching_prior_delivery_branch"
                        )
                    save()
                    break
                run.in_flight = submission
                save()
                try:
                    observation = (
                        execute(suite, turn, submission)
                        if execute
                        else scripted_turn(suite, turn, submission, fixtures)
                    )
                except UnsupportedScriptedBranch:
                    run.in_flight = None
                    for remaining in task.turns[index:]:
                        run.stops[remaining.id] = "unsupported_scripted_branch"
                    save()
                    break
                if observation.submission != submission:
                    raise ValueError(
                        "returned observation does not match submitted turn"
                    )
                observation = Observation.model_validate(
                    {**observation.model_dump(), "population": population}
                )
                run.observations.append(observation)
                run.in_flight = None
                save()
                messages.extend(displayed_messages(observation))
                prior = observation
    except (Exception, KeyboardInterrupt):
        run = TaskRun.model_validate_json(checkpoint.read_bytes())
        run.status = "interrupted"
        if run.in_flight:
            run.stops[run.in_flight.turn_id] = "execution_interrupted"
        save()
        raise

    run.status = "collected"
    summary = summarize_run(suite, run)
    _write_json(output / OBSERVATIONS, run.model_dump(mode="json"))
    _write_json(output / SUMMARY, summary)
    register_completed_run(
        output,
        run_kind="task_benchmark" if execute is None else "task_regression",
        invocation={"suite": suite.version, "evidence_population": population},
        configuration={
            "execution_boundary": summary["execution_boundary"],
            "response_origin": "scripted",
            "provider_attempts_authorized": 0,
            "search_attempts_authorized": 0,
            "judge_attempts_authorized": 0,
        },
        fixture_inputs={
            "contracts": run.contract_sha256,
            "fixtures": run.fixture_sha256,
            "branch_policy": suite.branch_policy,
            "population": population,
        },
        metadata={
            "evidence_population": population,
            "task_contract_sha256": run.contract_sha256,
            "artifact_sha256": {
                name: _hash_file(output / name) for name in (OBSERVATIONS, SUMMARY)
            },
        },
    )
    checkpoint.unlink()
    return {**summary, "registered": True}


def read_task_run(output: Path, suite: TaskSuite | None = None) -> dict:
    """Score an explicit saved run or checkpoint, with no execution or writes."""
    suite = suite or load_task_suite()
    canonical = output / OBSERVATIONS
    try:
        data = canonical.read_bytes()
    except FileNotFoundError:
        try:
            checkpoint = (output / TASK_RUN_CHECKPOINT).read_bytes()
        except FileNotFoundError:
            # Finalization can publish the canonical observations and remove the checkpoint.
            data = canonical.read_bytes()
        else:
            run = TaskRun.model_validate_json(checkpoint)
            return {**summarize_run(suite, run), "registered": False}
    manifest_path = output / "manifest.json"
    registered = manifest_path.is_file()
    if registered:
        manifest = json.loads(manifest_path.read_bytes())
        if (
            manifest.get("status") != "completed"
            or manifest.get("run_kind") not in {"task_benchmark", "task_regression"}
            or manifest.get("artifact_sha256", {}).get(OBSERVATIONS)
            != hashlib.sha256(data).hexdigest()
        ):
            raise ValueError("invalid task run registration")
        try:
            summary_digest = _hash_file(output / SUMMARY)
        except FileNotFoundError as exc:
            raise ValueError("saved task summary is missing") from exc
        if summary_digest != manifest["artifact_sha256"].get(SUMMARY):
            raise ValueError("saved task summary digest does not match manifest")
    run = TaskRun.model_validate_json(data)
    if registered and (
        run.status != "collected"
        or manifest.get("evidence_population") != run.evidence_population
    ):
        raise ValueError("task manifest does not match canonical observations")
    summary = summarize_run(suite, run)
    if registered and manifest["artifact_sha256"].get(SUMMARY) != text_digest(
        json.dumps(summary, indent=2, ensure_ascii=False)
    ):
        raise ValueError("saved task summary does not reproduce")
    return {**summary, "registered": registered}
