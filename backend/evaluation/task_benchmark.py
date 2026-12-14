"""Collect and reread learner-task fixtures without initializing provider clients."""

from __future__ import annotations

import hashlib
import json
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field

from backend.evaluation.application_judge_evidence import (
    AnalystCaptureUnavailable,
    verify_analyst_input,
)
from backend.evaluation.evaluation_reporting import (
    TASK_RUN_CHECKPOINT,
    _hash_file,
    _write_json,
    content_sha256,
    register_completed_run,
    require_private_evaluation_output,
)
from backend.evaluation.learner_tasks import (
    CASE_DIR,
    GENERATED_BRANCH_POLICY,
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
from backend.evaluation.request_guard import EvaluationGuard
from backend.evaluation.runtime_evaluation import RuntimeRecord, RuntimeUsage
from backend.utils.chat_limits import (
    EvaluationBudgetUnavailable,
    current_evaluation_budget,
)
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
SAVED_SUITE = "task_suite.json"
FIXTURES = CASE_DIR / "scripted_responses.json"
FIXED_TIME = "2000-01-01T00:00:00Z"
StopReason = Literal[
    "prior_delivery_unavailable",
    "no_matching_prior_delivery_branch",
    "execution_interrupted",
    "unsupported_scripted_branch",
    "provider_capacity_stop",
    "provider_provenance_stop",
]


class GeneratedTaskSetup(StrictModel):
    """Reviewed, private identities for an authorized application delivery adapter."""

    comparison_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    storage_snapshot: str
    storage_backend: Literal["local", "remote"]
    environment: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompts: str = Field(pattern=r"^[0-9a-f]{64}$")
    settings: str = Field(pattern=r"^[0-9a-f]{64}$")
    tools: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_semantics: str = Field(pattern=r"^[0-9a-f]{64}$")
    routing_policy: str = Field(pattern=r"^[0-9a-f]{64}$")
    verified_storage_manifest_sha256: list[str] = Field(min_length=1)
    cache_state: Literal["warm", "cold", "cached", "replayed"]
    timing_boundary: Literal["reflex_application", "reflex_browser"]
    task_ids: list[str] = Field(min_length=1)
    approved_review_turn_ids: list[str] = Field(default_factory=list)
    capture_retrieval_diagnostics: bool | None = None
    retrieval_diagnostic_turn_ids: list[str] | None = None
    baseline_controls: dict | None = None
    synthetic_application: bool = False
    comparison_fixture: bool = False

    @property
    def diagnostic_turn_ids(self) -> list[str]:
        if self.capture_retrieval_diagnostics is False:
            return []
        if self.retrieval_diagnostic_turn_ids is not None:
            return sorted(set(self.retrieval_diagnostic_turn_ids))
        return sorted(set(self.approved_review_turn_ids))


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
    return [
        prompt,
        *observation.earlier_responses,
        *([observation.response] if observation.response else []),
    ]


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

    generated = run.evidence_population == "generated_response"
    application_observed = generated or any(
        observation.runtime.provenance.get("timing_boundary") == "reflex_application"
        for observation in run.observations
    )
    return {
        "schema_version": "learner-task-summary-v1",
        "suite_version": suite.version,
        "branch_policy": suite.branch_policy,
        "evidence_population": run.evidence_population,
        "response_origin": "generated" if generated else "scripted",
        "semantic_assessment": "requires_reviewed_grades"
        if generated
        else "scripted_only",
        "execution_boundary": "finalized_application_presentation"
        if application_observed
        else "finalized_presentation_fixture",
        "fixture_controls": ["tool_observations"]
        if generated
        else ["tool_observations", "response_and_artifact"],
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
    generated_setup: GeneratedTaskSetup | None = None,
    private_scratch: Path | None = None,
) -> dict:
    """Claim a fresh directory and checkpoint each finalized turn before the next submit."""
    if suite is None:
        suite = load_task_suite()
        if generated_setup is not None:
            suite = suite.model_copy(update={"branch_policy": GENERATED_BRANCH_POLICY})
    if suite.mamba_concept_ids and (
        generated_setup is None
        or suite.mamba_concept_snapshot != generated_setup.storage_snapshot
    ):
        raise ValueError(
            "snapshot concept identities require their private generated snapshot"
        )
    runtime_scenarios(suite)  # Validate inherited expectations before claiming output.
    guard = current_evaluation_budget() if generated_setup is not None else None
    if generated_setup is not None:
        output = require_private_evaluation_output(
            output, private_scratch, synthetic=generated_setup.synthetic_application
        )
        if generated_setup.comparison_fixture and (
            private_scratch is None
            or not output.resolve().is_relative_to(private_scratch.resolve())
            or not private_scratch.is_dir()
            or stat.S_IMODE(private_scratch.stat().st_mode) & 0o077
        ):
            raise ValueError("comparison fixtures require private scratch")
        if (
            execute is None
            or not isinstance(guard, EvaluationGuard)
            or not guard.active
            or guard.max_web_attempts != 0
            or guard.total_attempts != 0
        ):
            raise EvaluationBudgetUnavailable(
                "generated tasks require a fresh active zero-search evaluation guard and a delivery adapter"
            )
        fixtures = None
        fixture_digest = generated_setup.tools
        population = (
            "fault_injection"
            if generated_setup.synthetic_application
            else "generated_response"
        )
        if not set(generated_setup.task_ids) <= {task.id for task in suite.tasks}:
            raise ValueError("unknown task in generated evaluation selection")
        selected_turns = {
            turn.id
            for task in suite.tasks
            if task.id in generated_setup.task_ids
            for turn in task.turns
        }
        if not set(generated_setup.approved_review_turn_ids) <= selected_turns:
            raise ValueError(
                "private review approval names a turn outside the selected tasks"
            )
        if not set(generated_setup.diagnostic_turn_ids) <= set(
            generated_setup.approved_review_turn_ids
        ):
            raise ValueError("retrieval diagnostics require approved review turns")
        if generated_setup.baseline_controls is not None and (
            set(generated_setup.approved_review_turn_ids) != selected_turns
            or suite.branch_policy != GENERATED_BRANCH_POLICY
        ):
            raise ValueError(
                "baseline controls require v5 and private capture of all selected turns"
            )
        if (
            generated_setup.capture_retrieval_diagnostics
            and not generated_setup.approved_review_turn_ids
        ):
            raise ValueError("retrieval diagnostics require approved review turns")
    else:
        fixture_bytes = FIXTURES.read_bytes()
        fixtures = json.loads(fixture_bytes)
        fixture_digest = hashlib.sha256(fixture_bytes).hexdigest()
        population = "scripted_benchmark" if execute is None else "fault_injection"
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    checkpoint = output / TASK_RUN_CHECKPOINT
    run = TaskRun(
        evidence_population=population,
        contract_sha256=contract_digest(suite),
        fixture_sha256=fixture_digest,
    )

    def save():
        _write_json(checkpoint, run.model_dump(mode="json"))

    if suite.branch_policy != "prior-delivery-v3":
        _write_json(output / SAVED_SUITE, suite.model_dump(mode="json"))
    save()
    try:
        for task in suite.tasks:
            if generated_setup is not None and task.id not in generated_setup.task_ids:
                continue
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
                attempts_before = guard.total_attempts if guard is not None else 0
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
                actual_submit = observation.submission
                expected_submit = submission
                if guard is not None:
                    expected_submit = submission.model_copy(
                        update={
                            "presentation_turn_id": actual_submit.presentation_turn_id,
                            "thread_id": actual_submit.thread_id,
                        }
                    )
                if actual_submit != expected_submit:
                    raise ValueError(
                        "returned observation does not match submitted turn"
                    )
                if guard is not None and (
                    observation.population != population
                    or observation.runtime.usage.provider_attempts
                    != guard.total_attempts - attempts_before
                    or observation.delivery_capture != "captured"
                ):
                    raise EvaluationBudgetUnavailable(
                        "generated delivery or reservation accounting could not be reconciled"
                    )
                observation = Observation.model_validate(
                    {**observation.model_dump(), "population": population}
                )
                run.observations.append(observation)
                run.in_flight = None
                if guard is not None and any(
                    failure.code
                    in {"ai_service_capacity", "provider_capacity", "http_429"}
                    for failure in observation.runtime.failures
                ):
                    for remaining in task.turns[index + 1 :]:
                        run.stops[remaining.id] = "provider_capacity_stop"
                    save()
                    raise EvaluationBudgetUnavailable(
                        "generated run stopped at provider capacity"
                    )
                if guard is not None and any(
                    failure.code
                    in {"provider_serving_mismatch", "provider_accounting_mismatch"}
                    for failure in observation.runtime.failures
                ):
                    for remaining in task.turns[index + 1 :]:
                        run.stops[remaining.id] = "provider_provenance_stop"
                    save()
                    raise EvaluationBudgetUnavailable(
                        "generated run stopped at provider provenance or accounting"
                    )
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
    metadata = {
        "evidence_population": population,
        "task_contract_sha256": run.contract_sha256,
        "artifact_sha256": {
            name: _hash_file(output / name) for name in (OBSERVATIONS, SUMMARY)
        },
    }
    if suite.branch_policy == GENERATED_BRANCH_POLICY:
        metadata["artifact_sha256"][SAVED_SUITE] = _hash_file(output / SAVED_SUITE)
    if generated_setup is not None:
        metadata.update(
            _write_generated_comparison_inputs(
                output, suite, run, summary, generated_setup
            )
        )
        metadata["artifact_sha256"].update(
            {
                name: _hash_file(output / name)
                for name in ("runtime_records.jsonl", "case_results.jsonl")
            }
        )
    register_completed_run(
        output,
        run_kind="live"
        if generated_setup is not None
        else "task_benchmark"
        if execute is None
        else "task_regression",
        invocation={"suite": suite.version, "evidence_population": population},
        configuration={
            "execution_boundary": summary["execution_boundary"],
            "response_origin": summary["response_origin"],
            "provider_attempts_authorized": guard.max_attempts
            if guard is not None
            else 0,
            "search_attempts_authorized": 0,
            "judge_attempts_authorized": 0,
            **({"evaluation_guard": guard.provenance()} if guard is not None else {}),
        },
        fixture_inputs={
            "contracts": run.contract_sha256,
            "fixtures": run.fixture_sha256,
            "branch_policy": suite.branch_policy,
            "population": population,
        },
        metadata=metadata,
    )
    checkpoint.unlink()
    return {**summary, "registered": True}


def _write_generated_comparison_inputs(output, suite, run, summary, setup):
    """Project finalized task turns into the canonical runtime pairing inputs."""
    policy = content_sha256(suite.branch_policy)
    scores = {row["turn_id"]: row for row in summary["turn_results"]}
    with (
        (output / "runtime_records.jsonl").open("x", encoding="utf-8") as records,
        (output / "case_results.jsonl").open("x", encoding="utf-8") as cases,
    ):
        for observation in run.observations:
            submit = observation.submission
            score = scores[submit.turn_id]
            runtime = observation.runtime.model_dump(mode="json")
            rendered_evidence = (
                observation.response.evidence.model_dump(mode="json")
                if observation.response and observation.response.evidence
                else None
            )
            admitted_evidence = (
                observation.admitted_response_evidence
                if runtime["provenance"].get("timing_boundary") == "reflex_application"
                else rendered_evidence
            )
            graph_evidence = (
                [
                    source.model_dump(mode="json")
                    for source in observation.artifact.sources
                ]
                if observation.artifact
                else None
            )
            runtime["provenance"].update(
                evidence_population=observation.population,
                episode_branch={
                    "task": submit.task_id,
                    "branch": submit.branch,
                    "policy_sha256": policy,
                    "response_dependent": submit.source_turn_id is not None,
                    "scoring_intent_sha256": content_sha256(
                        [run.contract_sha256, submit.turn_id, submit.branch]
                    ),
                },
                delivery_sha256=content_sha256(
                    [
                        observation.response.model_dump(mode="json")
                        if observation.response
                        else None,
                        observation.artifact.model_dump(mode="json")
                        if observation.artifact
                        else None,
                    ]
                ),
                admitted_evidence_sha256=content_sha256(
                    [admitted_evidence, graph_evidence]
                ),
                task_observation_sha256=content_sha256(
                    observation.model_dump(mode="json")
                ),
            )
            if runtime["provenance"].get("timing_boundary") == "reflex_application":
                approved = submit.turn_id in setup.approved_review_turn_ids
                reference = {
                    "availability": "unavailable" if approved else "unapproved"
                }
                if approved:
                    try:
                        if verified := verify_analyst_input(observation):
                            reference = verified.reference
                    except AnalystCaptureUnavailable as exc:
                        reference["reason"] = str(exc)
                runtime["provenance"]["application_judge_evidence"] = reference
                if setup.baseline_controls is not None:
                    review = observation.private_review or {}
                    runtime["provenance"]["delivery_evidence_status"] = {
                        "analyst_input": reference["availability"],
                        "admitted_response": review.get("admitted_evidence", {}).get(
                            "availability", "unavailable"
                        ),
                        "graph": review.get("rendered_artifacts", {}).get(
                            "availability", "unavailable"
                        )
                        if observation.artifact
                        else "not_applicable",
                    }
            records.write(json.dumps(runtime, ensure_ascii=False) + "\n")
            cases.write(
                json.dumps(
                    {
                        **{
                            key: runtime[key]
                            for key in (
                                "run_id",
                                "scenario_id",
                                "scenario_version",
                                "repetition",
                                "source_mode",
                            )
                        },
                        "passed": {"pass": True, "fail": False}.get(score["verdict"]),
                        "checks": score["checks"],
                        "failure_types": [
                            failure.code for failure in observation.runtime.failures
                        ],
                        "metrics": score["native_metrics"],
                    }
                )
                + "\n"
            )
    controls = setup.model_dump(
        exclude={
            "comparison_plan_sha256",
            "storage_snapshot",
            "storage_backend",
            "task_ids",
            "approved_review_turn_ids",
            "capture_retrieval_diagnostics",
            "retrieval_diagnostic_turn_ids",
            "baseline_controls",
            "synthetic_application",
            "comparison_fixture",
        }
    )
    selected_tasks = [task for task in suite.tasks if task.id in setup.task_ids]
    planned_turns = [turn.id for task in selected_tasks for turn in task.turns]
    controls.update(
        branch_policy=policy,
        offered_concurrency=1,
        case_set=content_sha256(planned_turns),
    )
    diagnostic_turn_ids = setup.diagnostic_turn_ids
    controls["retrieval_diagnostics"] = content_sha256(diagnostic_turn_ids)
    return {
        **(
            {
                "baseline_controls": setup.baseline_controls,
                "planned_task_ids": [task.id for task in selected_tasks],
                "planned_turn_ids": planned_turns,
            }
            if setup.baseline_controls is not None
            else {}
        ),
        "scenario_contract_sha256": run.contract_sha256,
        "comparison_plan_sha256": setup.comparison_plan_sha256,
        "comparison_controls": controls,
        "storage_snapshot": setup.storage_snapshot,
        "storage_backend": setup.storage_backend,
        "comparison_fixture": setup.synthetic_application or setup.comparison_fixture,
        "application_review_turns": sorted(set(setup.approved_review_turn_ids)),
        "retrieval_diagnostics": {
            "mode": "enabled" if diagnostic_turn_ids else "disabled",
            "turn_ids": diagnostic_turn_ids,
        },
    }


def _saved_suite(
    output: Path, suite: TaskSuite | None = None
) -> tuple[TaskSuite, bytes | None]:
    try:
        payload = (output / SAVED_SUITE).read_bytes()
    except FileNotFoundError:
        payload = None
    return suite or (
        TaskSuite.model_validate_json(payload)
        if payload is not None
        else load_task_suite()
    ), payload


def _verify_saved_suite(suite, payload, manifest):
    suite_digest = manifest.get("artifact_sha256", {}).get(SAVED_SUITE)
    if suite_digest is not None and (
        payload is None or hashlib.sha256(payload).hexdigest() != suite_digest
    ):
        raise ValueError("saved task suite digest does not match manifest")
    if suite.branch_policy == GENERATED_BRANCH_POLICY and suite_digest is None:
        raise ValueError(
            "generated architecture policy requires a registered task suite"
        )


def registered_task_suite(output: Path, manifest: dict) -> TaskSuite:
    """Resolve the finalized run's task contract, including older v3 and v4 suites."""
    suite, payload = _saved_suite(output)
    _verify_saved_suite(suite, payload, manifest)
    if contract_digest(suite) != manifest.get("task_contract_sha256"):
        raise ValueError(
            "saved task suite does not match the registered learner contract"
        )
    return suite


def read_task_run(output: Path, suite: TaskSuite | None = None) -> dict:
    """Score an explicit saved run or checkpoint, with no execution or writes."""
    suite, saved_suite = _saved_suite(output, suite)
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
        _verify_saved_suite(suite, saved_suite, manifest)
        if (
            manifest.get("status") != "completed"
            or manifest.get("run_kind")
            not in {"task_benchmark", "task_regression", "live"}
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
