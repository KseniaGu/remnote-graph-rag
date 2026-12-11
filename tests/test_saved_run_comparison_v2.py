"""Exercise the controlled comparison with registered, private saved artifacts."""

import hashlib
import json

import pytest

from backend.evaluation.evaluation_reporting import (
    REPORT_SCHEMA_VERSION,
    content_sha256,
)
from backend.evaluation.learner_tasks import GENERATED_BRANCH_POLICY, load_task_suite
from backend.evaluation.saved_run_report import review_saved_case, write_report
from backend.evaluation.task_benchmark import contract_digest
from scripts.render_evaluation_report import render


def digest(name):
    return content_sha256(name)


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(folder, manifest):
    return {
        "manifest_sha256": file_digest(folder / "manifest.json"),
        "artifacts": {
            name: file_digest(folder / name) for name in manifest["artifact_sha256"]
        },
    }


def baseline_controls():
    return {
        "workflow_code": {
            "runtime_sha256": digest("runtime"),
            "source_archive_sha256": digest("archive"),
            "lock_sha256": digest("lock"),
        },
        "retrieval_configuration": {
            "sha256": digest("whole retrieval config baseline"),
            "analyst_variant": "legacy_vector_context",
            "visualizer_variant": "optimized",
            "reranker": "disabled",
        },
        "model_admission": digest("models and admission"),
        "embedder": {
            "method": "local_huggingface_tree_v1",
            "sha256": digest("encoder"),
            "parameters": {
                "device": "cpu",
                "dtype": "float32",
                "normalize": True,
                "dimensions": 384,
                "max_sequence": 256,
                "batch_size": 5,
            },
        },
        "snapshot_assets": {
            "manifest_sha256": [digest("storage")],
            "assets_sha256": digest("storage and reference assets"),
            "index_build_attestation": "unavailable",
        },
        "role_serving": {
            "orchestrator": {
                "configured_sha256": digest("configured one"),
                "observed_sha256": digest("observed one"),
            },
            "analyst": {
                "configured_sha256": digest("configured two"),
                "observed_sha256": digest("observed two"),
            },
        },
        "capture_contract": digest("measurement contract"),
    }


def fixed_attempt(role):
    route = {
        "role": role,
        "requested_model": "PRIVATE_FIXED_MODEL",
        "requested_upstream": "PRIVATE_FIXED_UPSTREAM",
        "require_parameters": True if role == "orchestrator" else None,
    }
    return {
        **route,
        "configured_sha256": digest(
            [
                "openrouter",
                route["requested_model"],
                route["requested_upstream"].casefold(),
                route["require_parameters"],
            ]
        ),
        "observed_model": route["requested_model"],
        "observed_upstream": route["requested_upstream"],
        "system_fingerprint": "PRIVATE_ORIGINAL_DEPLOYMENT",
        "observed_sha256": digest(
            [
                route["requested_upstream"].casefold(),
                route["requested_model"],
                "PRIVATE_ORIGINAL_DEPLOYMENT",
            ]
        ),
        "http_status": 200,
    }


def register_runtime(
    path, suite, selected, controls, *, plan=None, candidate=False, issue=None
):
    """Use the generated collector's registered artifact and projection shapes."""
    path.mkdir()
    policy = digest(suite.branch_policy)
    contract = contract_digest(suite)
    suite_json = suite.model_dump(mode="json")
    write_json(path / "task_suite.json", suite_json)
    tasks = [task for task in suite.tasks if task.id in selected]
    turns = [turn.id for task in tasks for turn in task.turns]
    baseline_only_detailed = [
        turn.id for task in tasks if task.id == "true-local-miss" for turn in task.turns
    ]
    diagnostic_turns = [turns[0]] if issue == "capture" else baseline_only_detailed
    records, results, observations, stops = [], [], [], {}
    for task in tasks:
        for i, turn in enumerate(task.turns):
            branch = "initial" if i == 0 else turn.branches[0].id
            if issue == "branch" and i == 1:
                branch = turn.branches[1].id
            roles = ["analyst"] if candidate else ["orchestrator", "analyst"]
            if i == 2:
                roles = []
            attempts = [
                {"role": role, **controls["role_serving"][role]} for role in roles
            ]
            if controls.get("serving_evidence_policy") == "fixed_route_v1":
                attempts = [fixed_attempt(role) for role in roles]
                if issue == "fixed_no_observation":
                    for attempt in attempts:
                        attempt.update(
                            observed_model=None,
                            observed_upstream=None,
                            system_fingerprint=None,
                            observed_sha256=None,
                        )
                if candidate and i == 0:
                    attempt = attempts[0]
                    if issue == "fixed_partial" or issue == "fixed_missing_pin":
                        attempt.update(
                            observed_model=None,
                            system_fingerprint=None,
                            observed_sha256=None,
                        )
                    elif issue == "fixed_no_fingerprint":
                        attempt.update(
                            system_fingerprint=None,
                            observed_sha256=digest(
                                [
                                    attempt["observed_upstream"].casefold(),
                                    attempt["observed_model"],
                                    None,
                                ]
                            ),
                        )
                    elif issue == "fixed_more_attempts":
                        attempts.append(attempt.copy())
                    elif issue == "fixed_contradiction":
                        attempt["observed_model"] = "PRIVATE_DIFFERENT_MODEL"
                        attempt["observed_sha256"] = None
                    elif issue == "fixed_upstream_contradiction":
                        attempt["observed_upstream"] = "PRIVATE_DIFFERENT_UPSTREAM"
                        attempt["observed_sha256"] = None
                    elif issue in ("fixed_new_deployment", "fixed_wrong_pin"):
                        attempt["system_fingerprint"] = "PRIVATE_NEW_DEPLOYMENT"
                        attempt["observed_sha256"] = digest(
                            [
                                attempt["observed_upstream"].casefold(),
                                attempt["observed_model"],
                                attempt["system_fingerprint"],
                            ]
                        )
                    elif issue == "fixed_missing_request":
                        del attempt["require_parameters"]
                    elif issue == "fixed_changed_request":
                        attempt["require_parameters"] = False
                    elif issue == "fixed_unreconciled":
                        attempt["availability"] = (
                            "reservation_without_observed_dispatch"
                        )
                    elif issue == "fixed_captured_contradiction":
                        attempt["availability"] = "serving_contradiction"
                    elif issue == "fixed_forged_observed":
                        attempt["observed_sha256"] = digest("unreconciled observation")
            provider_attempts = len(attempts)
            if issue == "fixed_extra_reservation" and candidate and i == 0:
                provider_attempts += 1
            if issue == "serving" and i == 0:
                attempts[0]["observed_sha256"] = digest("different upstream")
            if issue == "missing_serving" and i == 2:
                attempts = None
            record = {
                "run_id": f"private-observation-{turn.id}",
                "scenario_id": turn.id,
                "scenario_version": 1,
                "repetition": 1,
                "source_mode": "controlled_live",
                "input": {"user_message": "PRIVATE_CURRENT_INPUT"},
                "final_response": "PRIVATE_DELIVERED_RESPONSE",
                "usage": {"provider_attempts": provider_attempts},
                "evidence_capture_status": "captured",
                "provenance": {
                    "timing_boundary": "reflex_application",
                    "response_origin": "finalized_application_presentation",
                    "source_configuration_status": "verified",
                    "analyst_retrieval_mode": controls["retrieval_configuration"][
                        "analyst_variant"
                    ],
                    "visualizer_retrieval_mode": "optimized",
                    "application_measurement": {"offsets": {"terminal_delivery": 2}},
                    "retrieval_capture_mode": "detailed"
                    if turn.id in diagnostic_turns
                    else "ordinary",
                    "serving_attempts": attempts,
                },
            }
            if issue == "input" and i == 0:
                record["input"]["user_message"] = "PRIVATE_CHANGED_INPUT"
            observation = {
                "submission": {
                    "task_id": task.id,
                    "turn_id": turn.id,
                    "branch": branch,
                },
                "runtime": record,
                "population": "generated_response",
                "delivery_capture": "captured",
            }
            observations.append(observation)
            records.append(
                {
                    **record,
                    "provenance": {
                        **record["provenance"],
                        "evidence_population": "generated_response",
                        "episode_branch": {
                            "task": task.id,
                            "branch": branch,
                            "policy_sha256": policy,
                            "scoring_intent_sha256": digest(
                                [contract, turn.id, branch]
                            ),
                            "response_dependent": i > 0,
                        },
                        "delivery_sha256": digest([None, None]),
                        "admitted_evidence_sha256": digest([None, None]),
                        "task_observation_sha256": digest(observation),
                    },
                }
            )
            results.append(
                {
                    **{
                        key: record[key]
                        for key in (
                            "run_id",
                            "scenario_id",
                            "scenario_version",
                            "repetition",
                            "source_mode",
                        )
                    },
                    "passed": task.id == "explain-to-map" or candidate,
                    "metrics": {"tool_calls": int(candidate), "latency_seconds": 2},
                }
            )
    write_jsonl(path / "runtime_records.jsonl", records)
    write_jsonl(path / "case_results.jsonl", results)
    write_json(
        path / "task_observations.json",
        {
            "status": "collected",
            "contract_sha256": contract,
            "evidence_population": "generated_response",
            "observations": observations,
            "stops": stops,
        },
    )
    write_json(path / "task_summary.json", {})
    manifest = {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "run_kind": "live",
        "status": "completed",
        "run_id": path.name,
        "evaluation_fingerprint": "a" * 24,
        "scenario_contract_sha256": contract,
        "task_contract_sha256": contract,
        "planned_task_ids": selected,
        "planned_turn_ids": turns,
        "storage_backend": "local",
        "storage_snapshot": "fixture_manifest.json@sha256:" + digest("storage"),
        "comparison_controls": {
            **{
                key: digest(key)
                for key in (
                    "environment",
                    "prompts",
                    "tools",
                    "evidence_semantics",
                    "routing_policy",
                )
            },
            "case_set": digest(turns),
            "branch_policy": policy,
            "cache_state": "warm",
            "offered_concurrency": 1,
            "timing_boundary": "reflex_application",
            "verified_storage_manifest_sha256": [digest("storage")],
            "retrieval_diagnostics": digest(diagnostic_turns),
        },
        "retrieval_diagnostics": {
            "mode": "enabled" if diagnostic_turns else "disabled",
            "turn_ids": diagnostic_turns,
        },
        "baseline_controls": controls,
        "comparison_fixture": True,
        "artifact_sha256": {item.name: file_digest(item) for item in path.iterdir()},
    }
    if plan is not None:
        manifest["comparison_plan_sha256"] = plan
    if issue == "model_settings":
        controls["model_admission"] = digest("changed admission")
    if issue == "archive":
        controls["workflow_code"].pop("source_archive_sha256")
    if issue == "snapshot":
        controls["snapshot_assets"].pop("assets_sha256")
    if issue == "route":
        manifest["comparison_controls"]["routing_policy"] = digest("route changed")
    if issue == "outside_plan":
        manifest["planned_task_ids"] = ["not registered"]
    write_json(path / "manifest.json", manifest)
    return manifest


def comparison_document(
    tmp_path, field="workflow_code", issue=None, *, transfer_controls=None
):
    baseline, candidate, output = (
        tmp_path / name for name in ("baseline", "candidate", "out")
    )
    suite = load_task_suite().model_copy(
        update={"branch_policy": GENERATED_BRANCH_POLICY}
    )
    left, right = baseline_controls(), baseline_controls()
    if transfer_controls is not None:
        left.update(transfer_controls[0])
        right.update(transfer_controls[1])
    if issue and issue.startswith("fixed_"):
        for controls in (left, right):
            controls["serving_evidence_policy"] = "fixed_route_v1"
            controls["role_serving"] = {
                role: {
                    "configured_sha256": fixed_attempt(role)["configured_sha256"],
                    "observed_sha256": fixed_attempt(role)["observed_sha256"]
                    if issue in ("fixed_missing_pin", "fixed_wrong_pin")
                    else None,
                }
                for role in controls["role_serving"]
            }
        if issue == "fixed_mixed_policy":
            del right["serving_evidence_policy"]
    if field == "workflow_code":
        right[field].update(
            runtime_sha256=digest("workflow experiment"),
            source_archive_sha256=digest("experiment archive"),
        )
    else:
        right[field].update(
            sha256=digest("retrieval experiment"), analyst_variant="optimized"
        )
        if issue == "code":
            right["workflow_code"]["runtime_sha256"] = digest(
                "unplanned runtime change"
            )
        elif issue == "reranker":
            right[field]["reranker"] = "sentence_transformers"
    left_manifest = register_runtime(
        baseline, suite, [task.id for task in suite.tasks], left
    )
    plan = {
        "schema_version": "evaluation-comparison-declaration-v2",
        "kind": "runtime",
        "question": "PRIVATE_ORIGINAL_QUESTION",
        "contract_sha256": contract_digest(suite),
        "candidate_task_ids": ["explain-to-map"],
        "treatment": {
            "field": field,
            "left": digest(left[field]),
            "right": digest(right[field]),
        },
        "baseline": binding(baseline, left_manifest),
    }
    right_manifest = register_runtime(
        candidate,
        suite,
        plan["candidate_task_ids"],
        right,
        plan=digest(plan) if issue != "not_predeclared" else digest("another plan"),
        candidate=True,
        issue=issue,
    )
    declaration = tmp_path / "plan.json"
    candidate_binding = binding(candidate, right_manifest)
    write_json(declaration, {**plan, "candidate": candidate_binding})
    if issue == "edited_baseline":
        with (baseline / "case_results.jsonl").open("a") as handle:
            handle.write("\n")
    write_report([baseline, candidate], output, declaration_path=declaration)
    raw = (output / "comparison.json").read_bytes()
    assert b"PRIVATE_" not in raw
    assert b"PRIVATE_" not in (output / "comparison.md").read_bytes()
    return json.loads(raw), baseline


@pytest.mark.parametrize("field", ["workflow_code", "retrieval_configuration"])
def test_v2_predeclared_whole_episode_compares_to_full_baseline(tmp_path, field):
    report, baseline = comparison_document(tmp_path, field)
    comparison = report["comparison"]
    assert comparison["status"] == "paired"
    assert comparison["matched_cases"] == 3
    assert comparison["selection"]["baseline_omitted_turns"] == 17
    assert comparison["selection"]["candidate_unsubmitted_turns"] == 0
    assert comparison["metric_pairs"]["tool_calls"] == 3
    assert all(pair["deltas"]["tool_calls"] == 1 for pair in comparison["pairs"])
    assert report["runs"][0]["counts"]["passed"] == 3
    assert report["runs"][0]["counts"]["failed"] == 0
    assert len(report["runs"][0]["rows"]) == 20
    assert comparison["availability"]["index_build_attestation"] == "unavailable"
    locator = comparison["pairs"][0]["locators"][0]
    assert locator in render(report)
    assert (
        review_saved_case(baseline, locator)["execution"]["final_response"]
        == "PRIVATE_DELIVERED_RESPONSE"
    )


@pytest.mark.parametrize(
    ("issue", "reason"),
    [
        ("edited_baseline", "canonical_artifact_digest_mismatch"),
        ("not_predeclared", "comparison_plan_unverified"),
        ("archive", "workflow_code_unverified"),
        ("model_settings", "required_control_unverified_or_different"),
        ("route", "required_control_unverified_or_different"),
        ("snapshot", "storage_setup_unverified"),
        ("outside_plan", "registered_population_unverified"),
    ],
)
def test_v2_whole_arm_controls_fail_closed(tmp_path, issue, reason):
    report, _ = comparison_document(tmp_path, issue=issue)
    assert report["comparison"]["reason"] == reason
    assert not report["comparison"]["pairs"]


@pytest.mark.parametrize("field", ["workflow_code", "retrieval_configuration"])
def test_v2_application_pairs_under_matching_transfer_policy(tmp_path, field):
    policy = b'{"version":1,"literal":"PRIVATE_POLICY_LITERAL"}\n'
    transfer = {
        "transfer_policy_sha256": hashlib.sha256(policy).hexdigest(),
        "transfer_policy": json.loads(policy),
    }
    report, _ = comparison_document(
        tmp_path,
        field,
        issue="fixed_no_observation",
        transfer_controls=(transfer, transfer),
    )
    assert report["comparison"]["matched_cases"] == 3


@pytest.mark.parametrize(
    "problem",
    ["changed_bytes", "missing_baseline", "missing_candidate", "malformed", "null"],
)
def test_v2_application_withholds_deltas_without_matching_transfer_policy(
    tmp_path, problem
):
    policy = b'{"version":1,"literal":"PRIVATE_POLICY_LITERAL"}\n'
    first = second = {"transfer_policy_sha256": hashlib.sha256(policy).hexdigest()}
    if problem == "changed_bytes":
        second = {
            "transfer_policy_sha256": hashlib.sha256(policy.rstrip(b"\n")).hexdigest()
        }
    elif problem == "missing_baseline":
        first = {}
    elif problem == "missing_candidate":
        second = {}
    elif problem == "malformed":
        first = second = {"transfer_policy_sha256": "PRIVATE_MALFORMED_POLICY_DIGEST"}
    else:
        first = second = {"transfer_policy_sha256": None}
    report, _ = comparison_document(tmp_path, transfer_controls=(first, second))
    comparison = report["comparison"]
    assert comparison["reason"] == "transfer_policy_unverified_or_different"
    assert not comparison["pairs"]
    assert not comparison["metric_pairs"]


@pytest.mark.parametrize(
    ("issue", "index", "reason"),
    [
        ("input", 0, "input_identity_missing_or_different"),
        ("branch", 1, "episode_branch_incompatible"),
        ("serving", 0, "serving_identity_mismatch"),
        ("missing_serving", 2, "serving_identity_unverified"),
    ],
)
def test_v2_actual_inputs_branch_and_serving_gate_each_pair(
    tmp_path, issue, index, reason
):
    report, _ = comparison_document(tmp_path, issue=issue)
    pair = report["comparison"]["pairs"][index]
    assert pair["reason"] == reason
    assert not pair["deltas"]


@pytest.mark.parametrize(
    ("issue", "requested_attempts", "models", "upstreams", "fingerprints"),
    [
        ("fixed_no_observation", 1, 0, 0, 0),
        ("fixed_partial", 1, 0, 1, 0),
        ("fixed_no_fingerprint", 1, 1, 1, 0),
        ("fixed_more_attempts", 2, 2, 2, 2),
        ("fixed_missing_pin", 1, 0, 1, 0),
    ],
)
def test_v2_fixed_route_compares_verified_requests_with_observed_coverage(
    tmp_path, issue, requested_attempts, models, upstreams, fingerprints
):
    report, _ = comparison_document(tmp_path, issue=issue)
    comparison = report["comparison"]
    assert comparison["status"] == "paired"
    assert comparison["matched_cases"] == 3
    assert comparison["availability"]["serving_evidence_policy"] == "fixed_route_v1"
    pair = comparison["pairs"][0]
    assert pair["deltas"]["tool_calls"] == 1
    route = pair["serving_evidence"]
    assert route["hosted_variability"] == "uncontrolled"
    right = route["arms"][1]
    assert right == {
        "reserved_attempts": requested_attempts,
        "verified_request_attempts": requested_attempts,
        "observed_model_attempts": models,
        "observed_upstream_attempts": upstreams,
        "observed_fingerprint_attempts": fingerprints,
    }
    assert route["shared_fingerprint_roles"] == int(bool(fingerprints))
    row = next(
        row
        for row in report["runs"][1]["rows"]
        if row["locator"] == pair["locators"][1]
    )
    assert row["serving_evidence"] == right
    assert report["runs"][1]["rows"][2]["serving_evidence"]["reserved_attempts"] == 0


@pytest.mark.parametrize(
    ("issue", "reason"),
    [
        ("fixed_contradiction", "serving_identity_mismatch"),
        ("fixed_upstream_contradiction", "serving_identity_mismatch"),
        ("fixed_captured_contradiction", "serving_identity_mismatch"),
        ("fixed_new_deployment", "serving_deployment_mismatch"),
        ("fixed_wrong_pin", "serving_deployment_mismatch"),
        ("fixed_missing_request", "serving_identity_unverified"),
        ("fixed_changed_request", "serving_identity_unverified"),
        ("fixed_unreconciled", "serving_identity_unverified"),
        ("fixed_extra_reservation", "serving_identity_unverified"),
        ("fixed_forged_observed", "serving_identity_unverified"),
    ],
)
def test_v2_fixed_route_withholds_deltas_when_known_controls_fail(
    tmp_path, issue, reason
):
    report, _ = comparison_document(tmp_path, issue=issue)
    comparison = report["comparison"]
    pair = comparison["pairs"][0]
    assert pair["reason"] == reason
    assert not pair["deltas"]
    assert comparison["matched_cases"] == 2


def test_v2_fixed_route_incompatible_with_unmarked_strict_policy(tmp_path):
    report, _ = comparison_document(tmp_path, issue="fixed_mixed_policy")
    assert report["comparison"]["reason"] == "serving_evidence_policy_incompatible"
    assert not report["comparison"]["pairs"]


def compare_collected_episodes(
    tmp_path, *, baseline_stops=(), candidate_stops=(), issue=None
):
    from datetime import UTC, datetime

    from backend.evaluation.learner_tasks import Observation
    from backend.evaluation.request_guard import EvaluationGuard
    from backend.evaluation.task_benchmark import GeneratedTaskSetup, run_task_benchmark
    from backend.utils.chat_limits import bind_evaluation_budget

    tmp_path.chmod(0o700)
    scripted = tmp_path / "scripted"
    run_task_benchmark(scripted)
    fixtures = {
        row["submission"]["turn_id"]: Observation.model_validate(row)
        for row in json.loads((scripted / "task_observations.json").read_bytes())[
            "observations"
        ]
    }
    suite = load_task_suite().model_copy(
        update={"branch_policy": GENERATED_BRANCH_POLICY}
    )
    tasks = [task.id for task in suite.tasks]
    selected = [task for task in tasks if task in {"local-explanation", "resolve-term"}]
    first, second = baseline_controls(), baseline_controls()
    second["workflow_code"].update(
        runtime_sha256=digest("candidate runtime"),
        source_archive_sha256=digest("candidate archive"),
    )

    def collect(folder, selected_tasks, controls, stopped, plan=None):
        setup = GeneratedTaskSetup(
            comparison_plan_sha256=plan or digest("original baseline plan"),
            storage_snapshot="fixture_manifest.json@sha256:" + digest("storage"),
            storage_backend="local",
            environment=digest("environment"),
            prompts=digest("prompts"),
            settings=digest("settings"),
            tools=digest("tools"),
            evidence_semantics=digest("evidence_semantics"),
            routing_policy=digest("routing_policy"),
            verified_storage_manifest_sha256=[digest("storage")],
            cache_state="warm",
            timing_boundary="reflex_application",
            task_ids=selected_tasks,
            approved_review_turn_ids=[
                turn.id
                for task in suite.tasks
                if task.id in selected_tasks
                for turn in task.turns
            ],
            retrieval_diagnostic_turn_ids=["local-explanation.t1"],
            baseline_controls=controls,
            comparison_fixture=True,
        )

        def execute(_suite, _turn, submission):
            old = fixtures[submission.turn_id]
            ids = {
                "session_id": submission.session_id,
                "turn_id": submission.presentation_turn_id,
            }
            response = old.response.model_copy(update=ids) if old.response else None
            if response and submission.turn_id in stopped:
                response = response.model_copy(
                    update={"content": "An unrelated reply."}
                )
            artifact = old.artifact.model_copy(update=ids) if old.artifact else None
            runtime = old.runtime.model_copy(
                update={
                    "run_id": submission.thread_id,
                    "source_mode": "controlled_live",
                    "input": submission.input,
                    "final_response": response.content if response else "",
                    "usage": old.runtime.usage.model_copy(
                        update={"latency_seconds": 2.0}
                    ),
                    "provenance": {
                        "timing_boundary": "reflex_application",
                        "response_origin": "finalized_application_presentation",
                        "source_configuration_status": "verified",
                        "analyst_retrieval_mode": controls["retrieval_configuration"][
                            "analyst_variant"
                        ],
                        "visualizer_retrieval_mode": "optimized",
                        "application_measurement": {
                            "offsets": {"terminal_delivery": 2.0}
                        },
                        "retrieval_capture_mode": "detailed"
                        if submission.turn_id == "local-explanation.t1"
                        else "ordinary",
                        "serving_attempts": [],
                    },
                }
            )
            return old.model_copy(
                update={
                    "submission": submission,
                    "response": response,
                    "artifact": artifact,
                    "runtime": runtime,
                    "population": "generated_response",
                }
            )

        quota = {
            "observed_at": datetime.now(UTC).isoformat(),
            "provider": "openrouter",
            "model": "fixture/model",
            "remaining_requests": 2,
            "demo_reserve": 1,
            "daily_batch_limit": 1,
        }
        with (
            EvaluationGuard(
                tmp_path / f"{folder.name}-ledger.json", quota=quota, max_attempts=1
            ) as guard,
            bind_evaluation_budget(guard),
        ):
            run_task_benchmark(
                folder,
                suite=suite,
                execute=execute,
                generated_setup=setup,
                private_scratch=tmp_path,
            )
            assert guard.attempts == 0
        return json.loads((folder / "manifest.json").read_bytes())

    left, right, output = (tmp_path / name for name in ("baseline", "candidate", "out"))
    baseline = collect(left, tasks, first, baseline_stops)
    if issue in ("forged_stop", "matching_prior", "missing_initial"):
        observations = left / "task_observations.json"
        bundle = json.loads(observations.read_bytes())
        records_path, cases_path = (
            left / name for name in ("runtime_records.jsonl", "case_results.jsonl")
        )
        records = [json.loads(line) for line in records_path.read_text().splitlines()]
        target = "resolve-term.t1"
        if issue == "forged_stop":
            bundle["stops"]["resolve-term.t2"] = "prior_delivery_unavailable"
        elif issue == "matching_prior":
            previous = next(
                item
                for item in bundle["observations"]
                if item["submission"]["turn_id"] == target
            )
            record = next(item for item in records if item["scenario_id"] == target)
            previous["response"]["content"] = previous["runtime"][
                "final_response"
            ] = record["final_response"] = "Medusa is a speculative decoding method."
            record["provenance"]["task_observation_sha256"] = digest(previous)
            record["provenance"]["delivery_sha256"] = digest(
                [previous["response"], previous.get("artifact")]
            )
        else:
            bundle["observations"] = [
                item
                for item in bundle["observations"]
                if item["submission"]["turn_id"] != target
            ]
            bundle["stops"][target] = "no_matching_prior_delivery_branch"
            records = [item for item in records if item["scenario_id"] != target]
            cases = [json.loads(line) for line in cases_path.read_text().splitlines()]
            write_jsonl(
                cases_path, [item for item in cases if item["scenario_id"] != target]
            )
        write_json(observations, bundle)
        write_jsonl(records_path, records)
        for artifact in (observations, records_path, cases_path):
            baseline["artifact_sha256"][artifact.name] = file_digest(artifact)
        write_json(left / "manifest.json", baseline)
    if issue == "interrupted":
        baseline["status"] = "interrupted"
        write_json(left / "manifest.json", baseline)
    if issue == "unregistered":
        del baseline["report_schema_version"]
        write_json(left / "manifest.json", baseline)
    plan = {
        "schema_version": "evaluation-comparison-declaration-v2",
        "kind": "runtime",
        "question": "What changes with the selected workflow code?",
        "contract_sha256": contract_digest(suite),
        "candidate_task_ids": selected,
        "baseline": binding(left, baseline),
        "treatment": {
            "field": "workflow_code",
            "left": digest(first["workflow_code"]),
            "right": digest(second["workflow_code"]),
        },
    }
    candidate = collect(right, selected, second, candidate_stops, digest(plan))
    declaration = tmp_path / "plan.json"
    write_json(declaration, {**plan, "candidate": binding(right, candidate)})
    write_report([left, right], output, declaration_path=declaration)
    return json.loads((output / "comparison.json").read_bytes()), right


def test_v2_full_baseline_with_stops_inside_and_outside_candidate_scope(tmp_path):
    report, candidate = compare_collected_episodes(
        tmp_path, baseline_stops=("resolve-term.t1", "stuck-quiz.t1")
    )
    comparison = report["comparison"]
    assert comparison["status"] == "paired"
    selection = comparison["selection"]
    assert {
        key: selection[key]
        for key in (
            "baseline_planned_turns",
            "baseline_observed_turns",
            "baseline_unsubmitted_turns",
            "candidate_planned_turns",
            "candidate_observed_turns",
            "candidate_unsubmitted_turns",
            "baseline_omitted_turns",
        )
    } == {
        "baseline_planned_turns": 20,
        "baseline_observed_turns": 16,
        "baseline_unsubmitted_turns": 4,
        "candidate_planned_turns": 4,
        "candidate_observed_turns": 4,
        "candidate_unsubmitted_turns": 0,
        "baseline_omitted_turns": 16,
    }
    assert comparison["matched_cases"] == 2
    assert [run["counts"]["rows"] for run in report["runs"]] == [2, 2]
    assert selection["unsubmitted"]["candidate"] == []
    assert len(selection["unsubmitted"]["baseline"]) == 4
    assert {row["reason"] for row in selection["unsubmitted"]["baseline"]} == {
        "no_matching_prior_delivery_branch"
    }
    assert {
        stratum: value["pairs"]
        for stratum, value in comparison["metric_summaries"]["latency_seconds"].items()
    } == {"ordinary": 1, "detailed": 1}
    missing = [
        row["locator"]
        for row in selection["excluded"]
        if row["reason"] == "baseline_unsubmitted"
    ]
    assert len(missing) == 2 and all(locator in render(report) for locator in missing)
    assert {
        review_saved_case(candidate, locator)["execution"]["scenario_id"]
        for locator in missing
    } == {"resolve-term.t2", "resolve-term.t3"}


def test_v2_unsubmitted_candidate_is_distinct_from_omitted_tasks(tmp_path):
    report, _ = compare_collected_episodes(
        tmp_path, candidate_stops=("resolve-term.t1",)
    )
    comparison = report["comparison"]
    assert comparison["status"] == "paired"
    assert comparison["selection"]["baseline_omitted_turns"] == 16
    assert comparison["selection"]["baseline_unsubmitted_turns"] == 0
    assert comparison["selection"]["candidate_unsubmitted_turns"] == 2
    assert (
        sum(
            row["reason"] == "candidate_unsubmitted"
            for row in comparison["selection"]["excluded"]
        )
        == 2
    )
    assert comparison["matched_cases"] == 2


@pytest.mark.parametrize(
    ("issue", "reason"),
    [
        ("forged_stop", "registered_population_unverified"),
        ("matching_prior", "registered_population_unverified"),
        ("missing_initial", "registered_population_unverified"),
        ("interrupted", "incomplete_input"),
        ("unregistered", "arm_identity_unverified"),
    ],
)
def test_v2_rejects_unverified_stops_and_incomplete_registration(
    tmp_path, issue, reason
):
    report, _ = compare_collected_episodes(
        tmp_path, baseline_stops=("resolve-term.t1",), issue=issue
    )
    assert report["comparison"]["reason"] == reason
    assert not report["comparison"]["pairs"]


def test_v2_timing_retains_ordinary_and_detailed_strata(tmp_path):
    report, _ = comparison_document(tmp_path, issue="capture")
    comparison = report["comparison"]
    assert comparison["status"] == "paired"
    assert comparison["metric_pairs"]["latency_seconds"] == 2
    first = comparison["pairs"][0]
    assert first["deltas"]["tool_calls"] == 1
    assert (
        first["unavailable"]["latency_seconds"]
        == "timing_controls_unverified_or_different"
    )


def test_v2_retrieval_treatment_cannot_compensate_for_changed_runtime_code(tmp_path):
    report, _ = comparison_document(tmp_path, "retrieval_configuration", issue="code")
    assert report["comparison"]["reason"] == "required_control_unverified_or_different"
    assert not report["comparison"]["pairs"]


def test_v2_application_reranker_requires_artifact_and_settings_proof(tmp_path):
    report, _ = comparison_document(
        tmp_path, "retrieval_configuration", issue="reranker"
    )
    assert report["comparison"]["reason"] == "reranker_identity_unverified"
    assert not report["comparison"]["pairs"]


@pytest.mark.parametrize("reviewed", [True, False])
def test_v2_prepared_same_index_keeps_reviewed_denominator(tmp_path, reviewed):
    full = [["analyst", "one"], ["analyst", "two"]]
    selected = [full[1]]
    contract = digest("ordered benchmark with reviewed denominator")
    variants = ["legacy_vector_context", "optimized"]
    receipt = []
    for variant in variants:
        controls = baseline_controls()
        controls["retrieval_configuration"]["analyst_variant"] = variant
        controls["retrieval_configuration"]["sha256"] = digest(variant)
        receipt.append(controls)

    def collect(path, index, planned, plan=None):
        path.mkdir()
        controls = receipt[index]
        storage = controls["snapshot_assets"]["manifest_sha256"]
        rows = [
            {
                "mode": mode,
                "case_id": case,
                "variant": variants[index],
                "passed": True,
                "scores": {"context_precision_at_10": 0.5 + 0.25 * index},
                "diagnostics": {
                    "context_relevance_review_status": "reviewed",
                    "context_relevance_storage_snapshot": "index_manifest.json@sha256:"
                    + storage[0],
                },
                "observability": {
                    "comparison_measurement_valid": True,
                    "effective_reranker_mode": "disabled" if index else "not_invoked",
                    "timing_boundary": "retrieval calls only; excludes initialization, evidence normalization and scoring",
                    "retrieval_seconds": 2 - index,
                },
            }
            for mode, case in planned
        ]
        write_jsonl(path / "case_results.jsonl", rows)
        write_jsonl(path / "actual_evidence.jsonl", rows)
        manifest = {
            "report_schema_version": REPORT_SCHEMA_VERSION,
            "run_kind": "retrieval",
            "status": "completed",
            "comparison_fixture": True,
            "evaluation_fingerprint": "a" * 24,
            "benchmark_contract_sha256": contract,
            "storage_snapshot": rows[0]["diagnostics"][
                "context_relevance_storage_snapshot"
            ],
            "storage_backend": "local",
            "embedder_identity": {
                key: controls["embedder"][key] for key in ("method", "sha256")
            },
            "comparison_controls": {
                "case_set": digest(planned),
                "environment": digest("component environment"),
                "cache_state": "warm",
                "offered_concurrency": 1,
                "timing_boundary": "prepared_retrieval_call",
                "label_snapshot_verified": reviewed or not index,
                "verified_storage_manifest_sha256": storage,
            },
            "baseline_controls": controls,
            "planned_prepared_cases": planned,
            "full_prepared_cases": full,
            "snapshot_label_binding": {
                "status": "reviewed",
                "benchmark_sha256": contract,
                "storage_manifest_sha256": storage,
                "assets_sha256": controls["snapshot_assets"]["assets_sha256"],
            }
            if reviewed or not index
            else None,
            "comparison_plan_sha256": plan,
            "artifact_sha256": {
                item.name: file_digest(item) for item in path.iterdir()
            },
        }
        write_json(path / "manifest.json", manifest)
        return binding(path, manifest)

    left, right = tmp_path / "left", tmp_path / "right"
    plan = {
        "schema_version": "evaluation-comparison-declaration-v2",
        "kind": "retrieval",
        "question": "PRIVATE_ORIGINAL_QUESTION",
        "contract_sha256": contract,
        "candidate_cases": selected,
        "treatment": {
            "field": "retrieval_configuration",
            **dict(
                zip(
                    ("left", "right"),
                    (digest(item["retrieval_configuration"]) for item in receipt),
                    strict=True,
                )
            ),
        },
        "baseline": collect(left, 0, full),
    }
    declaration = tmp_path / "declaration.json"
    write_json(
        declaration, {**plan, "candidate": collect(right, 1, selected, digest(plan))}
    )
    output = tmp_path / "report"
    write_report([left, right], output, declaration_path=declaration)
    report = json.loads((output / "comparison.json").read_bytes())
    result = report["comparison"]
    assert result["status"] == "paired"
    (pair,) = result["pairs"]
    assert pair["deltas"]["latency_seconds"] == -1
    if reviewed:
        assert pair["deltas"]["context_precision_at_10"] == 0.25
        assert result["metric_pairs"]["context_precision_at_10"] == 1
    else:
        assert (
            pair["unavailable"]["context_precision_at_10"]
            == "review_snapshot_unverified"
        )
    assert pair["locators"][0] in render(report)


def test_prepared_snapshot_receipt_binds_data_and_sidecars_without_build_history(
    tmp_path,
):
    from scripts.evaluate_retrieval_pipeline import prepared_snapshot_assets

    storage, sidecars = (tmp_path / name for name in ("storage", "references"))
    storage.mkdir()
    sidecars.mkdir()
    write_json(
        storage / "postprocessed_graph_storage_manifest.json",
        {"postprocess_dir": str(sidecars)},
    )
    write_json(storage / "docstore.json", {"test": "sources"})
    write_json(storage / "default__vector_store.json", {"test": "vectors"})
    reference = sidecars / "llm_concept_registry.jsonl"
    write_jsonl(reference, [{"id": "fixture concept"}])
    baseline = prepared_snapshot_assets(storage)
    assert baseline["index_build_attestation"] == "unavailable"
    write_jsonl(reference, [{"id": "another concept"}])
    candidate = prepared_snapshot_assets(storage)
    assert baseline["manifest_sha256"] == candidate["manifest_sha256"]
    assert baseline["assets_sha256"] != candidate["assets_sha256"]


def test_prepared_cli_registers_measured_same_index_pair(tmp_path, monkeypatch):
    import tarfile

    from synthetic_analyst import (
        FakeTextNode,
        FakeVectorStore,
        make_indexer,
        make_metadata,
    )
    from synthetic_retrieval_case import make_case_payload

    from scripts import evaluate_retrieval_pipeline as cli

    storage, encoder, source = (
        tmp_path / name for name in ("storage", "encoder", "source")
    )
    for folder in (storage, encoder, source):
        folder.mkdir()
    write_json(storage / "fixture_manifest.json", {})
    write_json(storage / "docstore.json", {})
    write_json(
        storage / "default__vector_store.json",
        {"embedding_dict": {"chunk_good": [], "chunk_other": []}},
    )
    write_json(encoder / "config.json", {})
    (encoder / "model.safetensors").write_bytes(b"offline encoder identity fixture")
    paths = (
        "backend/evaluation/retrieval_benchmark.py",
        "scripts/evaluate_retrieval_pipeline.py",
        "uv.lock",
    )
    archive = tmp_path / "source.tar"
    with tarfile.open(archive, "w") as file:
        for name in paths:
            item = source / name
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_text("offline archived source fixture\n")
            file.add(item, arcname=name)
    monkeypatch.setattr(cli, "ROOT_DIR", source)
    contract = tmp_path / "benchmark.jsonl"
    write_jsonl(
        contract,
        [
            make_case_payload(
                id=case,
                queries=["Adam"],
                expected_evidence={
                    "source_chunk_ids": {"required_all": ["chunk_good"]}
                },
                forbidden_evidence={},
                thresholds={"evidence_chunk_recall": 1.0},
                context_relevance={
                    "review_status": "reviewed",
                    "storage_snapshot": cli.storage_snapshot_identity(storage),
                    "labels": {"chunk_good": "relevant", "chunk_other": "irrelevant"},
                },
            )
            for case in ("one", "two")
        ],
    )
    docs = {
        key: FakeTextNode(key, text, make_metadata(chunk_id=key))
        for key, text in (
            ("chunk_good", "Adam uses adaptive moments."),
            ("chunk_other", "Unrelated topic."),
        )
    }

    def fixture_indexer(args, *, verified_encoder):
        assert verified_encoder
        key = "chunk_good" if args.analyst_variant == "optimized" else "chunk_other"
        return make_indexer(FakeVectorStore([key]), docs), encoder

    monkeypatch.setattr(cli, "load_indexer", fixture_indexer)
    assets = cli.prepared_snapshot_assets(storage)
    setup = {
        "schema_version": cli.PREPARED_SETUP_V2,
        "source_archive": str(archive),
        "cache_state": "warm",
        "snapshot_assets": assets,
        "embedder": cli.local_embedder_identity(encoder)
        | {"parameters": cli.PREPARED_ENCODER_OPTIONS},
        "label_review": {
            "status": "reviewed",
            "benchmark_sha256": file_digest(contract),
            **{
                "storage_manifest_sha256": assets["manifest_sha256"],
                "assets_sha256": assets["assets_sha256"],
            },
        },
    }

    def run(output, variant, *, subset=(), plan=None):
        path = tmp_path / (output.name + "-setup.json")
        write_json(path, {**setup, "plan_sha256": plan})
        assert (
            cli.main(
                [
                    "--storage-dir",
                    str(storage),
                    "--benchmark-file",
                    str(contract),
                    "--embedder-model-path",
                    str(encoder),
                    "--comparison-setup",
                    str(path),
                    "--mode",
                    "analyst",
                    "--analyst-variant",
                    variant,
                    "--analyst-reranker-mode",
                    "disabled",
                    "--no-fail-on-threshold",
                    "--output-dir",
                    str(output),
                    *subset,
                ]
            )
            == 0
        )
        return json.loads((output / "manifest.json").read_bytes())

    left, right, output = (tmp_path / name for name in ("left", "right", "report"))
    baseline = run(left, "source_vector_only")
    config = baseline["baseline_controls"]["retrieval_configuration"]
    plan = {
        "schema_version": "evaluation-comparison-declaration-v2",
        "kind": "retrieval",
        "question": "What is the effect of the selected retrieval configuration?",
        "contract_sha256": file_digest(contract),
        "candidate_cases": [["analyst", "two"]],
        "treatment": {
            "field": "retrieval_configuration",
            "left": digest(config),
            "right": digest({**config, "analyst_variant": "optimized"}),
        },
        "baseline": binding(left, baseline),
    }
    candidate = run(right, "optimized", subset=("--case-id", "two"), plan=digest(plan))
    declaration = tmp_path / "plan.json"
    write_json(declaration, {**plan, "candidate": binding(right, candidate)})
    write_report([left, right], output, declaration_path=declaration)
    result = json.loads((output / "comparison.json").read_bytes())["comparison"]
    assert result["status"] == "paired"
    (pair,) = result["pairs"]
    assert pair["deltas"]["context_precision_at_10"] == pytest.approx(0.1)
    assert "latency_seconds" in pair["deltas"]
