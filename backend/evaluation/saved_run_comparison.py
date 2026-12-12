"""Validate predeclared comparisons of registered full baselines and task subsets."""

import json
from collections import Counter, defaultdict
from statistics import fmean

from backend.evaluation.evaluation_reporting import (
    FIXED_ROUTE_EVIDENCE_POLICY,
    content_sha256,
    is_evaluation_report_schema,
)
from backend.evaluation.saved_run_report import (
    JUDGE_METRICS,
    RERANKERS,
    TIMING_CONTROLS,
    VARIANTS,
    _count,
    _declared_metric_reason,
    _digest,
    _identifier,
    _metric,
    _outcome_counts,
    _parse_rows,
    _scored_observation_usage,
)

DECLARATION_VERSION = "evaluation-comparison-declaration-v2"
TREATMENTS = ("workflow_code", "retrieval_configuration")
HELD_CONTROLS = (
    "environment",
    "prompts",
    "tools",
    "evidence_semantics",
    "routing_policy",
    "branch_policy",
)
APPLICATION_ARTIFACTS = {
    "case_results.jsonl",
    "runtime_records.jsonl",
    "task_observations.json",
    "task_summary.json",
    "task_suite.json",
}
SERVING_ROLES = {
    "orchestrator",
    "retriever",
    "researcher_with_tools",
    "researcher_structured",
    "analyst",
    "mentor",
    "visualizer",
}
STOP_REASONS = ("prior_delivery_unavailable", "no_matching_prior_delivery_branch")
RETRIEVAL_ARTIFACTS = {"case_results.jsonl", "actual_evidence.jsonl"}
DELIVERY_AVAILABILITY = {
    "captured",
    "verified",
    "unavailable",
    "unapproved",
    "not_applicable",
    "omitted_sensitive",
    "omitted_size_limit",
    "capture_failed",
}


def _ordered_ids(value):
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) and item.strip() for item in value)
        and len(set(value)) == len(value)
    )


def _binding(provenance):
    return {
        "manifest_sha256": provenance["manifest_sha256"],
        "artifacts": provenance["artifact_sha256"],
    }


def _prepared_ids(value):
    if not isinstance(value, list) or not value:
        return None
    pairs = []
    for item in value:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or item[0] not in ("analyst", "visualizer")
            or not isinstance(item[1], str)
            or not item[1].strip()
        ):
            return None
        pairs.append(tuple(item))
    return pairs if len(pairs) == len(set(pairs)) else None


def _declaration_plan(declaration):
    if "candidate" not in declaration:
        raise ValueError("invalid registered comparison declaration")
    return comparison_plan_sha256(
        {key: value for key, value in declaration.items() if key != "candidate"}
    )


def comparison_plan_sha256(plan):
    """Validate and bind the V2 declaration before the candidate is registered."""
    kind = plan.get("kind")
    selection = "candidate_task_ids" if kind == "runtime" else "candidate_cases"
    expected = {
        "schema_version",
        "kind",
        "question",
        "contract_sha256",
        selection,
        "treatment",
        "baseline",
    }
    if (
        set(plan) != expected
        or plan["schema_version"] != DECLARATION_VERSION
        or kind not in ("runtime", "retrieval")
    ):
        raise ValueError("invalid registered comparison declaration")
    treatment, question = plan["treatment"], plan["question"]
    selected = plan[selection] if kind == "runtime" else _prepared_ids(plan[selection])
    if (
        not isinstance(question, str)
        or not question.strip()
        or not (_ordered_ids(selected) if kind == "runtime" else selected)
        or not _digest(plan["contract_sha256"])
        or not isinstance(treatment, dict)
        or set(treatment) != {"field", "left", "right"}
        or treatment["field"] not in TREATMENTS
        or (kind == "retrieval" and treatment["field"] != "retrieval_configuration")
        or not _digest(treatment["left"])
        or not _digest(treatment["right"])
        or treatment["left"] == treatment["right"]
    ):
        raise ValueError("invalid registered comparison plan")
    return content_sha256(plan)


def _verified_route(value):
    return (
        isinstance(value, dict)
        and bool(_digest(value.get("configured_sha256")))
        and bool(_digest(value.get("observed_sha256")))
    )


def _serving_controls_reason(controls):
    policies = [arm.get("serving_evidence_policy") for arm in controls]
    roles, other_roles = (arm.get("role_serving") for arm in controls)
    if policies[0] != policies[1] or policies[0] not in (
        None,
        FIXED_ROUTE_EVIDENCE_POLICY,
    ):
        return "serving_evidence_policy_incompatible"
    if (
        not isinstance(roles, dict)
        or not roles
        or not isinstance(other_roles, dict)
        or roles.keys() != other_roles.keys()
        or not roles.keys() <= SERVING_ROLES
    ):
        return "serving_identity_unverified"
    if policies[0] is None:
        if roles != other_roles or not all(map(_verified_route, roles.values())):
            return "serving_identity_unverified"
    else:
        for role, first in roles.items():
            second = other_roles[role]
            if (
                any(
                    not isinstance(item, dict)
                    or not _digest(item.get("configured_sha256"))
                    or (
                        item.get("observed_sha256") is not None
                        and not _digest(item["observed_sha256"])
                    )
                    for item in (first, second)
                )
                or first["configured_sha256"] != second["configured_sha256"]
            ):
                return "serving_identity_unverified"
    return None


def _registered_controls_reason(runs, sources, declaration, plan_sha256):
    is_runtime = declaration["kind"] == "runtime"
    required_artifacts = APPLICATION_ARTIFACTS if is_runtime else RETRIEVAL_ARTIFACTS
    arms = [run["provenance"] for run in runs]
    manifests = [source["manifest"] for source in sources]
    controls = [arm["comparison_controls"] for arm in arms]
    baseline_controls = [manifest.get("baseline_controls") for manifest in manifests]
    if any(arm["status"] != "completed" for arm in arms):
        return "incomplete_input"
    if arms[0]["comparison_fixture"] != arms[1]["comparison_fixture"]:
        return "fixture_and_measured_arms_differ"
    if any("canonical_artifact_digest_mismatch" in run["diagnostics"] for run in runs):
        return "canonical_artifact_digest_mismatch"
    if [declaration["baseline"], declaration["candidate"]] != list(map(_binding, arms)):
        return "declaration_artifact_mismatch"
    if arms[1]["comparison_plan_sha256"] != plan_sha256:
        return "comparison_plan_unverified"
    if any(
        arm["kind"] != ("live" if is_runtime else "retrieval")
        or not arm["fingerprint"]
        or not is_evaluation_report_schema(manifest.get("report_schema_version"))
        or not required_artifacts <= (manifest.get("artifact_sha256") or {}).keys()
        for arm, manifest in zip(arms, manifests, strict=True)
    ):
        return "arm_identity_unverified"
    if any(arm["contract_sha256"] != declaration["contract_sha256"] for arm in arms):
        return "case_contract_unverified_or_different"
    if is_runtime and (
        any(
            manifest.get("task_contract_sha256") != declaration["contract_sha256"]
            for manifest in manifests
        )
        or arms[0]["artifact_sha256"]["task_suite.json"]
        != arms[1]["artifact_sha256"]["task_suite.json"]
    ):
        return "case_contract_unverified_or_different"
    if not all(isinstance(control, dict) for control in baseline_controls):
        return "required_control_unverified_or_different"
    return _experiment_controls_reason(
        arms,
        controls,
        baseline_controls,
        declaration["treatment"],
        is_runtime=is_runtime,
    )


def _experiment_controls_reason(arms, controls, baseline, treatment, *, is_runtime):
    field = treatment["field"]
    workflows = [arm.get("workflow_code") for arm in baseline]
    if any(
        not isinstance(workflow, dict)
        or not all(
            _digest(workflow.get(key))
            for key in ("runtime_sha256", "source_archive_sha256", "lock_sha256")
        )
        for workflow in workflows
    ):
        return "workflow_code_unverified"
    if (
        workflows[0]["lock_sha256"] != workflows[1]["lock_sha256"]
        or (workflows[0]["runtime_sha256"] != workflows[1]["runtime_sha256"])
        != (field == "workflow_code")
        or any(
            not controls[0][key] or controls[0][key] != controls[1][key]
            for key in (HELD_CONTROLS if is_runtime else ("environment",))
        )
        or any(
            not _digest(baseline[0].get(key))
            or baseline[0].get(key) != baseline[1].get(key)
            for key in (
                ("model_admission", "capture_contract")
                if is_runtime
                else ("capture_contract",)
            )
        )
    ):
        return "required_control_unverified_or_different"
    if is_runtime and any("transfer_policy_sha256" in arm for arm in baseline):
        policy = baseline[0].get("transfer_policy_sha256")
        if not _digest(policy) or policy != baseline[1].get("transfer_policy_sha256"):
            return "transfer_policy_unverified_or_different"
    retrieval = [arm.get("retrieval_configuration") for arm in baseline]
    if any(
        not isinstance(value, dict)
        or not _digest(value.get("sha256"))
        or value.get("analyst_variant") not in VARIANTS
        or value.get("visualizer_variant") not in VARIANTS
        or value.get("reranker") not in (*RERANKERS, "inactive")
        for value in retrieval
    ):
        return "retrieval_setup_unverified_or_different"
    if is_runtime and any(
        value["reranker"] not in ("inactive", "disabled") for value in retrieval
    ):
        return "reranker_identity_unverified"
    if field == "workflow_code" and retrieval[0] != retrieval[1]:
        return "retrieval_setup_unverified_or_different"
    if field == "retrieval_configuration" and retrieval[0] == retrieval[1]:
        return "declared_treatment_unverified"
    if is_runtime and (reason := _serving_controls_reason(baseline)):
        return reason
    if not _same_snapshot(arms, controls, baseline):
        return "storage_setup_unverified"
    if [treatment["left"], treatment["right"]] != [
        content_sha256(arm[field]) for arm in baseline
    ]:
        return "declared_treatment_unverified"
    return None


def _same_snapshot(arms, controls, baseline):
    snapshot = baseline[0].get("snapshot_assets")
    embedder = baseline[0].get("embedder")
    return (
        isinstance(snapshot, dict)
        and snapshot == baseline[1].get("snapshot_assets")
        and bool(_digest(snapshot.get("assets_sha256")))
        and snapshot.get("index_build_attestation") in {"verified", "unavailable"}
        and bool(snapshot.get("manifest_sha256"))
        and isinstance(embedder, dict)
        and embedder == baseline[1].get("embedder")
        and embedder.get("method") == "local_huggingface_tree_v1"
        and bool(_digest(embedder.get("sha256")))
        and isinstance(embedder.get("parameters"), dict)
        and bool(embedder["parameters"])
        and all(
            arm["storage_backend"] == "local"
            and (
                arm["kind"] != "retrieval"
                or arm["embedder_identity"]
                == {key: embedder[key] for key in ("method", "sha256")}
            )
            and snapshot["manifest_sha256"] == arm["storage_manifest_sha256"]
            and snapshot["manifest_sha256"]
            == control["verified_storage_manifest_sha256"]
            for arm, control in zip(arms, controls, strict=True)
        )
    )


def _application_plan(sources, candidate_tasks):
    """Resolve only whole tasks in the original suite order and registered scope."""
    suite = json.loads(sources[0]["artifacts"]["task_suite.json"])
    if suite.get("branch_policy") != "prior-delivery-v5":
        return None
    tasks = {task["id"]: task["turns"] for task in suite["tasks"]}
    if (
        len(suite["tasks"]) != 12
        or len(tasks) != 12
        or sorted(map(len, tasks.values())) != [1] * 8 + [3] * 4
        or [task for task in tasks if task in candidate_tasks] != candidate_tasks
    ):
        return None
    plans = []
    for source, selected in zip(sources, (list(tasks), candidate_tasks), strict=True):
        manifest = source["manifest"]
        turns = {
            turn["id"]: (task, position, turn)
            for task in selected
            for position, turn in enumerate(tasks[task])
        }
        if (
            len(turns) != sum(len(tasks[task]) for task in selected)
            or manifest.get("planned_task_ids") != selected
            or manifest.get("planned_turn_ids") != list(turns)
            or manifest["comparison_controls"]["case_set"]
            != content_sha256(list(turns))
            or manifest["comparison_controls"]["branch_policy"]
            != content_sha256(suite["branch_policy"])
        ):
            return None
        plans.append(turns)
    return plans


def _application_rows(run, source, planned_turns):
    """Reconcile canonical rows with the registered submission and stop receipts."""
    manifest, artifacts = source["manifest"], source["artifacts"]
    bundle = json.loads(artifacts["task_observations.json"])
    records = dict(_parse_rows(artifacts["runtime_records.jsonl"]))
    if (
        "runtime_record_unpaired" in run["diagnostics"]
        or bundle.get("status") != "collected"
        or bundle.get("in_flight") is not None
        or bundle.get("contract_sha256") != manifest["scenario_contract_sha256"]
        or bundle.get("evidence_population") != "generated_response"
        or len(bundle.get("observations", [])) != len(run["rows"])
    ):
        return None
    indexed = {}
    for row, observation in zip(
        run["rows"], bundle.get("observations", ()), strict=True
    ):
        runtime = records.get(row["execution_line"])
        submit = observation.get("submission", {})
        original = observation.get("runtime", {})
        turn = submit.get("turn_id")
        if (
            not runtime
            or turn not in planned_turns
            or turn in indexed
            or submit.get("task_id") != planned_turns[turn][0]
            or runtime.get("scenario_id") != turn
            or row["repetition"] != 1
            or runtime.get("provenance", {}).get("task_observation_sha256")
            != content_sha256(observation)
            or any(
                original.get(key) != value
                for key, value in runtime.items()
                if key != "provenance"
            )
            or any(
                runtime["provenance"].get(key) != value
                for key, value in original.get("provenance", {}).items()
            )
        ):
            return None
        indexed[turn] = row, runtime, observation
    missing = set(planned_turns) - indexed.keys()
    stops = bundle.get("stops", {})
    if (
        list(indexed) != [turn for turn in planned_turns if turn in indexed]
        or not isinstance(stops, dict)
        or missing != stops.keys()
        or any(reason not in STOP_REASONS for reason in stops.values())
    ):
        return None
    if stops and not _verified_stop_suffixes(
        artifacts["task_suite.json"], planned_turns, indexed, stops
    ):
        return None
    return indexed, stops


def _verified_stop_suffixes(suite_bytes, planned_turns, indexed, stops):
    """Verify each documented stop against the preceding delivered observation."""
    from backend.evaluation.learner_tasks import Observation, TaskSuite, make_submission

    suite = TaskSuite.model_validate_json(suite_bytes)
    tasks = {task.id: task for task in suite.tasks}
    reasons = {}
    for turn, (task_id, position, _) in planned_turns.items():
        if turn in indexed:
            if task_id in reasons:
                return False
            continue
        if position == 0:
            return False
        if task_id not in reasons:
            task = tasks[task_id]
            previous = indexed[task.turns[position - 1].id][2]
            try:
                prior = Observation.model_validate(previous)
                # History only enters input construction after the branch has been selected.
                following = make_submission(
                    suite,
                    task,
                    task.turns[position],
                    [],
                    prior,
                    prior.submission.session_id,
                )
            except ValueError:
                return False
            if following is not None:
                return False
            reasons[task_id] = (
                "prior_delivery_unavailable"
                if prior.delivery_capture == "unavailable"
                else "no_matching_prior_delivery_branch"
            )
        if stops[turn] != reasons[task_id]:
            return False
    return True


def _attempt_reason(runtime, approved):
    attempts = runtime["provenance"].get("serving_attempts")
    reservations = _count(runtime.get("usage", {}).get("provider_attempts"))
    if not isinstance(attempts, list) or reservations != len(attempts):
        return "serving_identity_unverified"
    for attempt in attempts:
        if not _verified_route(attempt) or not isinstance(attempt.get("role"), str):
            return "serving_identity_unverified"
        route = approved.get(attempt["role"], {})
        if any(
            attempt[key] != route.get(key)
            for key in ("configured_sha256", "observed_sha256")
        ):
            return "serving_identity_mismatch"
    return None


def _wire_text(value):
    return isinstance(value, str) and bool(value.strip())


def _configured_route_digest(attempt):
    model = attempt.get("requested_model")
    upstream = attempt.get("requested_upstream")
    parameters = attempt.get("require_parameters")
    if (
        not _wire_text(model)
        or model == "openrouter/free"
        or not _wire_text(upstream)
        or upstream.casefold() == "openrouter"
        or "require_parameters" not in attempt
        or (parameters is not None and type(parameters) is not bool)
    ):
        return None
    # The guarded producer records this tuple only for a verified no-fallback request.
    return content_sha256(["openrouter", model, upstream.casefold(), parameters])


def _fixed_observation_reason(attempt, pin):
    model = attempt.get("observed_model")
    upstream = attempt.get("observed_upstream")
    fingerprint = attempt.get("system_fingerprint")
    requested = attempt["requested_model"]
    allowed = attempt["requested_upstream"].casefold()
    if any(
        value is not None and not _wire_text(value)
        for value in (model, upstream, fingerprint)
    ):
        return "serving_identity_unverified"
    if (model and model != requested) or (upstream and upstream.casefold() != allowed):
        return "serving_identity_mismatch"
    observed_digest = attempt.get("observed_sha256")
    identity = [allowed, requested, fingerprint]
    if observed_digest is not None and (
        not model or not upstream or observed_digest != content_sha256(identity)
    ):
        return "serving_identity_unverified"
    if fingerprint and pin and pin != content_sha256(identity):
        return "serving_deployment_mismatch"
    return None


def _fixed_serving_evidence(runtime, approved):
    attempts = runtime["provenance"].get("serving_attempts")
    reserved = _count(runtime.get("usage", {}).get("provider_attempts"))
    fields = {
        "observed_model_attempts": "observed_model",
        "observed_upstream_attempts": "observed_upstream",
        "observed_fingerprint_attempts": "system_fingerprint",
    }
    summary = {"reserved_attempts": reserved, "verified_request_attempts": 0}
    if not isinstance(attempts, list):
        summary.update(dict.fromkeys(fields))
        return "serving_identity_unverified", summary, {}
    summary.update(
        {
            key: sum(
                isinstance(item, dict) and _wire_text(item.get(field))
                for item in attempts
            )
            for key, field in fields.items()
        }
    )
    failures = runtime.get("failures", [])
    codes = (
        [row.get("code") for row in failures if isinstance(row, dict)]
        if isinstance(failures, list)
        else []
    )
    reason = (
        "serving_identity_unverified"
        if reserved != len(attempts)
        or not isinstance(failures, list)
        or "provider_accounting_mismatch" in codes
        else None
    )
    if "provider_serving_mismatch" in codes:
        reason = "serving_identity_mismatch"
    fingerprints = defaultdict(set)
    for item in attempts:
        if not isinstance(item, dict):
            reason = reason or "serving_identity_unverified"
            continue
        availability = item.get("availability")
        if availability == "serving_contradiction":
            reason = "serving_identity_mismatch"
        role = item.get("role")
        route = approved.get(role, {}) if isinstance(role, str) else {}
        configured = _configured_route_digest(item)
        if (
            availability not in (None, "serving_contradiction")
            or not configured
            or item.get("configured_sha256") != configured
        ):
            reason = reason or "serving_identity_unverified"
            continue
        if configured != route.get("configured_sha256"):
            reason = reason or "serving_identity_mismatch"
            continue
        summary["verified_request_attempts"] += 1
        observed_reason = _fixed_observation_reason(item, route.get("observed_sha256"))
        if observed_reason:
            reason = reason or observed_reason
        if (
            availability != "serving_contradiction"
            and observed_reason in (None, "serving_deployment_mismatch")
            and (value := item.get("system_fingerprint"))
        ):
            fingerprints[role].add(value)
    return reason, summary, fingerprints


def _fixed_pair_serving(evidence):
    (left_reason, left, first), (right_reason, right, second) = evidence
    shared = first.keys() & second.keys()
    changed = sum(first[role] != second[role] for role in shared)
    reason = (
        left_reason
        or right_reason
        or ("serving_deployment_mismatch" if changed else None)
    )
    return reason, {
        "arms": [left, right],
        "shared_fingerprint_roles": len(shared),
        "changed_fingerprint_roles": changed,
        "hosted_variability": "uncontrolled",
    }


def _runtime_reason(pair, planned, arms, sources, *, fixed_route):
    task, position, turn = planned
    for (row, runtime, observation), arm, source in zip(
        pair, arms, sources, strict=True
    ):
        provenance = runtime["provenance"]
        baseline = source["manifest"]["baseline_controls"]
        if row["mode"] != "controlled_live" or row["scenario_version"] != 1:
            return "runtime_source_unverified"
        if (
            row["evidence_population"] != "generated_response"
            or observation.get("population") != "generated_response"
        ):
            return "ineligible_evidence_population"
        if (
            provenance.get("source_configuration_status") != "verified"
            or provenance.get("response_origin") != "finalized_application_presentation"
            or observation.get("delivery_capture") != "captured"
        ):
            return "source_observation_missing"
        settings = baseline["retrieval_configuration"]
        if any(
            row[key] != settings[key]
            for key in ("analyst_variant", "visualizer_variant")
        ):
            return "retrieval_setup_unverified_or_different"
        branch = observation["submission"].get("branch")
        if branch not in (
            {"initial"}
            if position == 0
            else {option["id"] for option in turn["branches"]}
        ) or (row.get("episode") or {}) != {
            "task": _identifier(task),
            "branch": _identifier(branch),
            "policy": arm["comparison_controls"]["branch_policy"],
            "scoring_intent": content_sha256(
                [arm["contract_sha256"], turn["id"], branch]
            ),
            "response_dependent": position > 0,
        }:
            return "episode_branch_incompatible"
        if not fixed_route and (
            reason := _attempt_reason(runtime, baseline["role_serving"])
        ):
            return reason
    first, second = (item[0] for item in pair)
    if first["episode"] != second["episode"]:
        return "episode_branch_incompatible"
    if (
        not first["input_sha256"]
        or not second["input_sha256"]
        or (position == 0 and first["input_sha256"] != second["input_sha256"])
    ):
        return "input_identity_missing_or_different"
    return None


def _capture_stratum(runtime, turn, manifest):
    diagnostics = manifest.get("retrieval_diagnostics", {})
    turns = diagnostics.get("turn_ids")
    if not isinstance(turns, list) or (
        content_sha256(turns)
        != manifest["comparison_controls"].get("retrieval_diagnostics")
    ):
        return None
    expected = "detailed" if turn in turns else "ordinary"
    return (
        expected
        if runtime["provenance"].get("retrieval_capture_mode") == expected
        else None
    )


def _timing_reason(pair, strata, arms):
    controls = [arm["comparison_controls"] for arm in arms]
    if (
        not strata[0]
        or strata[0] != strata[1]
        or any(
            not controls[0][key] or controls[0][key] != controls[1][key]
            for key in TIMING_CONTROLS
        )
        or any(
            row["timing_boundary"] != control["timing_boundary"]
            for (row, _, _), control in zip(pair, controls, strict=True)
        )
    ):
        return "timing_controls_unverified_or_different"
    for row, runtime, _ in pair:
        terminal = (
            runtime["provenance"]
            .get("application_measurement", {})
            .get("offsets", {})
            .get("terminal_delivery")
        )
        if (
            type(terminal) not in (int, float)
            or _metric(terminal)["value"] != row["metrics"]["latency_seconds"]["value"]
        ):
            return "timing_measurement_unverified"
    return None


def _paired_row(rows, reason, metric_reason, metrics, *, timing_stratum):
    first, second = rows
    result = {
        "case": first["case"],
        "mode": first["mode"],
        "repetition": first["repetition"],
        "locators": [first["locator"], second["locator"]],
        "outcomes": [first["outcome"], second["outcome"]],
        "deltas": {},
        "unavailable": {},
        "reason": reason,
    }
    for name, left in first["metrics"].items():
        right = second["metrics"][name]
        unavailable = reason or metric_reason(name, first, second)
        if not unavailable and (left["value"] is None or right["value"] is None):
            unavailable = left["reason"] or right["reason"] or "metric_unavailable"
        if unavailable:
            result["unavailable"][name] = unavailable
            continue
        result["deltas"][name] = right["value"] - left["value"]
        stratum = timing_stratum if name == "latency_seconds" else "all_eligible"
        metrics[name, stratum].append((left["value"], right["value"]))
    return result


def _delivery_availability(runtime):
    status = runtime["provenance"].get("delivery_evidence_status", {})
    return {
        key: status.get(key)
        if status.get(key) in DELIVERY_AVAILABILITY
        else "unavailable"
        for key in ("analyst_input", "admitted_response", "graph")
    }


def _runtime_pair(pair, planned_turn, arms, sources, metrics, serving=None):
    strata = tuple(
        _capture_stratum(runtime, planned_turn[2]["id"], source["manifest"])
        for (_, runtime, _), source in zip(pair, sources, strict=True)
    )
    timing = _timing_reason(pair, strata, arms)

    def metric_reason(name, _left, _right):
        if name in JUDGE_METRICS.values():
            return "outside_runtime_comparison"
        return timing if name == "latency_seconds" else None

    reason = _runtime_reason(
        pair, planned_turn, arms, sources, fixed_route=serving is not None
    )
    evidence = {}
    if serving is not None:
        serving_reason, status = _fixed_pair_serving(serving)
        reason = reason or serving_reason
        evidence["serving_evidence"] = status
    return {
        **_paired_row(
            tuple(item[0] for item in pair),
            reason,
            metric_reason,
            metrics,
            timing_stratum=strata[0],
        ),
        "capture_strata": list(strata),
        "evidence_capture": [row["evidence_capture"] for row, _, _ in pair],
        "delivery_evidence_availability": [
            _delivery_availability(runtime) for _, runtime, _ in pair
        ],
        **evidence,
    }


def _prepared_rows(run, source, expected):
    manifest, artifacts = source["manifest"], source["artifacts"]
    cases = list(_parse_rows(artifacts["case_results.jsonl"]))
    actual = list(_parse_rows(artifacts["actual_evidence.jsonl"]))
    if len(cases) != len(actual) or len(cases) != len(expected):
        return None
    rows = {}
    for case, (_, result), (_, evidence), row in zip(
        expected, cases, actual, run["rows"], strict=True
    ):
        if any(
            (item.get("mode"), item.get("case_id")) != case
            for item in (result, evidence)
        ):
            return None
        if any(
            result.get(key) != evidence.get(key) for key in ("variant", "observability")
        ):
            return None
        rows[case] = row
    return (
        rows
        if manifest["comparison_controls"]["case_set"] == content_sha256(expected)
        else None
    )


def _prepared_comparison(runs, sources, declaration, result):
    manifests = [source["manifest"] for source in sources]
    arms = [run["provenance"] for run in runs]
    full = _prepared_ids(manifests[0].get("full_prepared_cases"))
    selected = _prepared_ids(declaration["candidate_cases"])
    if (
        not full
        or full != _prepared_ids(manifests[1].get("full_prepared_cases"))
        or [item for item in full if item in selected] != selected
        or any(
            _prepared_ids(manifest.get("planned_prepared_cases")) != planned
            for manifest, planned in zip(manifests, (full, selected), strict=True)
        )
    ):
        result["reason"] = "registered_population_unverified"
        return result
    left, right = (
        _prepared_rows(run, source, planned)
        for run, source, planned in zip(runs, sources, (full, selected), strict=True)
    )
    if left is None or right is None:
        result["reason"] = "registered_population_unverified"
        return result

    labels = {
        "status": "reviewed",
        "benchmark_sha256": declaration["contract_sha256"],
        "storage_manifest_sha256": arms[0]["storage_manifest_sha256"],
        "assets_sha256": manifests[0]["baseline_controls"]["snapshot_assets"][
            "assets_sha256"
        ],
    }
    verified_labels = all(
        base.get("snapshot_label_binding") == labels
        and arm["comparison_controls"]["label_snapshot_verified"] is True
        for base, arm in zip(manifests, arms, strict=True)
    )
    if not verified_labels:
        arms = [
            {
                **arm,
                "comparison_controls": {
                    **arm["comparison_controls"],
                    "label_snapshot_verified": False,
                },
            }
            for arm in arms
        ]
    metrics = defaultdict(list)
    for case in selected:
        a, b = left[case], right[case]
        verified = all(
            _prepared_variant_matches(
                row, manifest["baseline_controls"]["retrieval_configuration"]
            )
            for row, manifest in zip((a, b), manifests, strict=True)
        )
        result["pairs"].append(
            _paired_row(
                (a, b),
                None if verified else "retrieval_setup_unverified_or_different",
                lambda name, first, second: _declared_metric_reason(
                    name, first, second, arms, "retrieval", "retrieval_configuration"
                ),
                metrics,
                timing_stratum="prepared_retrieval_call",
            )
        )
    excluded = [
        {"locator": row["locator"], "reason": "baseline_only_by_plan"}
        for case, row in left.items()
        if case not in right
    ]
    result["selection"] = {
        "baseline_planned_cases": len(left),
        "candidate_planned_cases": len(right),
        "baseline_omitted_cases": len(left) - len(right),
    }
    result["availability"]["snapshot_label_binding"] = (
        "verified" if verified_labels else "unavailable"
    )
    return _finish_comparison(runs, sources, result, metrics, excluded)


def _prepared_variant_matches(row, config):
    if row["variant"] != config[f"{row['mode']}_variant"]:
        return False
    expected = (
        config["reranker"]
        if row["mode"] == "analyst"
        and row["variant"] in ("optimized", "source_vector_only")
        else "not_invoked"
    )
    return row["effective_reranker"] == expected


def _comparison_result(runs, declaration, plan_sha256):
    scope = (
        "fixture_rehearsal"
        if all(run["provenance"]["comparison_fixture"] for run in runs)
        else "empirical"
    )
    return {
        "status": "exploratory",
        "reason": None,
        "declaration": {
            "schema_version": DECLARATION_VERSION,
            "kind": declaration["kind"],
            "scope": scope,
            "question_sha256": content_sha256(declaration["question"]),
            "plan_sha256": plan_sha256,
            "treatment": declaration["treatment"],
        },
        "treatment_differences": [],
        "matched_cases": 0,
        "matched_identities": 0,
        "unmatched": {"left": len(runs[0]["rows"]), "right": len(runs[1]["rows"])},
        "metric_pairs": {},
        "metric_summaries": {},
        "pairs": [],
        "selection": {},
        "availability": {},
    }


def _finish_comparison(runs, sources, result, metrics, excluded):
    eligible = set()
    for pair in result["pairs"]:
        if pair["deltas"]:
            eligible.update(pair["locators"])
        else:
            excluded.extend(
                {
                    "locator": locator,
                    "reason": pair["reason"] or "no_eligible_measurements",
                }
                for locator in pair["locators"]
            )
    for (name, stratum), values in metrics.items():
        first, second = zip(*values, strict=True)
        result["metric_summaries"].setdefault(name, {})[stratum] = {
            "pairs": len(values),
            "left_mean": fmean(first),
            "right_mean": fmean(second),
        }
        result["metric_pairs"][name] = result["metric_pairs"].get(name, 0) + len(values)
    result["selection"].update(
        collected_outcomes=[run["counts"] for run in runs],
        collected_populations=[
            dict(
                Counter(
                    row.get("evidence_population", "prepared_retrieval")
                    for row in run["rows"]
                )
            )
            for run in runs
        ],
        excluded=excluded,
    )
    result["matched_cases"] = len(eligible) // 2
    result["matched_identities"] = len(result["pairs"])
    result["unmatched"] = dict(
        zip(
            ("left", "right"),
            (len(run["rows"]) - result["matched_identities"] for run in runs),
            strict=True,
        )
    )
    result["treatment_differences"] = [result["declaration"]["treatment"]["field"]]
    result["availability"]["index_build_attestation"] = sources[0]["manifest"][
        "baseline_controls"
    ]["snapshot_assets"]["index_build_attestation"]
    result["status"] = "paired" if eligible else "exploratory"
    result["reason"] = None if eligible else "no_eligible_measurements"
    for run in runs:
        rows = [row for row in run["rows"] if row["locator"] in eligible]
        run["counts"] = _outcome_counts(rows)
        run["scored_observation_usage"] = _scored_observation_usage(rows)
    return result


def compare_registered_runs(runs, sources, declaration):
    """Compare only the preregistered subset, preserving public locator resolution."""
    plan_sha256 = _declaration_plan(declaration)
    result = _comparison_result(runs, declaration, plan_sha256)
    if reason := _registered_controls_reason(runs, sources, declaration, plan_sha256):
        result["reason"] = reason
        return result
    if declaration["kind"] == "retrieval":
        return _prepared_comparison(runs, sources, declaration, result)
    planned = _application_plan(sources, declaration["candidate_task_ids"])
    if planned is None:
        result["reason"] = "registered_population_unverified"
        return result
    baseline, candidate = (
        _application_rows(run, source, turns)
        for run, source, turns in zip(runs, sources, planned, strict=True)
    )
    if baseline is None or candidate is None:
        result["reason"] = "registered_population_unverified"
        return result
    left, left_stops = baseline
    right, right_stops = candidate
    arms = [run["provenance"] for run in runs]
    controls = [source["manifest"]["baseline_controls"] for source in sources]
    serving = None
    if controls[0].get("serving_evidence_policy") == FIXED_ROUTE_EVIDENCE_POLICY:
        serving = [{}, {}]
        result["availability"]["serving_evidence_policy"] = FIXED_ROUTE_EVIDENCE_POLICY
        for arm, rows, control in zip(serving, (left, right), controls, strict=True):
            for turn, (row, runtime, _) in rows.items():
                arm[turn] = _fixed_serving_evidence(runtime, control["role_serving"])
                row["serving_evidence"] = arm[turn][1]
    metrics = defaultdict(list)
    excluded = []
    for turn, (row, _, _) in left.items():
        if turn not in right:
            excluded.append(
                {
                    "locator": row["locator"],
                    "reason": "candidate_unsubmitted"
                    if turn in planned[1]
                    else "baseline_only_by_plan",
                }
            )
            continue
        result["pairs"].append(
            _runtime_pair(
                (left[turn], right[turn]),
                planned[1][turn],
                arms,
                sources,
                metrics,
                serving=[arm[turn] for arm in serving] if serving is not None else None,
            )
        )
    excluded.extend(
        {"locator": row["locator"], "reason": "baseline_unsubmitted"}
        for turn, (row, _, _) in right.items()
        if turn not in left
    )
    result["selection"] = {
        "baseline_planned_turns": len(planned[0]),
        "baseline_observed_turns": len(left),
        "baseline_unsubmitted_turns": len(left_stops),
        "candidate_planned_turns": len(planned[1]),
        "candidate_observed_turns": len(right),
        "candidate_unsubmitted_turns": len(right_stops),
        "baseline_omitted_turns": len(planned[0]) - len(planned[1]),
        "unsubmitted": {
            arm: [
                {"case": _identifier(turn), "reason": stops[turn]}
                for turn in scope
                if turn in stops
            ]
            for arm, scope, stops in zip(
                ("baseline", "candidate"),
                planned,
                (left_stops, right_stops),
                strict=True,
            )
        },
    }
    return _finish_comparison(runs, sources, result, metrics, excluded)
