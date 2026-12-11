"""Project selected run artifacts into an offline, public-safe comparison."""

import hashlib
import json
import math
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from backend.evaluation.evaluation_reporting import (
    content_sha256,
    registered_task_execution,
)

CHECK_STATUSES = ("pass", "fail", "not_observed", "not_applicable")
CHECK_NAMES = (
    "artifact_present",
    "basic_loop_detector",
    "edge_count_max",
    "edge_count_min",
    "final_response_present",
    "forbidden_agents",
    "forbidden_failures",
    "forbidden_tools",
    "latency_seconds",
    "logical_llm_calls",
    "no_dangling_edges",
    "node_count_max",
    "node_count_min",
    "one_tool_per_worker",
    "provider_attempts",
    "request_scope",
    "request_scope_allowed",
    "requested_modality",
    "required_agents",
    "required_failures",
    "required_nodes",
    "required_tools",
    "retries",
    "retrieval_outcome",
    "retrieval_status",
    "sources_exhausted",
    "tavily_searches",
    "terminated",
    "total_tokens",
    "worker_sequence",
    "worker_steps",
)
RUN_KINDS = ("retrieval", "offline", "live", "judge")
POPULATIONS = ("scripted_benchmark", "fault_injection", "generated_response")
CONTROL_DIGESTS = (
    "environment",
    "corpus",
    "index_generation",
    "case_set",
    "prompts",
    "settings",
    "tools",
    "branch_policy",
    "evidence_semantics",
    "judge_settings",
    "human_labels",
    "judge_model",
    "routing_policy",
    "index_embedder_sha256",
)
VARIANTS = ("optimized", "source_vector_only", "legacy_vector_context", "not_run")
RERANKERS = (
    "disabled",
    "sentence_transformers",
    "ollama_llm_rerank",
    "fallback",
    "partial",
    "not_invoked",
)
PROVIDER_PUBLIC_MODELS = ("openrouter/free",)
PROVIDERS = ("openrouter", "ollama", "openai", "google", "anthropic", "azure", "groq")
RETRIEVAL_TIMING = (
    "retrieval calls only; excludes initialization, evidence normalization and scoring"
)
RETRIEVAL_METRICS = (
    "context_precision_at_10",
    "context_recall",
    "evidence_chunk_recall",
    "concept_recall",
    "relation_recall",
    "retrieval_adequate",
    "retrieval_error_count",
    "forbidden_evidence_count",
    "source_forbidden_evidence_count",
    "dangling_edge_count",
    "chunk_node_count",
)
RUNTIME_METRICS = (
    "worker_steps",
    "tool_calls",
    "graph_nodes",
    "graph_edges",
    "path_efficiency_ratio",
    "loop_detected",
    "repeated_action_count",
    "output_limit_hit",
    "tool_selection_correct",
    "tool_argument_valid",
    "fallback_correct",
    "unnecessary_web",
)
USAGE = (
    "logical_llm_calls",
    "provider_attempts",
    "retries",
    "tavily_searches",
    "input_tokens",
    "output_tokens",
    "total_tokens",
)
JUDGE_METRICS = {
    "claim_faithfulness": "claim_faithfulness",
    "conversational_continuity": "conversational_continuity",
    "mentor_pedagogy": "pedagogy",
    "analyst_usefulness": "analyst_usefulness",
    "graph_usefulness": "graph_usefulness",
}
SNAPSHOT_ERRORS = (
    "snapshot_missing",
    "snapshot_mismatch",
    "labels_missing",
    "retrieval_failed",
)
ARTIFACTS = (
    "manifest.json",
    "case_results.jsonl",
    "runtime_records.jsonl",
    "judge_results.jsonl",
    "partial_runtime_records.jsonl",
    "partial_judge_results.jsonl",
    "actual_evidence.jsonl",
    "task_observations.json",
    "task_summary.json",
    "task_suite.json",
)


def _choice(value, choices):
    return value if isinstance(value, str) and value in choices else None


def _digest(value):
    return (
        value
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
        else None
    )


def _verified_embedder_identity(value):
    if (
        not isinstance(value, dict)
        or value.get("method") != "local_huggingface_tree_v1"
    ):
        return None
    digest = _digest(value.get("sha256"))
    if digest is None:
        return None
    return {"method": "local_huggingface_tree_v1", "sha256": digest}


def _fingerprint(value):
    return (
        value
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{24}|[0-9a-f]{64}", value)
        else None
    )


def _identifier(value):
    # Arbitrary strings in IDs may be paths, secrets or user input.
    if not isinstance(value, str) or not value:
        return None
    return hashlib.sha256(value.encode()).hexdigest()[:20]


def _run_id(value):
    if isinstance(value, str) and re.fullmatch(
        r"[0-9]{8}T[0-9]{6}Z_(retrieval|offline|live|judge)_[0-9a-f]{8}", value
    ):
        return value
    return _identifier(value)


def _snapshot(value):
    if not isinstance(value, str):
        return None
    digests = [_digest(item.rpartition("@sha256:")[2]) for item in value.split("; ")]
    return sorted(digests) if all(digests) else None


def _count(value):
    return value if type(value) is int and 0 <= value <= 10**12 else None


def _metric(value, reason="not_recorded"):
    if type(value) in (int, float) and 0 <= value <= 10**12 and math.isfinite(value):
        return {"value": value, "reason": None}
    if type(value) is bool:
        return {"value": value, "reason": None}
    return {"value": None, "reason": reason}


def _metrics(source, keys):
    return {name: _metric(source.get(name)) for name in keys}


def _read_rows(folder, name):
    path = folder / name
    if not path.is_file():
        return []
    return _parse_rows(path.read_bytes())


def _parse_rows(payload):
    rows = []
    for line_number, line in enumerate(payload.decode("utf-8").splitlines(), 1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("expected an object in a selected JSONL artifact")
            rows.append((line_number, value))
    return rows


def _runtime_key(row):
    case, observation = row.get("scenario_id"), row.get("run_id")
    repetition = _count(row.get("repetition"))
    if (
        not isinstance(case, str)
        or not case
        or not isinstance(observation, str)
        or not observation
        or not repetition
    ):
        raise ValueError("runtime row lacks a complete observation identity")
    return case, repetition, observation


def _runtime_index(rows):
    indexed = {}
    observations = set()
    for _, row in rows:
        key = _runtime_key(row)
        if key[2] in observations:
            raise ValueError("duplicate runtime observation identity")
        observations.add(key[2])
        indexed[key] = row
    return indexed


def _provider_identity(provider, model):
    return {
        "provider": _choice(provider, PROVIDERS) or _identifier(provider),
        "model": _choice(model, PROVIDER_PUBLIC_MODELS) or _identifier(model),
    }


def _judge_rows(judgment_bytes, manifest, records, record_bytes):
    if judgment_bytes is None:
        return {}, True
    source = manifest.get("invocation", {})
    if not (
        _digest(source.get("source_records_file_sha256"))
        and manifest.get("runtime_records_sha256")
        == hashlib.sha256(record_bytes).hexdigest()
        and manifest.get("judge_results_sha256")
        == hashlib.sha256(judgment_bytes).hexdigest()
    ):
        return {}, True

    grouped = {}
    unproven = False
    for line, row in _parse_rows(judgment_bytes):
        key = _runtime_key(row)
        record = records.get(key)
        name = JUDGE_METRICS.get(row.get("dimension"))
        if not (
            record is not None
            and _count(record.get("scenario_version"))
            and record.get("scenario_version") == row.get("scenario_version")
            and name
        ):
            unproven = True
            continue
        attached = grouped.setdefault(key, {})
        if name in attached:
            raise ValueError("duplicate judge dimension for a source observation")
        status = _choice(row.get("status"), ("success", "skipped", "error"))
        value = (
            row.get("grounded_claim_rate")
            if name == "claim_faithfulness"
            else row.get("score")
        )
        metric = (
            _metric(value)
            if status == "success"
            else _metric(None, status or "not_recorded")
        )
        attached[name] = {
            **metric,
            "status": status,
            "rubric": _choice(row.get("rubric_version"), ("runtime-semantic-v2",)),
            "usage": _metrics(row.get("usage", {}), USAGE),
            "configured": _provider_identity(
                row.get("judge_provider"), row.get("judge_model")
            ),
            "observed": _provider_identity(
                row.get("observed_provider"), row.get("observed_model")
            ),
            "http_status": _count(row.get("http_status_code")),
            "source_line": line,
            "source_bound": row.get("source_observation_sha256")
            == content_sha256(record),
            "admitted_source_bound": all(
                _digest(record.get("provenance", {}).get(key))
                and row.get(key) == record["provenance"][key]
                for key in ("delivery_sha256", "admitted_evidence_sha256")
            )
            and (
                name != "claim_faithfulness"
                or "application_judge_evidence" not in record.get("provenance", {})
                or row.get("judge_evidence_sha256")
                == record["provenance"]["application_judge_evidence"].get(
                    "judge_evidence_sha256"
                )
                is not None
            ),
        }
    return grouped, unproven


def _retrieval_row(result):
    scores = _metrics(result.get("scores", {}), RETRIEVAL_METRICS)
    scores["retrieval_sufficiency"] = _metric(None, "no_sufficiency_rubric")
    diagnostic = result.get("diagnostics", {})
    review_status = _choice(
        diagnostic.get("context_relevance_review_status"), ("reviewed", "needs_review")
    )
    for key in ("context_precision_at_10", "context_recall"):
        if scores[key]["value"] is None:
            reason = _choice(
                diagnostic.get("context_relevance_unavailable_reason"), SNAPSHOT_ERRORS
            )
            scores[key]["reason"] = reason or "no_reviewed_measurement"
    observation = result.get("observability", {})
    boundary = _choice(observation.get("timing_boundary"), (RETRIEVAL_TIMING,))
    scores["latency_seconds"] = _metric(observation.get("retrieval_seconds"))
    return {
        "mode": _choice(result.get("mode"), ("analyst", "visualizer")),
        "variant": _choice(result.get("variant"), VARIANTS),
        "effective_reranker": _choice(
            observation.get("effective_reranker_mode"), RERANKERS
        ),
        "measurement_valid": _choice_bool(
            observation.get("comparison_measurement_valid")
        ),
        "checks": [
            {"check": code, "status": "not_observed", "gating": False}
            for code in (
                "concepts",
                "relations",
                "graph_shape",
                "graph_forbidden_evidence",
            )
            if code in result.get("unavailable_checks", [])
        ],
        "timing_boundary": "prepared_retrieval_call" if boundary else None,
        "relevance_review": review_status,
        "relevance_snapshot": _snapshot(
            diagnostic.get("context_relevance_storage_snapshot")
        ),
        "metrics": scores,
        "failure_codes": ["retrieval_contract_failed"]
        if result.get("passed") is False
        else [],
    }


def _choice_bool(value):
    return value if type(value) is bool else None


def _runtime_row(result, record, judges):
    metrics = _metrics(result.get("metrics", {}), RUNTIME_METRICS)
    metrics["retrieval_sufficiency"] = _metric(None, "no_sufficiency_rubric")
    metrics["latency_seconds"] = _metric(
        result.get("metrics", {}).get("latency_seconds")
    )
    metrics.update(
        (name, judges.get(name, _metric(None, "no_judge_result")))
        for name in JUDGE_METRICS.values()
    )
    mode = _choice(
        result.get("source_mode"), ("offline_trace", "controlled_live", "scripted")
    )
    boundary = {
        "offline_trace": "exported_root_span",
        "controlled_live": "controlled_workflow",
        "scripted": "scripted_fixture",
    }.get(mode)
    checks = [
        {
            "dimension": _choice(
                check.get("dimension"),
                (
                    "routing",
                    "scope",
                    "tools",
                    "retrieval",
                    "fallback",
                    "answer",
                    "modality",
                    "termination",
                    "graph",
                    "reliability",
                    "budget",
                ),
            ),
            "check": _choice(check.get("name"), CHECK_NAMES)
            or _identifier(check.get("name")),
            "status": _choice(check.get("status"), CHECK_STATUSES),
            "gating": _choice_bool(check.get("gating")),
        }
        for check in result.get("checks", [])
    ]
    usage_method = _choice(
        record.get("usage", {}).get("usage_method"), ("event_unique_v1",)
    )
    usage = _metrics(result.get("metrics", {}), USAGE)
    if usage_method is None:
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            usage[name] = _metric(None, "usage_method_unverified")
    source_provenance = record.get("provenance", {})
    population = _choice(
        record.get("evidence_population")
        or source_provenance.get("evidence_population"),
        POPULATIONS,
    )
    if mode == "scripted" and population == "generated_response":
        population = None
    serving = source_provenance.get("serving", {})
    branch = source_provenance.get("episode_branch", {})
    models = [
        {
            **(
                {"role": item["role"]}
                if item.get("role")
                in {
                    "orchestrator",
                    "retriever",
                    "researcher_with_tools",
                    "researcher_structured",
                    "analyst",
                    "mentor",
                    "visualizer",
                }
                else {}
            ),
            "configured": _provider_identity(
                item.get("configured_provider"), item.get("configured_model")
            ),
            "observed": _provider_identity(item.get("provider"), item.get("model")),
        }
        for item in record.get("providers", [])
    ]
    return {
        "mode": mode,
        "evidence_population": population or "unresolved",
        "execution_sha256": content_sha256(record) if record else None,
        "input_sha256": content_sha256(record["input"]) if "input" in record else None,
        "episode": {
            "task": _identifier(branch.get("task")),
            "branch": _identifier(branch.get("branch")),
            "policy": _digest(branch.get("policy_sha256")),
            "scoring_intent": _digest(branch.get("scoring_intent_sha256")),
            "response_dependent": _choice_bool(branch.get("response_dependent")),
        }
        if branch
        else None,
        "serving": {
            "configured": _digest(serving.get("configured_sha256")),
            "observed": _digest(serving.get("observed_sha256")),
            "fallback_disabled": _choice_bool(serving.get("fallback_disabled")),
        },
        "scenario_version": _count(result.get("scenario_version")),
        "checks": checks,
        "failure_codes": [
            _identifier(code)
            for code in result.get("failure_types", [])
            if isinstance(code, str)
        ],
        "timing_boundary": (
            _choice(
                source_provenance.get("timing_boundary"),
                ("reflex_application", "reflex_browser"),
            )
            or boundary
        )
        if record
        else None,
        "evidence_capture": _choice(
            record.get("evidence_capture_status"),
            ("captured", "unavailable", "not_applicable"),
        ),
        "source_fingerprint": _fingerprint(
            source_provenance.get("evaluation_fingerprint")
        ),
        "analyst_variant": _choice(
            source_provenance.get("analyst_retrieval_mode"), VARIANTS
        ),
        "visualizer_variant": _choice(
            source_provenance.get("visualizer_retrieval_mode"), VARIANTS
        ),
        "metrics": metrics,
        "usage": usage,
        "usage_method": usage_method,
        "models": models,
    }


def _load_run(folder, *, comparison_source=None):
    manifest_path = folder / "manifest.json"
    if not folder.is_dir():
        raise ValueError("selected run directory does not exist")
    manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else None
    manifest = json.loads(manifest_bytes) if manifest_bytes is not None else {}
    kind = _choice(manifest.get("run_kind"), RUN_KINDS)
    status = _choice(manifest.get("status"), ("completed", "failed")) or "incomplete"
    config = manifest.get("configuration_snapshot", {}).get(
        "executor_configuration", {}
    )
    budget = config.get("evaluation_guard") or config.get("evaluation_budget") or {}
    registered_digests = manifest.get("artifact_sha256") or {}
    artifact_bytes = {
        name: (folder / name).read_bytes()
        for name in ARTIFACTS[1:]
        if not name.startswith("partial_")
        and (folder / name).is_file()
        and (name != "task_suite.json" or name in registered_digests)
    }
    raw_controls = manifest.get("comparison_controls", {})
    controls = {key: _digest(raw_controls.get(key)) for key in CONTROL_DIGESTS}
    if "retrieval_diagnostics" in raw_controls:
        controls["retrieval_diagnostics"] = _digest(
            raw_controls["retrieval_diagnostics"]
        )
    controls.update(
        cache_state=_choice(
            raw_controls.get("cache_state"), ("cold", "warm", "cached", "replayed")
        ),
        offered_concurrency=_count(raw_controls.get("offered_concurrency")) or None,
        label_snapshot_verified=_choice_bool(
            raw_controls.get("label_snapshot_verified")
        ),
        timing_boundary=_choice(
            raw_controls.get("timing_boundary"),
            (
                "prepared_retrieval_call",
                "controlled_workflow",
                "reflex_application",
                "reflex_browser",
            ),
        ),
    )
    verified_storage = raw_controls.get("verified_storage_manifest_sha256")
    if (
        isinstance(verified_storage, list)
        and verified_storage
        and all(map(_digest, verified_storage))
    ):
        controls["verified_storage_manifest_sha256"] = sorted(verified_storage)
    else:
        controls["verified_storage_manifest_sha256"] = None
    provenance = {
        "run_id": _run_id(manifest.get("run_id") or folder.name),
        "kind": kind,
        "status": status,
        "fingerprint": _fingerprint(manifest.get("evaluation_fingerprint")),
        "comparison_fixture": manifest.get("comparison_fixture") is True,
        "comparison_plan_sha256": _digest(manifest.get("comparison_plan_sha256")),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()
        if manifest_bytes is not None
        else None,
        "artifact_sha256": {
            name: hashlib.sha256(data).hexdigest()
            for name, data in artifact_bytes.items()
        },
        "comparison_controls": controls,
        "contract_sha256": _digest(
            manifest.get("scenario_contract_sha256")
            or manifest.get("benchmark_contract_sha256")
        ),
        "storage_manifest_sha256": _snapshot(manifest.get("storage_snapshot")),
        "embedder_identity": _verified_embedder_identity(
            manifest.get("embedder_identity")
        ),
        "storage_backend": _choice(
            manifest.get("storage_backend"), ("local", "remote")
        ),
        "mode": _choice(manifest.get("mode"), ("analyst", "visualizer", "both")),
        "analyst_variant": _choice(
            manifest.get("analyst_variant") or config.get("analyst_retrieval_mode"),
            VARIANTS,
        ),
        "visualizer_variant": _choice(
            manifest.get("visualizer_variant")
            or config.get("visualizer_retrieval_mode"),
            VARIANTS,
        ),
        "reranker": _choice(manifest.get("analyst_reranker_mode"), RERANKERS),
        "judge": _provider_identity(
            config.get("judge_provider"), config.get("judge_model")
        ),
    }
    diagnostics = []
    if any(
        name in ARTIFACTS
        and (
            not _digest(expected) or expected != provenance["artifact_sha256"].get(name)
        )
        for name, expected in registered_digests.items()
    ):
        diagnostics.append("canonical_artifact_digest_mismatch")
    rows = []
    if status == "completed":
        if kind is None or not (folder / "case_results.jsonl").is_file():
            raise ValueError(
                "completed run lacks a supported kind or canonical case results"
            )
        results = _parse_rows(artifact_bytes["case_results.jsonl"])
        records = {}
        record_lines = {}
        judges = {}
        if kind != "retrieval":
            result_index = _runtime_index(results)
            record_bytes = artifact_bytes.get("runtime_records.jsonl", b"")
            record_rows = _parse_rows(record_bytes)
            records = _runtime_index(record_rows)
            record_lines = {_runtime_key(row): line for line, row in record_rows}
            if records.keys() != result_index.keys():
                diagnostics.append("runtime_record_unpaired")
            if kind == "judge":
                judges, unproven = _judge_rows(
                    artifact_bytes.get("judge_results.jsonl"),
                    manifest,
                    records,
                    record_bytes,
                )
                if unproven or judges.keys() - result_index.keys():
                    diagnostics.append("unproven_judge_association")
        identities = set()
        for line, result in results:
            if kind == "retrieval":
                case, repetition, observation = result.get("case_id"), None, None
                projected = _retrieval_row(result)
                execution_line = None
            else:
                case, repetition, observation = key = _runtime_key(result)
                record = records.get(key, {})
                if record and any(
                    record.get(name) != result.get(name)
                    for name in ("source_mode", "scenario_version")
                ):
                    raise ValueError(
                        "runtime result and record disagree on observation provenance"
                    )
                projected = _runtime_row(result, record, judges.get(key, {}))
                execution_line = record_lines.get(key)
            identity = (case, projected["mode"], repetition)
            if not isinstance(case, str) or not case or identity in identities:
                raise ValueError("missing case identity or ambiguous case/repetition")
            identities.add(identity)
            passed = _choice_bool(result.get("passed"))
            rows.append(
                {
                    "case": _identifier(case),
                    "repetition": repetition,
                    "observation": _identifier(observation),
                    "outcome": "passed"
                    if passed is True
                    else "failed"
                    if passed is False
                    else "unscored",
                    "source_artifact": "case_results.jsonl",
                    "source_line": line,
                    "locator": content_sha256([provenance["manifest_sha256"], line]),
                    "execution_line": execution_line,
                    **projected,
                    "metrics": {
                        **projected["metrics"],
                        "answer_completeness": _metric(None, "no_completeness_rubric"),
                    },
                }
            )
    checkpoints = {}
    if status != "completed":
        for name in ("partial_runtime_records.jsonl", "partial_judge_results.jsonl"):
            if (folder / name).is_file():
                try:
                    checkpoints[name] = len(_read_rows(folder, name))
                except ValueError:
                    checkpoints[name] = None
                    if "malformed_checkpoint" not in diagnostics:
                        diagnostics.append("malformed_checkpoint")
    if comparison_source is not None:
        comparison_source.update(manifest=manifest, artifacts=artifact_bytes)
    return {
        "provenance": provenance,
        "rows": rows,
        "counts": _outcome_counts(rows),
        "diagnostics": diagnostics,
        "checkpoints": checkpoints,
        "scored_observation_usage": _scored_observation_usage(rows),
        "spending": {
            "provider_attempts": _metric(
                budget.get(
                    "provider_attempts",
                    0 if kind == "offline" and status == "completed" else None,
                )
            ),
            "web_attempts": _metric(
                budget.get(
                    "web_attempts",
                    0 if kind == "offline" and status == "completed" else None,
                )
            ),
        },
    }


def _outcome_counts(rows):
    counts = {
        key: sum(row["outcome"] == key for row in rows)
        for key in ("passed", "failed", "unscored")
    }
    counts["scored"] = counts["passed"] + counts["failed"]
    counts["rows"] = len(rows)
    return counts


def _scored_observation_usage(rows):
    attempts = [
        row["usage"]["provider_attempts"]["value"]
        for row in rows
        if row["outcome"] != "unscored" and "usage" in row
    ]
    observed = [value for value in attempts if _count(value) is not None]
    return {
        "provider_attempts": _metric(
            sum(observed) if observed and len(observed) == len(attempts) else None,
            "observation_usage_incomplete",
        ),
        "attempt_counts_available": len(observed),
    }


def _compare(left, right):
    arms = [left["provenance"], right["provenance"]]
    differences = [
        name
        for name in (
            "kind",
            "mode",
            "analyst_variant",
            "visualizer_variant",
            "embedder_identity",
            "reranker",
            "judge",
        )
        if arms[0][name] != arms[1][name]
    ]
    if [row.get("models") for row in left["rows"]] != [
        row.get("models") for row in right["rows"]
    ]:
        if any(row.get("models") for run in (left, right) for row in run["rows"]):
            differences.append("runtime_model_observations")
    result = {
        "status": "exploratory",
        "reason": None,
        "treatment_differences": differences,
        "matched_cases": 0,
        "pairs": [],
    }
    if any(arm["status"] != "completed" for arm in arms):
        result["reason"] = "incomplete_input"
    elif any(arm["kind"] != "retrieval" for arm in arms):
        result["reason"] = "runtime_or_judge_treatment_not_verified"
    elif any(arm["embedder_identity"] is None for arm in arms):
        result["reason"] = "embedder_identity_unverified"
    elif arms[0]["embedder_identity"] != arms[1]["embedder_identity"]:
        result["reason"] = "embedder_identity_mismatch"
    elif any(
        not arms[0][key] or arms[0][key] != arms[1][key]
        for key in (
            "fingerprint",
            "contract_sha256",
            "storage_manifest_sha256",
            "storage_backend",
        )
    ):
        result["reason"] = "input_identity_missing_or_different"
    if result["reason"]:
        return result

    right_rows = {
        (row["case"], row["mode"]): row for row in right["rows"] if row["mode"]
    }
    for a in left["rows"]:
        b = right_rows.get((a["case"], a["mode"]))
        if b is None:
            continue
        deltas = {}
        unavailable = {}
        for name, metric in a["metrics"].items():
            first, second = metric["value"], b["metrics"][name]["value"]
            if type(first) not in (int, float) or type(second) not in (int, float):
                unavailable[name] = "metric_unavailable"
                continue
            if a["measurement_valid"] is False or b["measurement_valid"] is False:
                unavailable[name] = "retrieval_measurement_invalid"
                continue
            if name in ("context_precision_at_10", "context_recall") and any(
                row["relevance_review"] != "reviewed"
                or row["relevance_snapshot"] != arms[0]["storage_manifest_sha256"]
                for row in (a, b)
            ):
                unavailable[name] = "review_snapshot_unverified"
                continue
            if name == "latency_seconds" and (
                not a["timing_boundary"] or a["timing_boundary"] != b["timing_boundary"]
            ):
                unavailable[name] = "timing_boundary_unverified"
                continue
            if a["variant"] != b["variant"] and name in (
                "graph_nodes",
                "graph_edges",
                "dangling_edge_count",
                "chunk_node_count",
            ):
                unavailable[name] = "graph_measurement_scope_differs"
                continue
            deltas[name] = second - first
        result["pairs"].append(
            {
                "case": a["case"],
                "mode": a["mode"],
                "deltas": deltas,
                "unavailable": unavailable,
            }
        )
    result["matched_cases"] = len(result["pairs"])
    result["status"] = "paired" if result["pairs"] else "exploratory"
    result["reason"] = None if result["pairs"] else "no_compatible_cases"
    return result


DECLARED_TREATMENTS = {
    "retrieval": ("embedder_identity",),
    "runtime": ("prompts", "serving_identity", "routing_policy"),
    "judge": ("judge_model", "judge_settings", "prompts"),
}
RETRIEVAL_CONTROLS = ("corpus", "index_generation", "settings")
RUNTIME_CONTROLS = (
    "prompts",
    "settings",
    "tools",
    "branch_policy",
    "evidence_semantics",
    "routing_policy",
    "verified_storage_manifest_sha256",
)
JUDGE_CONTROLS = ("judge_model", "judge_settings", "human_labels")
TIMING_CONTROLS = ("cache_state", "offered_concurrency", "timing_boundary")
_DIAGNOSTICS_DISABLED = content_sha256([])
LABEL_METRICS = (
    "context_precision_at_10",
    "context_recall",
    "evidence_chunk_recall",
    "concept_recall",
    "relation_recall",
    "retrieval_adequate",
    "forbidden_evidence_count",
    "source_forbidden_evidence_count",
)


def _comparison_value(provenance, field):
    if field == "embedder_identity":
        return (provenance["embedder_identity"] or {}).get("sha256")
    if field == "retrieval_diagnostics":
        return provenance["comparison_controls"].get(field, _DIAGNOSTICS_DISABLED)
    return provenance["comparison_controls"].get(field)


def _comparison_key(row):
    episode = row.get("episode") or {}
    return (
        episode.get("task"),
        row["case"],
        row.get("scenario_version"),
        row["mode"],
        row["repetition"],
    )


def _serving_value(row):
    serving = row["serving"]
    if serving["fallback_disabled"] is not True or not row["models"]:
        return None
    if any(
        not all(model[side].values()) or model[side]["model"] == "openrouter/free"
        for model in row["models"]
        for side in ("configured", "observed")
    ):
        return None
    if not serving["configured"] or not serving["observed"]:
        return None
    observed = sorted(
        {
            (
                item.get("role", ""),
                item["observed"]["provider"],
                item["observed"]["model"],
            )
            for item in row["models"]
        }
    )
    return content_sha256([serving["observed"], observed])


def _row_controls(a, b, field, controls):
    if any(row["evidence_population"] != "generated_response" for row in (a, b)):
        return "ineligible_evidence_population"
    if a["mode"] != "controlled_live" or not a["scenario_version"]:
        return "runtime_source_unverified"
    if not a["execution_sha256"] or not b["execution_sha256"]:
        return "source_observation_missing"
    if a["episode"] or b["episode"]:
        episode = a["episode"]
        if (
            not episode
            or not all(
                episode[key] for key in ("task", "branch", "policy", "scoring_intent")
            )
            or episode["response_dependent"] is None
            or episode != b["episode"]
            or episode["policy"] != controls[0]["branch_policy"]
        ):
            return "episode_branch_incompatible"
    if not (a["episode"] or {}).get("response_dependent") and (
        not a["input_sha256"] or a["input_sha256"] != b["input_sha256"]
    ):
        return "input_identity_missing_or_different"
    if field == "routing_policy":
        if any(
            not row["models"]
            or any(not all(model["observed"].values()) for model in row["models"])
            for row in (a, b)
        ):
            return "routing_identity_unverified"
    else:
        observed = [_serving_value(row) for row in (a, b)]
        if not all(observed):
            return "serving_identity_unverified"
        if field != "serving_identity" and (
            observed[0] != observed[1]
            or a["serving"]["configured"] != b["serving"]["configured"]
            or {
                (item.get("role"), tuple(sorted(item["configured"].items())))
                for item in a["models"]
            }
            != {
                (item.get("role"), tuple(sorted(item["configured"].items())))
                for item in b["models"]
            }
        ):
            return "serving_identity_mismatch"
    return None


def _declared_metric_reason(name, a, b, arms, kind, field):
    first, second = a["metrics"][name], b["metrics"][name]
    controls = [arm["comparison_controls"] for arm in arms]
    if kind == "judge":
        if name not in JUDGE_METRICS.values():
            return "outside_judge_comparison"
        if not all(
            metric.get("source_bound")
            and metric.get("admitted_source_bound")
            and metric.get("rubric")
            for metric in (first, second)
        ):
            return "judge_source_or_rubric_unverified"
        if first["rubric"] != second["rubric"]:
            return "rubric_mismatch"
        if any(
            not all(metric[side].values())
            for metric in (first, second)
            for side in ("configured", "observed")
        ):
            return "judge_identity_unverified"
        if any(
            control["judge_model"]
            != content_sha256([metric["configured"], metric["observed"]])
            for control, metric in zip(controls, (first, second), strict=True)
        ):
            return "judge_identity_unverified"
        if field != "judge_model" and any(
            first[side] != second[side] for side in ("configured", "observed")
        ):
            return "judge_identity_mismatch"
        if (
            field in ("judge_model", "judge_settings")
            and a["execution_sha256"] != b["execution_sha256"]
        ):
            return "judge_inputs_differ"
    elif name in JUDGE_METRICS.values():
        return "outside_runtime_comparison"

    if kind == "retrieval":
        if any(row["measurement_valid"] is not True for row in (a, b)):
            return "retrieval_measurement_invalid"
        if name in LABEL_METRICS and not all(
            control["label_snapshot_verified"] is True for control in controls
        ):
            return "review_snapshot_unverified"
        if name in ("context_precision_at_10", "context_recall") and any(
            row["relevance_review"] != "reviewed"
            or row["relevance_snapshot"] != arm["storage_manifest_sha256"]
            for row, arm in zip((a, b), arms, strict=True)
        ):
            return "review_snapshot_unverified"
    if name == "latency_seconds" and (
        any(
            not controls[0][key] or controls[0][key] != controls[1][key]
            for key in TIMING_CONTROLS
        )
        or a["timing_boundary"] != controls[0]["timing_boundary"]
        or b["timing_boundary"] != controls[1]["timing_boundary"]
        or _comparison_value(arms[0], "retrieval_diagnostics")
        != _comparison_value(arms[1], "retrieval_diagnostics")
    ):
        return "timing_controls_unverified_or_different"
    if first["value"] is None or second["value"] is None:
        return first["reason"] or second["reason"] or "metric_unavailable"
    return None


def _compare_declared(left, right, declaration):
    kind = declaration.get("kind")
    treatment = declaration.get("treatment", {})
    question = declaration.get("question")
    field = treatment.get("field")
    version = "evaluation-comparison-declaration-v1"
    if (
        declaration.get("schema_version") != version
        or not isinstance(question, str)
        or not question.strip()
        or field not in DECLARED_TREATMENTS.get(kind, ())
        or set(declaration)
        != {"schema_version", "kind", "question", "arms", "treatment"}
        or set(treatment) != {"field", "left", "right"}
    ):
        raise ValueError("invalid comparison declaration")
    expected = [treatment.get(side) for side in ("left", "right")]
    if not all(map(_digest, expected)) or expected[0] == expected[1]:
        raise ValueError("declaration requires distinct verified treatment digests")
    arms = [run["provenance"] for run in (left, right)]
    controls = [arm["comparison_controls"] for arm in arms]
    required_kind = {"runtime": "live", "retrieval": "retrieval", "judge": "judge"}[
        kind
    ]
    bindings = [
        {"manifest_sha256": arm["manifest_sha256"], "artifacts": arm["artifact_sha256"]}
        for arm in arms
    ]
    plan_digest = content_sha256(
        {
            "schema_version": version,
            "kind": kind,
            "question": question,
            "treatment": treatment,
        }
    )
    matched_controls = ["environment", "case_set"]
    if kind == "retrieval":
        matched_controls += RETRIEVAL_CONTROLS
    else:
        matched_controls += RUNTIME_CONTROLS
    if kind == "judge":
        matched_controls += JUDGE_CONTROLS
    left_keys = {_comparison_key(row) for row in left["rows"] if row["mode"]}
    right_rows = {_comparison_key(row): row for row in right["rows"] if row["mode"]}
    shared_count = len(left_keys & right_rows.keys())
    result = {
        "status": "exploratory",
        "reason": None,
        "declaration": {
            "schema_version": version,
            "kind": kind,
            "scope": "fixture_rehearsal"
            if all(arm["comparison_fixture"] for arm in arms)
            else "empirical",
            "question_sha256": content_sha256(question),
            "plan_sha256": plan_digest,
            "treatment": treatment,
            "match": [key for key in matched_controls if key != field],
        },
        "treatment_differences": [
            key
            for key in (
                *matched_controls,
                *TIMING_CONTROLS,
                "retrieval_diagnostics",
                "embedder_identity",
            )
            if _comparison_value(arms[0], key) != _comparison_value(arms[1], key)
        ],
        "matched_cases": 0,
        "matched_identities": shared_count,
        "unmatched": {
            "left": len(left["rows"]) - shared_count,
            "right": len(right["rows"]) - shared_count,
        },
        "metric_pairs": {},
        "pairs": [],
    }
    if any(arm["status"] != "completed" for arm in arms):
        result["reason"] = "incomplete_input"
    elif arms[0]["comparison_fixture"] != arms[1]["comparison_fixture"]:
        result["reason"] = "fixture_and_measured_arms_differ"
    elif any(
        "canonical_artifact_digest_mismatch" in run["diagnostics"]
        for run in (left, right)
    ):
        result["reason"] = "canonical_artifact_digest_mismatch"
    elif declaration["arms"] != bindings:
        result["reason"] = "declaration_artifact_mismatch"
    elif any(arm["comparison_plan_sha256"] != plan_digest for arm in arms):
        result["reason"] = "comparison_plan_unverified"
    elif any(
        arm["kind"] != required_kind
        or not arm["fingerprint"]
        or not arm["artifact_sha256"]
        for arm in arms
    ):
        result["reason"] = "arm_identity_unverified"
    elif any(not arm["contract_sha256"] for arm in arms) or (
        kind != "retrieval" and arms[0]["contract_sha256"] != arms[1]["contract_sha256"]
    ):
        result["reason"] = "case_contract_unverified_or_different"
    elif field != "serving_identity" and expected != [
        _comparison_value(arm, field) for arm in arms
    ]:
        result["reason"] = "declared_treatment_unverified"
    elif any(
        not controls[0][key] or controls[0][key] != controls[1][key]
        for key in matched_controls
        if key != field
    ):
        result["reason"] = "required_control_unverified_or_different"
    elif (
        any(
            not arm["storage_manifest_sha256"]
            or arm["storage_manifest_sha256"]
            != control["verified_storage_manifest_sha256"]
            for arm, control in zip(arms, controls, strict=True)
        )
        or not arms[0]["storage_backend"]
        or arms[0]["storage_backend"] != arms[1]["storage_backend"]
    ):
        result["reason"] = "storage_setup_unverified"
    elif (
        kind != "retrieval"
        and arms[0]["storage_manifest_sha256"] != arms[1]["storage_manifest_sha256"]
    ):
        result["reason"] = "storage_setup_unverified"
    elif kind == "retrieval" and (
        any(
            control["index_embedder_sha256"] != digest
            for control, digest in zip(controls, expected, strict=True)
        )
        or any(
            not arms[0][key] or arms[0][key] != arms[1][key]
            for key in ("mode", "reranker")
        )
        or any(
            arms[0][key] != arms[1][key]
            for key in ("analyst_variant", "visualizer_variant")
        )
    ):
        result["reason"] = "retrieval_setup_unverified_or_different"
    if result["reason"]:
        return result

    for a in left["rows"]:
        b = right_rows.get(_comparison_key(a))
        if not b or not a["mode"]:
            continue
        if kind == "retrieval":
            reason = (
                "retrieval_setup_unverified_or_different"
                if not a["variant"]
                or a["variant"] != b["variant"]
                or a["effective_reranker"] != b["effective_reranker"]
                else None
            )
        else:
            reason = _row_controls(a, b, field, controls)
            if (
                reason is None
                and field == "serving_identity"
                and expected != [_serving_value(row) for row in (a, b)]
            ):
                reason = "declared_treatment_unverified"
        pair = {
            "case": a["case"],
            "mode": a["mode"],
            "repetition": a["repetition"],
            "locators": [a["locator"], b["locator"]],
            "outcomes": [a["outcome"], b["outcome"]],
            "deltas": {},
            "unavailable": {},
            "reason": reason,
        }
        for name in a["metrics"]:
            unavailable = reason or _declared_metric_reason(
                name, a, b, arms, kind, field
            )
            if unavailable:
                pair["unavailable"][name] = unavailable
            else:
                pair["deltas"][name] = (
                    b["metrics"][name]["value"] - a["metrics"][name]["value"]
                )
                result["metric_pairs"][name] = result["metric_pairs"].get(name, 0) + 1
        result["matched_cases"] += bool(pair["deltas"])
        result["pairs"].append(pair)
    if result["matched_cases"]:
        result["status"] = "paired"
    else:
        result["reason"] = "no_eligible_measurements"
    return result


def _render(report):
    lines = ["# Saved evaluation", ""]
    comparison = report["comparison"]
    selection = comparison.get("selection") if comparison else None
    excluded = (
        {item["locator"] for item in selection["excluded"]} if selection else set()
    )
    for run in report["runs"]:
        p, counts = run["provenance"], run["counts"]
        population = " in eligible pairs" if selection else ""
        lines += [
            f"## {p['run_id']} ({p['kind'] or 'unknown'}, {p['status']})",
            "",
            f"{counts['passed']} passed, {counts['failed']} failed, {counts['unscored']} unscored{population}.",
            "",
        ]
        for row in run["rows"]:
            if row["outcome"] != "passed" and row["locator"] not in excluded:
                lines.append(
                    f"- {row['outcome'].capitalize()} case `{row['case']}` at `{row['source_artifact']}:{row['source_line']}`."
                )
        for name, count in run["checkpoints"].items():
            if count is None:
                lines.append(f"- `{name}` needs manual inspection.")
            else:
                lines.append(
                    f"- `{name}` contains {count} saved checkpoint rows outside completed counts."
                )
        observed = run["scored_observation_usage"]["provider_attempts"]["value"]
        spent = run["spending"]["provider_attempts"]["value"]
        if observed is not None or spent is not None:
            lines.append(
                f"Provider attempts in scored observations: {observed if observed is not None else 'unavailable'}. Run reservations: {spent if spent is not None else 'unavailable'}."
            )
        for diagnostic in run["diagnostics"]:
            lines.append(f"- {diagnostic.replace('_', ' ').capitalize()}.")
        lines.append("")
    if comparison is not None:
        reason = comparison["reason"]
        lines.append(
            f"Exploratory side-by-side ({reason.replace('_', ' ')})."
            if reason
            else f"{comparison['matched_cases']} matched cases. Deltas are right minus left."
        )
        if selection:
            lines.append(f"{len(excluded)} saved rows outside the eligible comparison.")
            if "candidate_unsubmitted_turns" in selection:
                lines.append(
                    f"Observed {selection['baseline_observed_turns']}/{selection['baseline_planned_turns']} baseline "
                    f"and {selection['candidate_observed_turns']}/{selection['candidate_planned_turns']} candidate turns. "
                    f"The plan omitted {selection['baseline_omitted_turns']} baseline turns from comparison."
                )
                lines.append(
                    f"Recorded episode stops left {selection['baseline_unsubmitted_turns']} planned baseline "
                    f"and {selection['candidate_unsubmitted_turns']} planned candidate turns unsubmitted."
                )
        for pair in comparison["pairs"][:3]:
            delta = pair["deltas"].get("context_precision_at_10")
            if delta is not None:
                lines.append(
                    f"- Case `{pair['case']}` weighted Precision@10 delta: {delta:+.4g}."
                )
    return "\n".join(lines).rstrip() + "\n"


def review_saved_case(
    folder: Path, locator: str, *, source_run: Path | None = None
) -> dict:
    """Resolve one opaque report locator against explicitly selected private artifacts."""
    run = _load_run(folder)
    return _review_projected_case(folder, locator, run, source_run=source_run)


def review_saved_execution(folder, *, record, manifest_sha256):
    """Resolve a judge's selected runtime identity through its private case locator."""
    run = _load_run(folder)
    if run["provenance"]["manifest_sha256"] != manifest_sha256:
        raise ValueError("private case manifest does not match the selected source")
    rows = [
        row
        for row in run["rows"]
        if (row["case"], row["repetition"], row["observation"])
        == (
            _identifier(record.scenario_id),
            record.repetition,
            _identifier(record.run_id),
        )
    ]
    if len(rows) != 1:
        raise ValueError("private case locator is unavailable or ambiguous")
    return _review_projected_case(folder, rows[0]["locator"], run, source_run=None)


def _review_projected_case(folder, locator, run, *, source_run):
    if "canonical_artifact_digest_mismatch" in run["diagnostics"]:
        raise ValueError("case review source does not match its registered artifacts")
    row = next((item for item in run["rows"] if item["locator"] == locator), None)
    if row is None:
        raise ValueError("case locator is absent from the selected completed run")

    def selected_rows(name):
        expected = run["provenance"]["artifact_sha256"].get(name)
        if expected is None:
            return {}
        payload = (folder / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("case review artifact changed after projection")
        return dict(_parse_rows(payload))

    case = selected_rows("case_results.jsonl")[row["source_line"]]
    record = selected_rows("runtime_records.jsonl").get(row["execution_line"])
    task_observation = None
    if record and record.get("provenance", {}).get("task_observation_sha256"):
        name = "task_observations.json"
        owner = folder
        expected_bundle = run["provenance"]["artifact_sha256"].get(name)
        if run["provenance"]["kind"] == "judge":
            if source_run is None:
                raise ValueError(
                    "select the original application source run for this judgment"
                )
            manifest_payload = (folder / "manifest.json").read_bytes()
            if (
                hashlib.sha256(manifest_payload).hexdigest()
                != run["provenance"]["manifest_sha256"]
            ):
                raise ValueError("judge manifest changed after projection")
            association = json.loads(manifest_payload).get("invocation", {})
            source_digest = _digest(association.get("source_records_file_sha256"))
            if not source_digest or not _digest(
                association.get("source_manifest_sha256")
            ):
                raise ValueError(
                    "judge run has no verified original application association"
                )
            manifest, manifest_digest = registered_task_execution(
                source_run, source_digest
            )
            if manifest_digest != association["source_manifest_sha256"]:
                raise ValueError(
                    "original application source manifest does not match the judgment"
                )
            try:
                original_records = (source_run / "runtime_records.jsonl").read_bytes()
            except FileNotFoundError:
                raise ValueError(
                    "original application runtime records are unavailable"
                ) from None
            from backend.evaluation.runtime_evaluation import RuntimeRecord

            original = _runtime_index(_parse_rows(original_records)).get(
                _runtime_key(record)
            )
            if (
                hashlib.sha256(original_records).hexdigest() != source_digest
                or original is None
                or RuntimeRecord.model_validate(original).model_dump(
                    mode="json", exclude_none=True
                )
                != record
            ):
                raise ValueError(
                    "original application runtime records do not match the judgment"
                )
            owner = source_run
            expected_bundle = manifest["artifact_sha256"].get(name)
        try:
            bundle = (owner / name).read_bytes()
        except FileNotFoundError:
            raise ValueError("private task observations are unavailable") from None
        if hashlib.sha256(bundle).hexdigest() != expected_bundle:
            raise ValueError(
                "private task observation artifact changed after projection"
            )
        matches = [
            item
            for item in json.loads(bundle)["observations"]
            if item["runtime"]["run_id"] == record["run_id"]
        ]
        if (
            len(matches) != 1
            or content_sha256(matches[0])
            != record["provenance"]["task_observation_sha256"]
        ):
            raise ValueError(
                "private task observation does not match the selected execution"
            )
        task_observation = matches[0]
    judge_rows = selected_rows("judge_results.jsonl")
    judgments = {
        name: judge_rows[metric["source_line"]]
        for name, metric in row["metrics"].items()
        if name in JUDGE_METRICS.values() and "source_line" in metric
    }
    if task_observation is not None and any(
        judgment.get("source_observation_sha256") != content_sha256(record)
        for judgment in judgments.values()
    ):
        raise ValueError(
            "private judgment does not match the original application observation"
        )
    if task_observation is not None and (
        faithfulness := judgments.get("claim_faithfulness")
    ):
        reference = record["provenance"].get("application_judge_evidence")
        if reference is not None:
            from backend.evaluation.application_judge_evidence import (
                verify_analyst_input,
            )
            from backend.evaluation.learner_tasks import Observation

            verified = verify_analyst_input(
                Observation.model_validate(task_observation)
            )
            if (
                verified is None
                or verified.reference != reference
                or faithfulness.get("judge_evidence_sha256")
                != reference.get("judge_evidence_sha256")
            ):
                raise ValueError(
                    "private judgment does not match the verified model input"
                )
    return {
        "locator": locator,
        "provenance": run["provenance"],
        "case_result": case,
        "execution": record,
        "task_observation": task_observation,
        "judgments": judgments,
    }


def write_report(
    inputs: list[Path], output_dir: Path, *, declaration_path: Path | None = None
):
    folders = []
    for path in inputs:
        if path.name == "manifest.json" and not path.is_file():
            raise ValueError("selected manifest does not exist")
        if path.is_file() and path.name != "manifest.json":
            raise ValueError("select a run directory or its manifest.json")
        folders.append(
            (path.parent if path.name == "manifest.json" else path).resolve()
        )
    if not 1 <= len(folders) <= 2 or len(set(folders)) != len(folders):
        raise ValueError("select one or two distinct runs")
    if declaration_path is not None and len(folders) != 2:
        raise ValueError("a comparison declaration needs two selected runs")

    output_dir = output_dir.resolve()
    destinations = [output_dir / name for name in ("comparison.json", "comparison.md")]
    for dest in destinations:
        resolved_dest = dest.resolve()
        if declaration_path is not None and (
            resolved_dest == declaration_path.resolve()
            or (dest.exists() and dest.samefile(declaration_path))
        ):
            raise ValueError("report destination overlaps the declaration")
        for folder in folders:
            artifacts = (folder / name for name in ARTIFACTS)
            if resolved_dest.is_relative_to(folder) or any(
                resolved_dest == artifact.resolve()
                or (dest.exists() and artifact.is_file() and dest.samefile(artifact))
                for artifact in artifacts
            ):
                raise ValueError("report destination overlaps a selected run")
        if dest.is_symlink():
            raise ValueError("report destination is a symbolic link")

    declaration = (
        json.loads(declaration_path.read_bytes()) if declaration_path else None
    )
    comparison = None
    if isinstance(declaration, dict) and (
        declaration.get("schema_version") == "evaluation-comparison-declaration-v2"
    ):
        from backend.evaluation.saved_run_comparison import compare_registered_runs

        sources = [{}, {}]
        runs = [
            _load_run(folder, comparison_source=source)
            for folder, source in zip(folders, sources, strict=True)
        ]
        comparison = compare_registered_runs(runs, sources, declaration)
    else:
        runs = [_load_run(folder) for folder in folders]
        if declaration_path is not None:
            comparison = _compare_declared(*runs, declaration)
        elif len(runs) == 2:
            comparison = _compare(*runs)
    report = {
        "schema_version": "evaluation-comparison-v1",
        "run_count": len(runs),
        "runs": runs,
        "comparison": comparison,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for dest, content in zip(
        destinations,
        (json.dumps(report, indent=2) + "\n", _render(report)),
        strict=True,
    ):
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_dir, delete=False
        ) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(content)
                handle.close()
                temporary.replace(dest)
            finally:
                temporary.unlink(missing_ok=True)
