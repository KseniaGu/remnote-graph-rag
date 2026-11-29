"""Project selected run artifacts into an offline, public-safe comparison."""

import hashlib
import json
import math
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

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
        "provider": _choice(provider, PROVIDERS),
        "model": _choice(model, PROVIDER_PUBLIC_MODELS) or _identifier(model),
    }


def _judge_rows(folder, manifest, records, record_bytes):
    path = folder / "judge_results.jsonl"
    if not path.is_file():
        return {}, True
    judgment_bytes = path.read_bytes()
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
    for _, row in _parse_rows(judgment_bytes):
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
    mode = _choice(result.get("source_mode"), ("offline_trace", "controlled_live"))
    boundary = {
        "offline_trace": "exported_root_span",
        "controlled_live": "controlled_workflow",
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
    return {
        "mode": mode,
        "scenario_version": _count(result.get("scenario_version")),
        "checks": checks,
        "failure_codes": [
            _identifier(code)
            for code in result.get("failure_types", [])
            if isinstance(code, str)
        ],
        "timing_boundary": boundary if record else None,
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
        "models": [
            {
                "configured": _provider_identity(
                    item.get("configured_provider"), item.get("configured_model")
                ),
                "observed": _provider_identity(item.get("provider"), item.get("model")),
            }
            for item in record.get("providers", [])
        ],
    }


def _load_run(folder):
    manifest_path = folder / "manifest.json"
    if not folder.is_dir():
        raise ValueError("selected run directory does not exist")
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    kind = _choice(manifest.get("run_kind"), RUN_KINDS)
    status = _choice(manifest.get("status"), ("completed", "failed")) or "incomplete"
    config = manifest.get("configuration_snapshot", {}).get(
        "executor_configuration", {}
    )
    budget = config.get("evaluation_guard") or config.get("evaluation_budget") or {}
    provenance = {
        "run_id": _run_id(manifest.get("run_id") or folder.name),
        "kind": kind,
        "status": status,
        "fingerprint": _fingerprint(manifest.get("evaluation_fingerprint")),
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
    rows = []
    if status == "completed":
        if kind is None or not (folder / "case_results.jsonl").is_file():
            raise ValueError(
                "completed run lacks a supported kind or canonical case results"
            )
        results = _read_rows(folder, "case_results.jsonl")
        records = {}
        judges = {}
        if kind != "retrieval":
            result_index = _runtime_index(results)
            record_path = folder / "runtime_records.jsonl"
            record_bytes = record_path.read_bytes() if record_path.is_file() else b""
            records = _runtime_index(_parse_rows(record_bytes))
            if records.keys() != result_index.keys():
                diagnostics.append("runtime_record_unpaired")
            if kind == "judge":
                judges, unproven = _judge_rows(folder, manifest, records, record_bytes)
                if unproven or judges.keys() - result_index.keys():
                    diagnostics.append("unproven_judge_association")
        identities = set()
        for line, result in results:
            if kind == "retrieval":
                case, repetition, observation = result.get("case_id"), None, None
                projected = _retrieval_row(result)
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
    counts = {
        key: sum(row["outcome"] == key for row in rows)
        for key in ("passed", "failed", "unscored")
    }
    counts["scored"] = counts["passed"] + counts["failed"]
    counts["rows"] = len(rows)
    observation_attempts = [
        row["usage"]["provider_attempts"]["value"]
        for row in rows
        if row["outcome"] != "unscored" and "usage" in row
    ]
    observed_attempts = [
        value for value in observation_attempts if _count(value) is not None
    ]
    return {
        "provenance": provenance,
        "rows": rows,
        "counts": counts,
        "diagnostics": diagnostics,
        "checkpoints": checkpoints,
        "scored_observation_usage": {
            "provider_attempts": _metric(
                sum(observed_attempts)
                if observed_attempts
                and len(observed_attempts) == len(observation_attempts)
                else None,
                "observation_usage_incomplete",
            ),
            "attempt_counts_available": len(observed_attempts),
        },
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


def _render(report):
    lines = ["# Saved evaluation", ""]
    for run in report["runs"]:
        p, counts = run["provenance"], run["counts"]
        lines += [
            f"## {p['run_id']} ({p['kind'] or 'unknown'}, {p['status']})",
            "",
            f"{counts['passed']} passed, {counts['failed']} failed, {counts['unscored']} unscored.",
            "",
        ]
        for row in run["rows"]:
            if row["outcome"] != "passed":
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
    comparison = report["comparison"]
    if comparison is not None:
        reason = comparison["reason"]
        lines.append(
            f"Exploratory side-by-side ({reason.replace('_', ' ')})."
            if reason
            else f"{comparison['matched_cases']} matched cases. Deltas are right minus left."
        )
        for pair in comparison["pairs"][:3]:
            delta = pair["deltas"].get("context_precision_at_10")
            if delta is not None:
                lines.append(
                    f"- Case `{pair['case']}` weighted Precision@10 delta: {delta:+.4g}."
                )
    return "\n".join(lines).rstrip() + "\n"


def write_report(inputs: list[Path], output_dir: Path):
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

    output_dir = output_dir.resolve()
    destinations = [output_dir / name for name in ("comparison.json", "comparison.md")]
    for dest in destinations:
        resolved_dest = dest.resolve()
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

    runs = [_load_run(folder) for folder in folders]
    report = {
        "schema_version": "evaluation-comparison-v1",
        "run_count": len(runs),
        "runs": runs,
        "comparison": _compare(*runs) if len(runs) == 2 else None,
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
