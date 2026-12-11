"""Commit evaluation artifacts and record their content identity."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import statistics
import subprocess
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVALUATION_ROOT = ROOT / "data" / "evaluation"
LIVE_RUNTIME_CHECKPOINT = "partial_runtime_records.jsonl"
TASK_RUN_CHECKPOINT = "partial_task_run.json"
REPORT_SCHEMA_VERSION = "graph-rag-evaluation"
FIXED_ROUTE_EVIDENCE_POLICY = "fixed_route_v1"
HASHED_RELATIVE_PATHS = (
    "pyproject.toml",
    "uv.lock",
    "backend/evaluation/cases/runtime/scenarios.json",
    "backend/evaluation/cases/retrieval/benchmark_cases.jsonl",
    "scripts/evaluate.py",
    "scripts/evaluate_runtime_workflow.py",
    "scripts/evaluate_retrieval_pipeline.py",
    "scripts/build_evaluation_report.py",
)
HASHED_TREE_RELATIVE_PATHS = ("backend",)
IGNORED_IDENTITY_PARTS = {
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "__pycache__",
    "reports",
}


def is_evaluation_report_schema(value: Any) -> bool:
    """Checks the current schema name and compatible immutable predecessors."""
    observed = str(value or "")
    version_prefix = f"{REPORT_SCHEMA_VERSION}-v"
    return observed == REPORT_SCHEMA_VERSION or (
        observed.startswith(version_prefix)
        and observed.removeprefix(version_prefix).isdigit()
    )


def allocate_run_dir(run_kind: str, root: Path = DEFAULT_EVALUATION_ROOT) -> Path:
    """Allocates a unique run directory without overwriting history."""
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}_{run_kind}_{uuid.uuid4().hex[:8]}"
    return root / "runs" / run_id


def require_private_evaluation_output(
    output: Path, private_scratch: Path | None, *, synthetic: bool = False
) -> Path:
    """Resolve a private run destination inside excluded storage or approved scratch."""
    directory = output.resolve()
    evaluation_root = DEFAULT_EVALUATION_ROOT.absolute()
    if directory != evaluation_root and directory.is_relative_to(evaluation_root):
        return directory
    if directory.is_relative_to(
        Path("/tmp").resolve()
    ) and not directory.is_relative_to(evaluation_root.parents[1].resolve()):
        if synthetic:
            return directory
        if private_scratch is not None:
            scratch = private_scratch.resolve()
            if (
                directory != scratch
                and directory.is_relative_to(scratch)
                and scratch.is_dir()
            ):
                attributes = scratch.stat()
                if (
                    attributes.st_uid == os.getuid()
                    and not stat.S_IMODE(attributes.st_mode) & 0o077
                ):
                    return directory
    raise ValueError(
        "private evaluation output requires excluded evaluation storage or approved private scratch"
    )


def register_completed_run(
    output_dir: Path,
    *,
    run_kind: str,
    invocation: dict[str, Any],
    configuration: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    fixture_inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Commits canonical artifacts as one completed run."""
    manifest_path = output_dir / "manifest.json"
    snapshot = build_evaluation_snapshot(
        configuration or {}, fixture_inputs=fixture_inputs
    )
    fingerprint = _hash_json(snapshot["fingerprint_input"])
    invocation_key = _hash_json(
        {
            "run_kind": run_kind,
            "invocation": invocation,
            "fingerprint": fingerprint,
        }
    )
    manifest = {
        **(metadata or {}),
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "run_id": output_dir.name,
        "run_kind": run_kind,
        "status": "completed",
        "created_at": datetime.now(UTC).isoformat(),
        "evaluation_fingerprint": fingerprint,
        "invocation_key": invocation_key,
        "invocation": _redact(invocation),
        "configuration_snapshot": snapshot,
        "artifacts": sorted(
            path.name
            for path in output_dir.iterdir()
            if path.is_file()
            and path.name
            not in {
                LIVE_RUNTIME_CHECKPOINT,
                TASK_RUN_CHECKPOINT,
                "manifest.json",
                "manifest.json.tmp",
            }
        ),
    }
    _write_json(manifest_path, manifest)
    return manifest


def register_failed_run(
    output_dir: Path,
    *,
    run_kind: str,
    invocation: dict[str, Any],
    error: str,
    configuration: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Records an inspectable failed run without rebuilding reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = build_evaluation_snapshot(configuration or {})
    fingerprint = _hash_json(snapshot["fingerprint_input"])
    manifest = {
        **(metadata or {}),
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "run_id": output_dir.name,
        "run_kind": run_kind,
        "status": "failed",
        "created_at": datetime.now(UTC).isoformat(),
        "evaluation_fingerprint": fingerprint,
        "invocation_key": _hash_json(
            {"run_kind": run_kind, "invocation": invocation, "fingerprint": fingerprint}
        ),
        "invocation": _redact(invocation),
        "configuration_snapshot": snapshot,
        "error": _safe_error(error),
        "artifacts": sorted(
            path.name for path in output_dir.iterdir() if path.is_file()
        ),
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def build_evaluation_snapshot(
    configuration: dict[str, Any], *, fixture_inputs: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Builds a stable, secret-free fingerprint input."""
    revision = _git_revision()
    prompt_root = ROOT / "backend" / "llm" / "prompts"
    storage_manifests = []
    application_configuration = {}
    if fixture_inputs is None:
        from backend.configs.models import get_model_settings
        from backend.configs.search import KnowledgeGraphSearchSettings
        from backend.configs.storage import StorageSettings

        storage_manifests = sorted((ROOT / "storage").rglob("*manifest*.json"))
        application_configuration = {
            "models": get_model_settings().model_dump(
                mode="json", serialize_as_any=True
            ),
            "search": KnowledgeGraphSearchSettings().model_dump(mode="json"),
            "storage": StorageSettings().model_dump(mode="json"),
        }
    fingerprint_input = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "file_hashes": {
            relative: _hash_file(ROOT / relative)
            for relative in HASHED_RELATIVE_PATHS
            + (("app/state.py",) if fixture_inputs is not None else ())
            if (ROOT / relative).exists()
        },
        "tree_hashes": {
            relative: _hash_tree(
                ROOT / relative,
                excluded=("configs/models.py",) if fixture_inputs is not None else (),
            )
            for relative in HASHED_TREE_RELATIVE_PATHS
        },
        "prompt_tree_hash": _hash_tree(prompt_root),
        "storage_manifest_hashes": {
            str(path.relative_to(ROOT)): _hash_file(path) for path in storage_manifests
        },
        "application_configuration": _redact(application_configuration),
    }
    if "retrieval_inputs" in configuration:
        fingerprint_input["retrieval_inputs"] = configuration["retrieval_inputs"]
    if fixture_inputs is not None:
        fingerprint_input["fixture_inputs"] = fixture_inputs
    return {
        "fingerprint_input": fingerprint_input,
        "repository_state": {
            "revision": revision,
            "reported_source_revision": configuration.get("source_revision"),
        },
        "executor_configuration": _redact(configuration),
    }


def current_evaluation_fingerprint(
    configuration: dict[str, Any] | None = None,
) -> str:
    """Returns the fingerprint for the current repository and effective settings."""
    snapshot = build_evaluation_snapshot(configuration or {})
    return _hash_json(snapshot["fingerprint_input"])


_TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")
_EVENT_COMPARISON_FIELDS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "reported_total_tokens",
    "token_sources",
    "node",
    "provider",
    "model",
    "status",
    "configured_provider",
    "configured_model",
    "stop_reason",
    "configured_output_token_limit",
)


def _captured_event_ids(record: dict[str, Any], *, judge: bool) -> list[str]:
    if judge:
        attempts = [*record.get("prior_attempts", []), record]
        return [
            value
            for item in attempts
            if isinstance(item, dict)
            and isinstance((value := item.get("observed_request_id")), str)
            and value
        ]
    providers = record.get("providers")
    if not isinstance(providers, list):
        return []
    return [
        value
        for item in providers
        if isinstance(item, dict)
        and isinstance((value := item.get("run_id")), str)
        and value
    ]


def _token_usage_summary(
    records: list[dict[str, Any]],
    *,
    unobserved_manifests: int = 0,
    pairing_incomplete: bool = False,
    judge: bool = False,
    excluded_event_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Summarize event-unique usage without promoting old zeros to observations."""
    record_ids = [_captured_event_ids(record, judge=judge) for record in records]
    occurrences = Counter(event_id for ids in record_ids for event_id in set(ids))
    duplicate_ids = {
        event_id for event_id, count in occurrences.items() if count > 1
    } | (excluded_event_ids or set())
    summaries: dict[str, Any] = {}
    coverage: dict[str, Any] = {}
    for field in _TOKEN_FIELDS:
        complete_values: list[float] = []
        observed_attempts = 0
        known_attempted = 0
        unknown_attempt_runs = 0
        partial_subtotal = 0
        partial_subtotal_runs = 0
        identity_excluded_records = 0
        denominator_uncertain = False
        reconciled_events: dict[str, list[dict[str, Any]]] = defaultdict(list)
        reconciled_records = 0
        duplicate_attempt_ids: set[str] = set()
        reported_attempts_sum = 0
        for record, ids in zip(records, record_ids, strict=True):
            usage = record.get("usage")
            if not isinstance(usage, dict):
                usage = {}
            cov = usage.get("token_coverage")
            entry = cov.get(field) if isinstance(cov, dict) else None
            if usage.get("usage_method") != "event_unique_v1" or not isinstance(
                entry, dict
            ):
                # Old live turn counters can show a known positive lower bound,
                # but their default zero and full attempt coverage are unknown.
                legacy_attempts = usage.get("provider_attempts")
                if (
                    record.get("source_mode") == "controlled_live"
                    and type(legacy_attempts) is int
                    and legacy_attempts > 0
                ):
                    known_attempted += legacy_attempts
                unknown_attempt_runs += 1
                continue
            observed = entry.get("observed")
            attempted = entry.get("attempted")
            subtotal = entry.get("subtotal")
            provider_attempts = usage.get("provider_attempts")
            providers = record.get("providers")
            missing_id = (
                judge and record.get("provider_call_attempted") is True and not ids
            ) or (
                not judge and isinstance(providers, list) and len(ids) != len(providers)
            )
            duplicate = bool(set(ids) & duplicate_ids)
            mismatch = type(attempted) is int and attempted != provider_attempts
            denominator_uncertain = denominator_uncertain or duplicate or mismatch
            identity_invalid = (
                missing_id
                or duplicate
                or mismatch
                or (type(observed) is int and observed > len(set(ids)))
            )
            if identity_invalid:
                identity_excluded_records += 1
                if (
                    not judge
                    and duplicate
                    and not missing_id
                    and not mismatch
                    and isinstance(providers, list)
                    and not (type(observed) is int and observed > len(set(ids)))
                ):
                    reconciled_records += 1
                    for provider in providers:
                        if isinstance(provider, dict) and provider.get("run_id"):
                            reconciled_events[provider["run_id"]].append(provider)
                elif (
                    judge
                    and duplicate
                    and not missing_id
                    and not mismatch
                    and attempted == 1
                    and provider_attempts == 1
                    and record.get("provider_call_attempted") is True
                ):
                    # Judge results retain a request ID and per-field coverage,
                    # not response content. Reconcile only consistent evidence.
                    event = {
                        "run_id": ids[0],
                        "configured_provider": record.get("judge_provider"),
                        "configured_model": record.get("judge_model"),
                        "provider": record.get("observed_provider"),
                        "model": record.get("observed_model"),
                        "status": record.get("status"),
                        "stop_reason": record.get("stop_reason"),
                        "token_sources": cov,
                    }
                    for token_field in _TOKEN_FIELDS:
                        field_entry = cov.get(token_field, {})
                        if not isinstance(field_entry, dict):
                            continue
                        field_value = field_entry.get("subtotal")
                        if (
                            field_entry.get("observed") == 1
                            and field_entry.get("attempted") == 1
                            and type(field_value) is int
                            and field_value >= 0
                        ):
                            event[token_field] = field_value
                    reconciled_events[ids[0]].append(event)
                    reconciled_records += 1
            if type(observed) is int and observed >= 0 and not identity_invalid:
                observed_attempts += observed
            if type(provider_attempts) is int and provider_attempts >= 0:
                reported_attempts_sum += provider_attempts
                if duplicate:
                    duplicate_attempt_ids.update(ids)
                else:
                    known_attempted += provider_attempts
            else:
                unknown_attempt_runs += 1
            value = usage.get(field)
            if (
                entry.get("complete") is True
                and type(value) is int
                and value >= 0
                and type(observed) is int
                and type(attempted) is int
                and observed == attempted
                and attempted > 0
                and subtotal == value
                and not identity_invalid
            ):
                complete_values.append(float(value))
            elif type(subtotal) is int and subtotal >= 0 and not identity_invalid:
                partial_subtotal += subtotal
                partial_subtotal_runs += 1
        recovered_count = 0
        for event_id, events in reconciled_events.items():
            # A collision with an unpaired record cannot be reconciled within
            # this summary; its unique neighbors still contribute once.
            if event_id in duplicate_ids and len(events) < 2:
                continue
            signatures = {
                json.dumps(
                    {name: event.get(name) for name in _EVENT_COMPARISON_FIELDS},
                    sort_keys=True,
                )
                for event in events
            }
            value = events[0].get(field)
            if len(signatures) == 1 and type(value) is int and value >= 0:
                partial_subtotal += value
                recovered_count += 1
        if recovered_count:
            observed_attempts += recovered_count
            partial_subtotal_runs += reconciled_records
        known_attempted += len(duplicate_attempt_ids)
        summaries[field] = _values_summary(complete_values)
        coverage[field] = {
            "observed_attempts": observed_attempts,
            "attempted": (
                known_attempted
                if not unknown_attempt_runs
                and not unobserved_manifests
                and not pairing_incomplete
                and not denominator_uncertain
                else None
            ),
            "known_attempted": known_attempted,
            "reported_attempts_sum": reported_attempts_sum,
            "unknown_attempt_runs": unknown_attempt_runs,
            "complete_runs": len(complete_values),
            "eligible_runs": (
                len(records)
                if not unobserved_manifests
                and not pairing_incomplete
                and not denominator_uncertain
                else None
            ),
            "known_eligible_runs": len(records),
            "unobserved_manifests": unobserved_manifests,
            "pairing_incomplete": pairing_incomplete,
            "identity_incomplete": bool(identity_excluded_records),
            "identity_excluded_records": identity_excluded_records,
            "identity_reconciled_events": recovered_count,
            "partial_observed_subtotal": partial_subtotal
            if partial_subtotal_runs
            else None,
            "partial_subtotal_runs": partial_subtotal_runs,
        }
    return {**summaries, "token_coverage": coverage}


def _values_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)],
    }


def _git_revision() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _hash_tree(path: Path, *, excluded: tuple[str, ...] = ()) -> str:
    if not path.exists():
        return "missing"
    digest = hashlib.sha256()
    for item in sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file()
        and candidate.relative_to(path).as_posix() not in excluded
        and _is_identity_file(candidate.relative_to(path))
    ):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def _is_identity_file(relative: Path) -> bool:
    if relative.name == ".DS_Store":
        return False
    if any(part in IGNORED_IDENTITY_PARTS for part in relative.parts):
        return False
    return relative.suffix not in {".pyc", ".pyo", ".tmp"}


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registered_task_execution(folder: Path, records_sha256: str) -> tuple[dict, str]:
    """Verify the registered task run that owns the selected canonical records."""
    try:
        payload = (folder / "manifest.json").read_bytes()
        manifest = json.loads(payload)
    except (FileNotFoundError, ValueError):
        raise ValueError(
            "original application source manifest is unavailable"
        ) from None
    digests = manifest.get("artifact_sha256", {}) if isinstance(manifest, dict) else {}
    if (
        not isinstance(digests, dict)
        or not digests.get("task_observations.json")
        or digests.get("runtime_records.jsonl") != records_sha256
        or not is_evaluation_report_schema(manifest.get("report_schema_version"))
        or manifest.get("status") != "completed"
        or manifest.get("run_kind") != "live"
    ):
        raise ValueError("original application source is not a matching registered run")
    return manifest, hashlib.sha256(payload).hexdigest()


def storage_snapshot_identity(storage_dir: Path) -> str | None:
    """Identify the manifests of the selected on-disk prepared storage."""
    manifests = sorted(storage_dir.expanduser().resolve().glob("*manifest*.json"))
    return (
        "; ".join(f"{path.name}@sha256:{_hash_file(path)}" for path in manifests)
        or None
    )


def _hash_json(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    )
    return hashlib.sha256(encoded.encode()).hexdigest()[:24]


def content_sha256(value: Any) -> str:
    """Hash a JSON value independently of indentation and mapping order."""
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if any(
                part in str(key).casefold()
                for part in (
                    "api_key",
                    "authorization",
                    "password",
                    "secret",
                    "access_token",
                    "bearer",
                    "credential",
                )
            ):
                result[str(key)] = "[REDACTED]"
            else:
                result[str(key)] = _redact(item)
        return result
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _safe_error(value: str) -> str:
    return str(value).replace("\n", " ")[:1000]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)
