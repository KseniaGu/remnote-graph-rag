"""Evaluate the online learner workflow from exported traces or controlled live runs."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.configs.search import KnowledgeGraphSearchSettings  # noqa: E402
from backend.evaluation.application_judge_evidence import (  # noqa: E402
    APPLICATION_TEXT_DIMENSIONS,
    verify_analyst_input,
)
from backend.evaluation.evaluation_reporting import (  # noqa: E402
    DEFAULT_EVALUATION_ROOT,
    LIVE_RUNTIME_CHECKPOINT,
    TASK_RUN_CHECKPOINT,
    allocate_run_dir,
    content_sha256,
    current_evaluation_fingerprint,
    is_evaluation_report_schema,
    register_completed_run,
    register_failed_run,
    registered_task_execution,
    require_private_evaluation_output,
)
from backend.evaluation.learner_tasks import (  # noqa: E402
    Observation,
    runtime_scenarios,
)
from backend.evaluation.private_review import PRIVATE_REVIEW_MAX_BYTES  # noqa: E402
from backend.evaluation.request_guard import EvaluationGuard  # noqa: E402
from backend.evaluation.runtime_evaluation import (  # noqa: E402
    SEMANTIC_JUDGE_OUTPUT_TOKEN_LIMITS,
    SEMANTIC_JUDGE_RUBRICS,
    RuntimeRecord,
    RuntimeScenario,
    evaluate_with_openevals_judge,
    load_runtime_records,
    load_runtime_scenarios,
    load_trace_export,
    normalize_trace_export,
    score_runtime_record,
    write_runtime_artifacts,
)
from backend.evaluation.runtime_live import run_controlled_live_scenario  # noqa: E402
from backend.evaluation.saved_run_report import (  # noqa: E402
    _digest,
    _provider_identity,
    review_saved_execution,
)
from backend.evaluation.task_benchmark import registered_task_suite  # noqa: E402
from backend.utils.chat_limits import (  # noqa: E402
    EvaluationBudgetUnavailable,
    bind_evaluation_budget,
)

DEFAULT_SCENARIOS = (
    ROOT / "backend" / "evaluation" / "cases" / "runtime" / "scenarios.json"
)
DEFAULT_TRACE_EXPORT = ROOT / "exports" / "langsmith_traces_20260816T233652Z.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline-first evaluation of the production Graph RAG workflow."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    offline = subparsers.add_parser(
        "offline", help="Normalize and score an existing LangSmith JSON export."
    )
    _add_common_args(offline)
    offline.add_argument("--trace-export", type=Path, default=DEFAULT_TRACE_EXPORT)

    live = subparsers.add_parser(
        "live", help="Explicitly invoke selected cases through the compiled workflow."
    )
    _add_common_args(live)
    _add_budget_args(live)
    live.add_argument(
        "--max-web-attempts",
        type=int,
        default=0,
        help="Maximum web provider attempts in this run; requires --allow-tavily.",
    )
    live.add_argument(
        "--case-id",
        action="append",
        required=True,
        help="Scenario ID to run; repeat for additional cases.",
    )
    repetitions = live.add_mutually_exclusive_group()
    repetitions.add_argument("--repetitions", type=int, default=1)
    repetitions.add_argument("--repetition", type=int, help="Run only this repetition.")
    live.add_argument(
        "--capture-diagnostics",
        action="store_true",
        help="Save private bounded live callback diagnostics.",
    )
    live.add_argument(
        "--confirm-provider-calls",
        action="store_true",
        help="Required acknowledgement that the command can call configured providers.",
    )
    live.add_argument(
        "--allow-tavily",
        action="store_true",
        help="Allow Tavily with a positive --max-web-attempts (required by web cases).",
    )
    live.add_argument(
        "--allow-expanded-live-suite",
        action="store_true",
        help="Permit more than three total live runs after explicit quota review.",
    )

    judge = subparsers.add_parser(
        "judge", help="Run explicitly selected semantic checks over saved records."
    )
    _add_common_args(judge)
    _add_budget_args(judge)
    judge.add_argument("--judge-provider", choices=("openrouter",))
    judge.add_argument("--judge-model")
    judge.add_argument(
        "--comparison-setup",
        type=Path,
        help="Private declared judge setup with a plan, source manifest and human-label digest.",
    )
    judge.add_argument(
        "--private-scratch",
        type=Path,
        help="Approved owner-only /tmp directory containing application judge output.",
    )
    source = judge.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-run", help="Exact evaluation run ID, or latest.")
    source.add_argument(
        "--records", type=Path, help="Legacy runtime_records.jsonl path."
    )
    judge.add_argument("--case-id", action="append", required=True)
    judge.add_argument(
        "--dimension",
        action="append",
        required=True,
        choices=tuple(sorted(SEMANTIC_JUDGE_RUBRICS)),
    )
    judge.add_argument("--repetition", type=int, default=1)
    judge.add_argument(
        "--structured-output-method",
        choices=("function_calling", "json_schema", "json_mode"),
        default="function_calling",
        help="Judge structured-output transport (default: function_calling).",
    )
    judge.add_argument(
        "--confirm-provider-calls",
        action="store_true",
        help="Required acknowledgement that each selected dimension calls a judge.",
    )
    judge.add_argument(
        "--allow-expanded-judge-suite",
        action="store_true",
        help="Permit more than three judge calls after explicit quota review.",
    )
    return parser.parse_args(argv)


def _add_budget_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider-quota",
        type=Path,
        help="Required fresh quota observation JSON for the configured provider and model.",
    )
    parser.add_argument(
        "--max-provider-attempts",
        type=int,
        help="Required maximum provider attempts in this run, including retries.",
    )


def _require_unused_output(output_dir: Path) -> None:
    for name in (
        "manifest.json",
        LIVE_RUNTIME_CHECKPOINT,
        "partial_judge_results.jsonl",
    ):
        path = output_dir / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"evaluation output already contains {name}: {output_dir}")


def _evaluation_session(args: argparse.Namespace) -> EvaluationGuard:
    if args.provider_quota is None or args.max_provider_attempts is None:
        raise ValueError(
            "live/judge requires --provider-quota and --max-provider-attempts"
        )
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    ledger = Path(common).parent / "data/evaluation/request_guard/ledger.json"
    guard = EvaluationGuard(
        ledger,
        quota=json.loads(args.provider_quota.read_text(encoding="utf-8")),
        max_attempts=args.max_provider_attempts,
        max_web_attempts=getattr(args, "max_web_attempts", 0),
    )
    guard.allow_tavily = (
        bool(getattr(args, "allow_tavily", False))
        and getattr(args, "max_web_attempts", 0) > 0
    )
    return guard


@asynccontextmanager
async def _live_session(args: argparse.Namespace, output_dir: Path):
    _require_unused_output(output_dir)
    async with _evaluation_session(args) as guard:
        # Recheck under the shared guard in case another run claimed it first.
        _require_unused_output(output_dir)
        os.makedirs(output_dir, mode=0o700, exist_ok=True)
        checkpoint = output_dir / LIVE_RUNTIME_CHECKPOINT
        fd = os.open(checkpoint, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        args._active_output_dir = output_dir
        args._budget = guard
        os.close(fd)
        with bind_evaluation_budget(guard):
            yield guard, checkpoint


def _checkpoint_live_records(path: Path, records: list[RuntimeRecord]) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            for record in records:
                handle.write(record.model_dump_json(exclude_none=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for outputs. By default, allocate an immutable timestamped "
            "directory under <evaluation-root>/runs."
        ),
    )
    parser.add_argument("--evaluation-root", type=Path, default=DEFAULT_EVALUATION_ROOT)


def _default_output_dir(command: str, evaluation_root: Path) -> Path:
    return allocate_run_dir(command, evaluation_root)


def run_offline(args: argparse.Namespace) -> int:
    output_dir = args.output_dir or _default_output_dir("offline", args.evaluation_root)
    _require_unused_output(output_dir)
    args._active_output_dir = output_dir
    scenario_contract = hashlib.sha256(args.scenarios.read_bytes()).hexdigest()
    scenarios = load_runtime_scenarios(args.scenarios)
    runs = load_trace_export(args.trace_export)
    records = normalize_trace_export(runs, scenarios)
    scenario_by_id = {scenario.id: scenario for scenario in scenarios}
    results = [
        score_runtime_record(scenario_by_id[record.scenario_id], record)
        for record in records
    ]
    summary, metadata = write_runtime_artifacts(
        output_dir,
        records,
        results,
        source=str(args.trace_export),
    )
    register_completed_run(
        output_dir,
        run_kind="offline",
        invocation={
            "trace_export": str(args.trace_export),
            "scenarios": str(args.scenarios),
        },
        configuration={
            "trace_source_configuration_status": sorted(
                {
                    str(
                        record.provenance.get("source_configuration_status")
                        or "needs verification"
                    )
                    for record in records
                }
            ),
            "scenario_versions": {item.id: item.version for item in scenarios},
        },
        metadata={**metadata, "scenario_contract_sha256": scenario_contract},
    )
    print(
        f"Offline evaluation wrote {len(records)} records to {output_dir} "
        f"({summary['passed_count']} pass, {summary['failed_count']} fail; provider calls: 0)."
    )
    return 0


def _live_repetitions(args: argparse.Namespace) -> list[int]:
    if args.repetition is not None:
        if args.repetition <= 0:
            raise ValueError("--repetition must be positive")
        return [args.repetition]
    if args.repetitions <= 0:
        raise ValueError("--repetitions must be positive")
    return list(range(1, args.repetitions + 1))


async def run_live(args: argparse.Namespace) -> int:
    if not args.confirm_provider_calls:
        raise ValueError("live evaluation requires --confirm-provider-calls")
    repetitions = _live_repetitions(args)

    scenario_contract = hashlib.sha256(args.scenarios.read_bytes()).hexdigest()
    scenarios = load_runtime_scenarios(args.scenarios)
    scenario_by_id = {scenario.id: scenario for scenario in scenarios}
    unknown = sorted(set(args.case_id) - set(scenario_by_id))
    if unknown:
        raise ValueError(f"unknown case IDs: {', '.join(unknown)}")
    selected = [scenario_by_id[case_id] for case_id in dict.fromkeys(args.case_id)]
    total_runs = len(selected) * len(repetitions)
    if total_runs > 3 and not args.allow_expanded_live_suite:
        raise ValueError(
            "initial live validation is capped at three total runs; use "
            "--allow-expanded-live-suite only after quota review and approval"
        )
    tavily_cases = [
        scenario.id
        for scenario in selected
        if "deep_web_research" in scenario.expectations.required_tools
    ]
    missing_web_flags = []
    if not args.allow_tavily and (tavily_cases or args.max_web_attempts > 0):
        missing_web_flags.append("--allow-tavily")
    if tavily_cases and args.max_web_attempts <= 0:
        missing_web_flags.append("a positive --max-web-attempts")
    if missing_web_flags:
        cases = f" for {', '.join(tavily_cases)}" if tavily_cases else ""
        raise ValueError(f"Tavily requires {' and '.join(missing_web_flags)}{cases}")
    if args.max_web_attempts < 0:
        raise ValueError("--max-web-attempts must be nonnegative")

    search_settings = KnowledgeGraphSearchSettings()
    if search_settings.analyst_retrieval_mode != "legacy_vector_context":
        raise ValueError(
            "runtime evaluation requires legacy_vector_context Analyst mode"
        )
    if search_settings.visualizer_retrieval_mode != "optimized":
        raise ValueError("runtime evaluation requires optimized Visualizer mode")

    output_dir = args.output_dir or _default_output_dir("live", args.evaluation_root)
    async with _live_session(args, output_dir) as (budget, checkpoint):
        max_expected_provider_calls = sum(
            scenario.expectations.budgets.max_provider_attempts or 6
            for scenario in selected
        ) * len(repetitions)
        print(
            "Controlled live plan: "
            f"cases={[scenario.id for scenario in selected]}, repetitions={repetitions}, "
            f"maximum configured provider attempts={max_expected_provider_calls}, "
            f"Tavily={'enabled' if budget.allow_tavily else 'disabled'}, judge=disabled."
        )

        records = []
        for scenario in selected:
            for repetition in repetitions:
                diagnostic_args = (
                    {
                        "diagnostics_path": output_dir
                        / "diagnostics"
                        / f"{scenario.id}-r{repetition}.jsonl"
                    }
                    if args.capture_diagnostics
                    else {}
                )
                record = await run_controlled_live_scenario(
                    scenario, repetition=repetition, **diagnostic_args
                )
                record.provenance["evaluation_guard"] = budget.provenance()
                records.append(record)
                _checkpoint_live_records(checkpoint, records)
        results = [
            score_runtime_record(scenario_by_id[record.scenario_id], record)
            for record in records
        ]
        summary, metadata = write_runtime_artifacts(
            output_dir,
            records,
            results,
            source="controlled_live",
        )
        register_completed_run(
            output_dir,
            run_kind="live",
            invocation={
                "case_ids": [item.id for item in selected],
                "repetitions": args.repetitions,
                "selected_repetitions": repetitions,
                "allow_tavily": args.allow_tavily,
            },
            configuration={
                "analyst_retrieval_mode": search_settings.analyst_retrieval_mode,
                "visualizer_retrieval_mode": search_settings.visualizer_retrieval_mode,
                "scenario_versions": {item.id: item.version for item in selected},
                "evaluation_guard": budget.provenance(),
            },
            metadata={**metadata, "scenario_contract_sha256": scenario_contract},
        )
        checkpoint.unlink()
        actual_attempts = (
            sum(record.usage.provider_attempts for record in records)
            if all(record.usage.provider_attempts is not None for record in records)
            else "unknown"
        )
        actual_searches = sum(record.usage.tavily_searches for record in records)
        print(
            f"Live evaluation wrote {len(records)} records to {output_dir} "
            f"({summary['passed_count']} pass, {summary['failed_count']} fail; "
            f"provider attempts in published observations: {actual_attempts}; Tavily attempts: {actual_searches}; judge calls: 0)."
        )
        return 0


def _run_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return manifest if isinstance(manifest, dict) else {}


def _requires_live_registration(directory):
    return any(
        path.exists() or path.is_symlink()
        for path in (
            directory / LIVE_RUNTIME_CHECKPOINT,
            directory / TASK_RUN_CHECKPOINT,
            directory / "task_observations.json",
        )
    )


def _registered_runtime_source(manifest, directory):
    kind = manifest.get("run_kind")
    return (
        is_evaluation_report_schema(manifest.get("report_schema_version"))
        and manifest.get("status") == "completed"
        and (
            kind == "live"
            or (kind == "offline" and not _requires_live_registration(directory))
        )
    )


def _resolve_source_records(
    source_run: str | None,
    records_path: Path | None,
    evaluation_root: Path,
    case_ids: list[str],
) -> Path:
    if records_path is not None:
        return records_path
    run_root = evaluation_root / "runs"
    if source_run != "latest":
        run_id = str(source_run)
        if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
            raise ValueError("source run ID must be a single directory name")
        candidate = run_root / run_id / "runtime_records.jsonl"
        manifest_path = candidate.parent / "manifest.json"
        manifest = _run_manifest(manifest_path)
        registered = is_evaluation_report_schema(manifest.get("report_schema_version"))
        if (registered and manifest.get("status") != "completed") or (
            _requires_live_registration(candidate.parent)
            and not _registered_runtime_source(manifest, candidate.parent)
        ):
            raise ValueError(f"runtime source run is incomplete: {source_run}")
        if not candidate.is_file():
            raise ValueError(f"runtime source run not found: {source_run}")
        return candidate
    current_fingerprint = current_evaluation_fingerprint()
    candidates: list[tuple[str, Path]] = []
    for manifest_path in run_root.glob("*/manifest.json"):
        manifest = _run_manifest(manifest_path)
        candidate = manifest_path.parent / "runtime_records.jsonl"
        if (
            not _registered_runtime_source(manifest, candidate.parent)
            or manifest.get("comparison_fixture") is True
            or manifest.get("evaluation_fingerprint") != current_fingerprint
            or not candidate.is_file()
        ):
            continue
        observed = {record.scenario_id for record in load_runtime_records(candidate)}
        if set(case_ids).issubset(observed):
            candidates.append((str(manifest.get("created_at") or ""), candidate))
    if not candidates:
        raise ValueError("no completed runtime run contains every selected case")
    return max(candidates, key=lambda item: item[0])[1]


def _declared_judge_source(
    path, records_path, source_digest, records, *, verified_applications=()
):
    setup = json.loads(path.read_bytes())
    keys = ("plan_sha256", "source_manifest_sha256", "human_labels_sha256")
    if not all(_digest(setup.get(key)) for key in keys):
        raise ValueError("judge comparison setup requires reviewed SHA-256 identities")
    source_bytes = (records_path.parent / "manifest.json").read_bytes()
    manifest = json.loads(source_bytes)
    controls = manifest.get("comparison_controls")
    if (
        not controls
        or manifest.get("status") != "completed"
        or hashlib.sha256(source_bytes).hexdigest() != setup["source_manifest_sha256"]
        or manifest.get("artifact_sha256", {}).get(records_path.name) != source_digest
        or any(
            record.provenance.get("evidence_population") != "generated_response"
            or (
                record.run_id not in verified_applications
                and (
                    "application_judge_evidence" in record.provenance
                    or record.provenance.get("bounded_evidence_matches_delivery")
                    is not True
                )
            )
            or not all(
                _digest(record.provenance.get(key))
                for key in ("delivery_sha256", "admitted_evidence_sha256")
            )
            for record in records
        )
    ):
        raise ValueError("judge source or exact admitted evidence is unverified")
    return {
        "comparison_plan_sha256": setup["plan_sha256"],
        "comparison_controls": {
            **controls,
            "case_set": content_sha256(
                sorted(
                    (record.scenario_id, record.scenario_version, record.repetition)
                    for record in records
                )
            ),
            "human_labels": setup["human_labels_sha256"],
        },
        "storage_snapshot": manifest.get("storage_snapshot"),
        "storage_backend": manifest.get("storage_backend"),
    }


def _saved_application_inputs(records_path, manifest, manifest_sha, setup_path, jobs):
    verified_inputs = {}
    approved_context_bytes = None
    for _, record, dimension in jobs:
        if (
            dimension not in APPLICATION_TEXT_DIMENSIONS
            or "application_judge_evidence" not in record.provenance
            or record.run_id in verified_inputs
        ):
            continue
        reference = record.provenance["application_judge_evidence"]
        if (
            manifest is None
            or manifest.get("evidence_population") != "generated_response"
            or record.provenance.get("evidence_population") != "generated_response"
            or record.scenario_id not in manifest.get("application_review_turns", [])
        ):
            raise ValueError(
                "verified Analyst evidence is unavailable for the selected turn"
            )
        if (
            not isinstance(reference, dict)
            or reference.get("availability") != "verified"
        ):
            code = reference.get("reason") if isinstance(reference, dict) else None
            reason = (
                {
                    "private_capture_size_limit": "private capture size limit",
                    "response_binding_capture_failed": "response binding capture failed",
                }.get(code)
                if isinstance(code, str)
                else None
            )
            raise ValueError(
                "verified Analyst evidence is unavailable for the selected turn"
                + (f" ({reason})" if reason else "")
            )
        if setup_path is None:
            raise ValueError("private model input requires a declared judge setup")
        if approved_context_bytes is None:
            setup = json.loads(setup_path.read_bytes())
            budget = setup.get("application_context_max_bytes")
            if (
                setup.get("source_manifest_sha256") != manifest_sha
                or type(budget) is not int
                or not 0 < budget <= PRIVATE_REVIEW_MAX_BYTES
            ):
                raise ValueError(
                    "private model input requires an approved source and context budget"
                )
            approved_context_bytes = budget

        reviewed = review_saved_execution(
            records_path.parent, record=record, manifest_sha256=manifest_sha
        )
        observation = Observation.model_validate(reviewed["task_observation"])
        verified = verify_analyst_input(observation)
        if (
            verified is None
            or RuntimeRecord.model_validate(reviewed["execution"]) != record
            or observation.submission.input != record.input
            or observation.runtime.final_response != record.final_response
            or content_sha256([observation.response.model_dump(mode="json"), None])
            != record.provenance.get("delivery_sha256")
            or content_sha256([observation.admitted_response_evidence, None])
            != record.provenance.get("admitted_evidence_sha256")
            or verified.reference != reference
        ):
            raise ValueError(
                "private model input does not match the registered delivery"
            )
        if (
            actual_bytes := verified.reference["context_bytes"]
        ) > approved_context_bytes:
            raise ValueError(
                f"exact private model input exceeds the approved context budget "
                f"({actual_bytes} bytes, {approved_context_bytes} bytes approved)"
            )
        verified_inputs[record.run_id] = verified
    return verified_inputs, approved_context_bytes


def run_judge(args: argparse.Namespace) -> int:
    if not args.confirm_provider_calls:
        raise ValueError("judge evaluation requires --confirm-provider-calls")
    if args.repetition <= 0:
        raise ValueError("--repetition must be positive")

    output_dir = args.output_dir or _default_output_dir("judge", args.evaluation_root)
    _require_unused_output(output_dir)

    records_path = _resolve_source_records(
        args.source_run,
        args.records,
        args.evaluation_root,
        list(dict.fromkeys(args.case_id)),
    )
    records_source_sha256 = hashlib.sha256(records_path.read_bytes()).hexdigest()
    records = load_runtime_records(records_path)
    selected_records = []
    for case_id in dict.fromkeys(args.case_id):
        matches = [
            record
            for record in records
            if record.scenario_id == case_id and record.repetition == args.repetition
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one record for {case_id!r} repetition "
                f"{args.repetition}, found {len(matches)}"
            )
        selected_records.append(matches[0])

    source_manifest = source_manifest_sha256 = None
    candidate_manifest = _run_manifest(records_path.parent / "manifest.json")
    is_task_source = (
        candidate_manifest.get("run_kind") == "live"
        and "task_observations.json"
        in (candidate_manifest.get("artifact_sha256") or {})
    ) or any(
        "task_observation_sha256" in record.provenance
        or "application_judge_evidence" in record.provenance
        for record in selected_records
    )
    if is_task_source:
        if records_path.name != "runtime_records.jsonl":
            raise ValueError(
                "application judgments require the original canonical runtime records"
            )
        source_manifest, source_manifest_sha256 = registered_task_execution(
            records_path.parent, records_source_sha256
        )
        output_dir = require_private_evaluation_output(
            output_dir, getattr(args, "private_scratch", None)
        )
        if output_dir.exists():
            raise ValueError("private judge output requires a fresh directory")
        suite = registered_task_suite(records_path.parent, source_manifest)
        expectations = runtime_scenarios(suite)
        unknown = sorted(set(args.case_id) - expectations.keys())
        if unknown:
            raise ValueError(
                f"unknown registered learner case IDs: {', '.join(unknown)}"
            )
        if any(record.scenario_version != 1 for record in selected_records):
            raise ValueError("registered learner case has an unknown scenario version")
        scenario_by_id = {
            record.scenario_id: RuntimeScenario(
                id=record.scenario_id,
                version=record.scenario_version,
                input=record.input,
                review_status="reviewed",
                description="Selected versioned learner task",
                expectations=expectations[record.scenario_id],
            )
            for record in selected_records
        }
        scenario_contract = source_manifest["task_contract_sha256"]
    else:
        scenario_contract = hashlib.sha256(args.scenarios.read_bytes()).hexdigest()
        scenario_by_id = {
            scenario.id: scenario for scenario in load_runtime_scenarios(args.scenarios)
        }
        unknown = sorted(set(args.case_id) - scenario_by_id.keys())
        if unknown:
            raise ValueError(f"unknown case IDs: {', '.join(unknown)}")

    dimensions = list(dict.fromkeys(args.dimension))
    jobs = [
        (scenario_by_id[record.scenario_id], record, dimension)
        for record in selected_records
        for dimension in dimensions
    ]
    invalid = [
        f"{scenario.id}:{dimension}"
        for scenario, _, dimension in jobs
        if dimension not in scenario.expectations.judge_dimensions
    ]
    if invalid:
        raise ValueError(
            "scenario does not opt into requested judge dimension: "
            + ", ".join(invalid)
        )
    if len(jobs) > 3 and not args.allow_expanded_judge_suite:
        raise ValueError(
            "initial judge validation is capped at three calls; use "
            "--allow-expanded-judge-suite only after quota review and approval"
        )

    setup_path = getattr(args, "comparison_setup", None)
    verified_inputs, approved_context_bytes = _saved_application_inputs(
        records_path, source_manifest, source_manifest_sha256, setup_path, jobs
    )
    comparison = (
        _declared_judge_source(
            setup_path,
            records_path,
            records_source_sha256,
            selected_records,
            verified_applications=verified_inputs,
        )
        if setup_path
        else {}
    )
    if not args.judge_provider or not args.judge_model:
        raise ValueError("judge requires separate --judge-provider and --judge-model")
    from backend.configs.enums import ModelRoleType
    from backend.configs.models import OpenRouterSettings
    from backend.workflows.agents.factory import AgentsFactory

    settings = OpenRouterSettings(
        role=ModelRoleType.analyst, model_name=args.judge_model, temperature=0.0
    )
    provider_value = getattr(settings.provider, "value", settings.provider)
    provider_name = str(provider_value)
    model_name = str(settings.model_name)
    output_limits = {
        dimension: SEMANTIC_JUDGE_OUTPUT_TOKEN_LIMITS[dimension]
        for dimension in dimensions
    }

    print(
        "Semantic judge plan: "
        f"jobs={[(scenario.id, dimension) for scenario, _, dimension in jobs]}, "
        f"provider={provider_name}, model={model_name}, "
        f"structured_output={args.structured_output_method}, "
        f"output_limits={output_limits}, retries=0."
    )
    with (
        _evaluation_session(args) as budget,
        bind_evaluation_budget(budget),
    ):
        if is_task_source:
            output_dir.mkdir(parents=True, mode=0o700)
        else:
            _require_unused_output(output_dir)
        args._active_output_dir = output_dir
        args._budget = budget
        judge_results = []
        for scenario, record, dimension in jobs:
            verified = verified_inputs.get(record.run_id)
            evidence = (
                verified.judge_item()
                if verified and dimension == "claim_faithfulness"
                else None
            )
            judge_settings = settings.model_copy(
                update={"temperature": 0.0, "max_tokens": output_limits[dimension]}
            )
            judge = AgentsFactory.get_llm_by_role(judge_settings)
            result = evaluate_with_openevals_judge(
                scenario,
                record,
                dimension,
                judge=judge,
                judge_provider=provider_name,
                judge_model=model_name,
                configured_output_token_limit=output_limits[dimension],
                structured_output_method=args.structured_output_method,
                **(
                    {"verified_application_evidence": evidence}
                    if evidence is not None
                    else {}
                ),
            )
            result.source_observation_sha256 = content_sha256(
                record.model_dump(mode="json", exclude_none=True)
            )
            if (
                verified is not None
                or record.provenance.get("bounded_evidence_matches_delivery") is True
            ):
                result.delivery_sha256 = record.provenance.get("delivery_sha256")
                result.admitted_evidence_sha256 = record.provenance.get(
                    "admitted_evidence_sha256"
                )
            if evidence is not None:
                result.judge_evidence_sha256 = verified.reference[
                    "judge_evidence_sha256"
                ]
            judge_results.append(result)
            output_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(
                output_dir / "partial_judge_results.jsonl",
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(result.model_dump_json() + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            if result.http_status_code == 429:
                raise EvaluationBudgetUnavailable("judge HTTP 429 stopped the batch")
        published_records = selected_records
        scenario_results = [
            score_runtime_record(scenario_by_id[record.scenario_id], record)
            for record in published_records
        ]
        attempted_calls = sum(
            (result.usage.provider_attempts or 0) for result in judge_results
        )
        _, metadata = write_runtime_artifacts(
            output_dir,
            published_records,
            scenario_results,
            source=str(records_path),
            judge_results=judge_results,
            judge_provider_calls=attempted_calls,
        )
        if comparison:
            serving = {
                content_sha256(
                    [
                        _provider_identity(result.judge_provider, result.judge_model),
                        _provider_identity(
                            result.observed_provider, result.observed_model
                        ),
                    ]
                )
                for result in judge_results
                if result.status == "success"
            }
            comparison["comparison_controls"].update(
                judge_model=next(iter(serving)) if len(serving) == 1 else None,
                judge_settings=content_sha256(
                    {
                        "framework": "openevals",
                        "temperature": 0,
                        "output_limits": output_limits,
                        "request_timeout": settings.request_timeout,
                        "structured_output_method": args.structured_output_method,
                    }
                ),
            )
            comparison["artifact_sha256"] = {
                name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                for name in (
                    "runtime_records.jsonl",
                    "case_results.jsonl",
                    "judge_results.jsonl",
                )
            }
        register_completed_run(
            output_dir,
            run_kind="judge",
            invocation={
                "source_run": args.source_run,
                "records": str(records_path),
                "source_records_file_sha256": records_source_sha256,
                **(
                    {"source_manifest_sha256": source_manifest_sha256}
                    if source_manifest_sha256
                    else {}
                ),
                "case_ids": list(dict.fromkeys(args.case_id)),
                "dimensions": dimensions,
                "repetition": args.repetition,
                "structured_output_method": args.structured_output_method,
            },
            configuration={
                "judge_provider": provider_name,
                "judge_model": model_name,
                "judge_temperature": 0,
                "judge_output_token_limits": output_limits,
                **(
                    {"application_context_max_bytes": approved_context_bytes}
                    if approved_context_bytes is not None
                    else {}
                ),
                "judge_structured_output_method": args.structured_output_method,
                "judge_rubric_versions": dict.fromkeys(
                    dimensions, "runtime-semantic-v2"
                ),
                "evaluation_guard": budget.provenance(),
            },
            metadata={
                **metadata,
                **comparison,
                **(
                    {"comparison_fixture": True}
                    if source_manifest
                    and source_manifest.get("comparison_fixture") is True
                    else {}
                ),
                "scenario_contract_sha256": scenario_contract,
            },
        )
        succeeded = sum(result.status == "success" for result in judge_results)
        skipped = sum(result.status == "skipped" for result in judge_results)
        errors = sum(result.status == "error" for result in judge_results)
        print(
            f"Judge evaluation wrote {len(judge_results)} results to {output_dir} "
            f"({succeeded} successful, {skipped} skipped, {errors} error; "
            f"provider attempts in published results: {attempted_calls})."
        )
        return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "offline":
            return run_offline(args)
        if args.command == "judge":
            return run_judge(args)
        return asyncio.run(run_live(args))
    except (OSError, ValueError, RuntimeError) as exc:
        output_dir = getattr(args, "_active_output_dir", None)
        if output_dir is not None and (
            _run_manifest(output_dir / "manifest.json").get("status") != "completed"
        ):
            register_failed_run(
                output_dir,
                run_kind=args.command,
                invocation={"argv": list(argv) if argv is not None else sys.argv[1:]},
                error=f"{type(exc).__name__}: {exc}",
                configuration={
                    "operational_outcome": getattr(exc, "reason", "evaluation_failed"),
                    "evaluation_budget": args._budget.provenance()
                    if hasattr(args, "_budget")
                    else None,
                },
            )
        print(f"Runtime evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
