"""Preview or collect an approved guarded application trial."""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import resource
import signal
import stat
import sys
import tarfile
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from importlib.metadata import distributions
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from backend.evaluation.evaluation_reporting import (
    FIXED_ROUTE_EVIDENCE_POLICY,
    content_sha256,
    storage_snapshot_identity,
)
from backend.evaluation.request_guard import EvaluationGuard, EvaluationGuardUnavailable
from backend.utils.evaluation_transfer import TransferPolicy

BASE = "cfa1d29c97efbbbacd241d58fde73bc45205951d"
BASELINE_PLAN = "wp3d-full-baseline-plan-v1"
CANDIDATE_PLAN = "wp3d-analyst-candidate-plan-v1"
ANSWER_DEPTH_PLAN = "wp4-analyst-answer-depth-plan-v1"
ANSWER_DEPTH_TASKS = ("local-explanation", "explain-to-map")
ANSWER_DEPTH_ARMS = {"v6": "left", "v7": "right"}
ANSWER_DEPTH_HASH_SEED = "0"
FINAL_PANEL_PLAN = "wp4-final-application-panel-v1"
FINAL_PANEL_AUTHORIZATION = "wp4-final-application-panel-live-v1"
FINAL_PANEL_TASKS = (
    "local-explanation",
    "local-comparison",
    "true-local-miss",
    "clarify-ambiguity",
    "direct-map",
    "local-map-miss",
    "stuck-quiz",
    "explain-to-map",
    "resolve-term",
)
FINAL_PANEL_CONTRACT = (
    "7f92a477b9a2c48e22b87b4ee82755d9205e63e5deb1b47b78531f0bf6a5db8d"
)
FINAL_PANEL_DESCRIPTION = (
    "44fe40c777a3ec394908d6764b206197519edb2da32ca7a03162ba2c6985da0d"
)
FINAL_PANEL_RECIPIENT = (
    "e095bf53268da2fa3b82cabc26d43a9a9a30cf6e3c78b9e29fce0d7084f01e1f"
)
MODEL = "nvidia/nemotron-3.5-super-vl:free"
UPSTREAM = "nvidia"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
QUOTA_SOURCE = "https://openrouter.ai/api/v1/key#.data.free_model_daily_requests"
ATTEMPTS = 120
SAME_DAY_ATTEMPTS = 360
TURN_WINDOW = 185
GRACE_SECONDS = 15
SCRATCH_BYTES = 1 << 30
AS_BYTES = 5 << 30
CAPS = {
    "application_attempts": ATTEMPTS,
    "max_turn_attempts": 6,
    "max_turn_logical_calls": 5,
    "max_turn_retries": 1,
    "offered_concurrency": 1,
    "remote_web": 0,
    "judge": 0,
    "workflow_seconds": 180,
    "lease_seconds": 240,
    "request_seconds": 120,
    "max_application_seconds": 1800,
    "grace_seconds": GRACE_SECONDS,
    "max_refreshes": 2,
    "cpus": 2,
    "address_space_bytes": AS_BYTES,
    "scratch_threshold_bytes": SCRATCH_BYTES,
    "spend_usd": "0.00",
}
DIAGNOSTIC_TURNS = (
    "local-explanation.t1",
    "true-local-miss.t1",
    "direct-map.t1",
    "explain-to-map.t2",
    "resolve-term.t2",
)
LOCAL_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "PYTHON_DOTENV_DISABLED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "LANGSMITH_TRACING": "false",
    "LANGCHAIN_TRACING_V2": "false",
    "WP2_LANGSMITH_ENABLED": "false",
    "CHAT_METRICS_ENABLED": "false",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
}

EVIDENCE_SEMANTICS = content_sha256(
    ["reflex-finalized", "response-bound", "semantic-inputs-v1"]
)
ROUTING_POLICY = content_sha256([ENDPOINT, MODEL, UPSTREAM, "fixed-no-fallback"])


def require(condition, reason):
    if not condition:
        raise EvaluationGuardUnavailable(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def private(path, *, directory=False):
    details = path.lstat()
    file_type = stat.S_ISDIR if directory else stat.S_ISREG
    return (
        file_type(details.st_mode)
        and details.st_uid == os.getuid()
        and not details.st_mode & 0o077
    )


def read_private(path):
    require(
        path.is_absolute() and private(path),
        "expected an owner-only regular input file",
    )
    # Read its bytes once: the operator may atomically replace a refresh input.
    payload = path.read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def utc_time(text):
    value = datetime.fromisoformat(text)
    require(value.utcoffset() == timedelta(0), "expected a UTC timestamp")
    return value.astimezone(UTC)


def approved_daily_batch_limit(plan, grant=None):
    """Resolve the separate daily limit while preserving unmarked one-run approvals."""
    field = "daily_batch_limit"
    limit = plan.get(field, ATTEMPTS)
    require(
        type(limit) is int
        and limit in (ATTEMPTS, SAME_DAY_ATTEMPTS)
        and (
            grant is None
            or (
                (field in plan) == (field in grant)
                and type(grant.get(field, ATTEMPTS)) is int
                and grant.get(field, ATTEMPTS) == limit
            )
        ),
        "daily reservation limit is invalid or differs between approvals",
    )
    return limit


def read_quota(path, identity, reserve, daily_batch_limit=ATTEMPTS):
    """Read only the attested free-request counter from the pinned key/pool."""
    try:
        row, sha = read_private(path)
        observed, reset = (
            utc_time(row[field]) for field in ("observed_at", "reset_at")
        )
        midnight = observed.replace(
            hour=0, minute=0, second=0, microsecond=0
        ) + timedelta(days=1)
        require(
            row.get("source") == QUOTA_SOURCE
            and all(row.get(k) == v for k, v in identity.items())
            and reset == midnight,
            "free-request observation source, key, pool, route or reset differs",
        )
        used, limit, remaining = (row[key] for key in ("used", "limit", "remaining"))
        require(
            all(type(value) is int and value >= 0 for value in (used, limit, remaining))
            and used + remaining == limit,
            "invalid free-model request counts",
        )
        return {
            "provider": "openrouter",
            "model": identity["model"],
            "observed_at": observed.isoformat(),
            "remaining_requests": remaining,
            "demo_reserve": reserve,
            "daily_batch_limit": daily_batch_limit,
        }, sha
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        raise EvaluationGuardUnavailable(
            "free-request observation is unavailable or malformed"
        ) from None


class SubmitWindow:
    """Check a full turn fits before the deadline or the current quota expires."""

    def __init__(self, guard, scope, identity, reserve, refresh_files, deadline):
        self.guard = guard
        self.scope = scope
        self.identity = identity
        self.reserve = reserve
        self.refresh_files = iter(refresh_files)
        self.deadline = deadline
        self.started_submits = 0

    def check(self, _submission=None):
        require(
            (self.deadline - self.guard._clock()).total_seconds() > TURN_WINDOW,
            "insufficient grant time for another complete turn",
        )
        if self.guard.fresh_seconds() <= TURN_WINDOW:
            require(self.started_submits > 0, "initial observation is too old to start")
            path = next(self.refresh_files, None)
            require(path is not None, "quota refresh unavailable for the next turn")
            updated, sha = read_quota(
                path, self.identity, self.reserve, self.guard.quota["daily_batch_limit"]
            )
            self.guard.refresh(updated, scope=self.scope, source_sha256=sha)
        require(
            self.guard.fresh_seconds() > TURN_WINDOW,
            "quota refresh leaves insufficient turn time",
        )
        day = self.guard.state["days"][self.guard.day]
        require(
            self.guard.attempts < self.guard.max_attempts
            and len(day["reservations"]) < day["ceiling"],
            "no provider capacity remains for the next turn",
        )
        self.started_submits += 1


def load_pilot_support(path):
    spec = importlib.util.spec_from_file_location("wp3d_accepted_pilot_support", path)
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    return support


def suite_selection(task_ids=None):
    from backend.evaluation.learner_tasks import (
        GENERATED_BRANCH_POLICY,
        load_task_suite,
    )
    from backend.evaluation.task_benchmark import contract_digest

    suite = load_task_suite().model_copy(
        update={"branch_policy": GENERATED_BRANCH_POLICY}
    )
    tasks = [task.id for task in suite.tasks]
    require(
        len(tasks) == 12 and sum(len(task.turns) for task in suite.tasks) == 20,
        "expected the full v5 learner suite",
    )
    if task_ids is not None:
        require(
            isinstance(task_ids, list)
            and bool(task_ids)
            and [task for task in tasks if task in task_ids] == task_ids,
            "select whole tasks in suite order",
        )
        tasks = task_ids
    return suite, {
        "contract_sha256": contract_digest(suite),
        "tasks": tasks,
        "turns": [
            turn.id for task in suite.tasks if task.id in tasks for turn in task.turns
        ],
    }


def answer_depth_comparison_sha256(plan):
    """Validate the predeclared V1 comparison for this prompt-only arm."""
    comparison = plan.get("comparison")
    require(
        isinstance(comparison, dict)
        and set(comparison) == {"schema_version", "kind", "question", "treatment"}
        and comparison["schema_version"] == "evaluation-comparison-declaration-v1"
        and comparison["kind"] == "runtime"
        and isinstance(comparison["question"], str)
        and bool(comparison["question"].strip()),
        "invalid answer-depth comparison declaration",
    )
    treatment = comparison["treatment"]
    version = plan.get("analyst_prompt_version")
    trial_id = plan.get("trial_id")
    require(
        isinstance(version, str)
        and version in ANSWER_DEPTH_ARMS
        and isinstance(trial_id, str)
        and re.fullmatch(r"pair-[1-3]-" + version, trial_id)
        and isinstance(treatment, dict)
        and set(treatment) == {"field", "left", "right"}
        and treatment["field"] == "prompts"
        and all(is_digest(treatment[side]) for side in ANSWER_DEPTH_ARMS.values())
        and treatment["left"] != treatment["right"]
        and treatment[ANSWER_DEPTH_ARMS[version]]
        == plan["effective_controls"]["prompts"],
        "answer-depth treatment or trial differs from the approved Analyst prompt",
    )
    return content_sha256(comparison)


def reviewed_selection(plan):
    """Bind whole tasks and the comparison identity for the approved trial."""
    schema = plan.get("schema_version")
    candidate = schema == CANDIDATE_PLAN
    answer_depth = schema == ANSWER_DEPTH_PLAN
    panel = schema == FINAL_PANEL_PLAN
    require(
        schema in (BASELINE_PLAN, CANDIDATE_PLAN, ANSWER_DEPTH_PLAN, FINAL_PANEL_PLAN)
        and (candidate or answer_depth) == ("comparison" in plan)
        and plan.get("status") == "reviewed"
        and plan.get("caps") == CAPS,
        "expected the reviewed application plan and limits",
    )
    comparison = plan.get("comparison")
    require(not candidate or isinstance(comparison, dict), "invalid comparison plan")
    task_ids = comparison.get("candidate_task_ids") if candidate else None
    if panel:
        task_ids = list(FINAL_PANEL_TASKS)
    if answer_depth:
        task_ids = list(ANSWER_DEPTH_TASKS)
    require(not candidate or isinstance(task_ids, list), "candidate needs whole tasks")
    suite, selection = suite_selection(task_ids)
    diagnostic_turns = [turn for turn in DIAGNOSTIC_TURNS if turn in selection["turns"]]
    require(
        selection == plan.get("selection")
        and plan.get("capture_turn_ids") == selection["turns"]
        and plan.get("diagnostic_turn_ids") == diagnostic_turns,
        "approved task selection or capture differs",
    )
    if answer_depth:
        return suite, selection, answer_depth_comparison_sha256(plan)
    if panel:
        require(
            len(selection["turns"]) == 15
            and selection["contract_sha256"] == FINAL_PANEL_CONTRACT
            and plan.get("daily_batch_limit") == SAME_DAY_ATTEMPTS
            and plan.get("descriptive_registration_sha256") == FINAL_PANEL_DESCRIPTION
            and plan.get("recipient_scope_sha256") == FINAL_PANEL_RECIPIENT,
            "final panel scope or daily quota differs",
        )
        return suite, selection, plan["descriptive_registration_sha256"]
    if not candidate:
        return suite, selection, None

    from backend.evaluation.saved_run_comparison import comparison_plan_sha256

    try:
        comparison_sha = comparison_plan_sha256(comparison)
    except ValueError as exc:
        raise EvaluationGuardUnavailable("invalid candidate comparison plan") from exc
    retrieval = plan["effective_controls"]["retrieval_configuration"]
    require(
        comparison["kind"] == "runtime"
        and comparison["contract_sha256"] == selection["contract_sha256"]
        and comparison["treatment"]["field"] == "retrieval_configuration"
        and comparison["treatment"]["right"] == content_sha256(retrieval)
        and retrieval["analyst_variant"] == "optimized"
        and retrieval["visualizer_variant"] == "optimized"
        and retrieval["reranker"] == "disabled",
        "comparison treatment differs from the approved Analyst settings",
    )
    return suite, selection, comparison_sha


def source_controls(archive):
    root = Path.cwd()
    require(
        not (root / ".env").exists() and not (root / ".git").exists(),
        "use the verified source-only archive",
    )
    archived = set()
    with tarfile.open(archive, "r:") as bundle:
        for member in bundle:
            if member.isdir():
                continue
            relative = Path(member.name)
            path = root / relative
            require(
                member.isfile()
                and not relative.is_absolute()
                and ".." not in relative.parts
                and path.resolve() == path
                and relative.as_posix() not in archived,
                "invalid source archive entry",
            )
            with bundle.extractfile(member) as captured:
                require(
                    digest(path) == hashlib.file_digest(captured, "sha256").hexdigest(),
                    "extracted source differs from the approved archive",
                )
            archived.add(relative.as_posix())
    require(
        all(str(path.relative_to(root)) in archived for path in root.rglob("*.py")),
        "unarchived Python source exists in the archive tree",
    )
    runtime = {
        str(path.relative_to(root)): digest(path)
        for folder in ("app", "backend")
        for path in sorted((root / folder).rglob("*.py"))
        if not path.is_relative_to(root / "backend/evaluation")
    }
    require(runtime and archive.is_file(), "source archive or runtime tree unavailable")
    return {
        "runtime_sha256": content_sha256(runtime),
        "source_archive_sha256": digest(archive),
        "lock_sha256": digest(root / "uv.lock"),
        "base_commit": BASE,
    }


def worker_environment(schema=None):
    if schema == ANSWER_DEPTH_PLAN:
        return LOCAL_ENV | {"PYTHONHASHSEED": ANSWER_DEPTH_HASH_SEED}
    return LOCAL_ENV


def environment(schema=None):
    return {
        "python": sys.version.split()[0],
        "machine": os.uname().machine,
        "pins_sha256": content_sha256(
            sorted((item.metadata["Name"], item.version) for item in distributions())
        ),
        "environment": worker_environment(schema),
    }


def checked_answer_depth_startup():
    """Verify that the interpreter applied the trial's seed before computing hashes."""
    seed = os.environ.get("PYTHONHASHSEED")
    hash_randomization = sys.flags.hash_randomization
    require(
        seed == ANSWER_DEPTH_HASH_SEED and hash_randomization == 0,
        "Analyst worker requires PYTHONHASHSEED=0 at interpreter startup",
    )
    return {"PYTHONHASHSEED": seed, "hash_randomization": hash_randomization}


def verify_assets(assets):
    from scripts.evaluate_retrieval_pipeline import local_embedder_identity

    storage = Path(assets["storage_dir"])
    encoder = Path(assets["embedder_model_path"])
    require(
        set(assets["snapshot_file_sha256"])
        == {
            "postprocessed_graph_storage_manifest.json",
            "docstore.json",
            "property_graph_store.json",
            "graph_store.json",
            "index_store.json",
            "default__vector_store.json",
        },
        "unexpected storage asset inventory",
    )
    require(
        all(
            (storage / name).resolve().is_relative_to(storage.resolve())
            for name in {*assets["snapshot_file_sha256"], "image__vector_store.json"}
        ),
        "prepared storage files resolve outside the verified asset root",
    )
    snapshot_hashes = {
        file: digest(storage / file) for file in assets["snapshot_file_sha256"]
    }
    require(
        snapshot_hashes == assets["snapshot_file_sha256"],
        "prepared storage content differs",
    )
    snapshot_hashes["image__vector_store.json"] = digest(
        storage / "image__vector_store.json"
    )
    encoder_identity = local_embedder_identity(encoder)
    require(
        encoder_identity == assets["embedder_identity"], "local encoder tree differs"
    )
    actual = storage_snapshot_identity(storage)
    require(actual == assets["storage_identity"], "prepared snapshot identity differs")
    manifest_file = storage / assets["index_manifest"]
    manifest = json.loads(manifest_file.read_bytes())
    postprocess = Path(assets["postprocess_path"])
    manifest_relative = Path(manifest["postprocess_dir"])
    require(
        (
            manifest_relative.is_absolute()
            and manifest_relative.resolve() == postprocess.resolve()
        )
        or (
            not manifest_relative.is_absolute()
            and (Path.cwd() / manifest_relative).resolve() == postprocess.resolve()
        ),
        "prepared reference sidecar root differs from the source archive mount",
    )
    sidecar_names = ("llm_concept_registry.jsonl", "llm_graph_projection_preview.jsonl")
    require(
        all(
            (postprocess / name).resolve().is_relative_to(postprocess.resolve())
            for name in sidecar_names
        ),
        "prepared sidecars resolve outside their verified asset root",
    )
    sidecars = {name: digest(postprocess / name) for name in sidecar_names}
    require(
        sidecars == assets["sidecar_file_sha256"], "prepared reference sidecars differ"
    )
    return {
        "snapshot_assets": {
            "manifest_sha256": [digest(manifest_file)],
            "assets_sha256": content_sha256(
                {"storage": snapshot_hashes, "sidecars": sidecars}
            ),
            "index_build_attestation": "unavailable",
        },
        "embedder": encoder_identity
        | {
            "parameters": {
                "device": "cpu",
                "dtype": "float32",
                "normalize": True,
                "dimensions": 384,
                "max_sequence": 256,
                "batch_size": 5,
            },
        },
    }


def draft_inputs(
    pilot_plan, support_path, archive, postprocess, transfer_policy, task_ids=None
):
    suite, selection = suite_selection(task_ids)
    historical = json.loads(pilot_plan.read_bytes())
    assets = historical["assets"] | {
        "postprocess_path": str(postprocess),
        "sidecar_file_sha256": {
            name: digest(postprocess / name)
            for name in (
                "llm_concept_registry.jsonl",
                "llm_graph_projection_preview.jsonl",
            )
        },
    }
    return suite, {
        "schema_version": BASELINE_PLAN if task_ids is None else CANDIDATE_PLAN,
        "status": "draft",
        "selection": selection,
        "caps": CAPS,
        "daily_batch_limit": SAME_DAY_ATTEMPTS,
        "workflow_code": source_controls(archive),
        "environment": environment(),
        "assets": assets,
        "asset_controls": verify_assets(assets),
        "pilot_support_sha256": digest(support_path),
        "ledger_path": historical["quota_requirements"]["ledger_path"],
        "capture_turn_ids": selection["turns"],
        "diagnostic_turn_ids": [
            turn for turn in DIAGNOSTIC_TURNS if turn in selection["turns"]
        ],
        "serving_evidence_policy": FIXED_ROUTE_EVIDENCE_POLICY,
        "authorization_evidence": None,
        "transfer_policy_path": str(transfer_policy),
        "transfer_policy_sha256": load_transfer_policy(transfer_policy).sha256,
    }


def capture_contract():
    from backend.evaluation.task_web_fixture import PUBLIC_WEB_FIXTURE_SHA256

    return content_sha256(
        ["wp3d-full-v1", "separate-finalized-fields-v1", PUBLIC_WEB_FIXTURE_SHA256]
    )


def analyst_comparison_plan(draft, baseline, question):
    """Bind the candidate against verified saved artifacts without running the baseline."""
    from backend.evaluation.saved_run_comparison import (
        APPLICATION_ARTIFACTS,
        DECLARATION_VERSION,
        _binding,
    )
    from backend.evaluation.saved_run_report import _load_run

    require(private(baseline, directory=True), "baseline must be a private run")
    source = {}
    run = _load_run(baseline, comparison_source=source)
    original = source["manifest"]
    provenance = run["provenance"]
    _, full = suite_selection()
    require(
        provenance["kind"] == "live"
        and provenance["status"] == "completed"
        and not provenance["comparison_fixture"]
        and provenance["contract_sha256"] == full["contract_sha256"]
        and original.get("planned_task_ids") == full["tasks"]
        and original.get("planned_turn_ids") == full["turns"]
        and APPLICATION_ARTIFACTS <= original.get("artifact_sha256", {}).keys()
        and "canonical_artifact_digest_mismatch" not in run["diagnostics"],
        "expected the registered full v5 application baseline",
    )
    left = original["baseline_controls"]
    right = draft["effective_controls"]
    require(
        left["retrieval_configuration"]["analyst_variant"] == "legacy_vector_context"
        and left["retrieval_configuration"]["visualizer_variant"] == "optimized"
        and left["retrieval_configuration"]["reranker"] == "inactive"
        and all(left[key] == value for key, value in draft["asset_controls"].items())
        and all(
            left["workflow_code"][key] == draft["workflow_code"][key]
            for key in ("runtime_sha256", "lock_sha256")
        )
        and all(
            left[key] == draft[key]
            for key in (
                "transfer_policy_sha256",
                "role_serving",
                "serving_evidence_policy",
            )
        )
        and left["model_admission"] == right["model_admission"]
        and left["capture_contract"] == capture_contract()
        and all(
            original["comparison_controls"][key] == right[key]
            for key in ("prompts", "tools", "verified_storage_manifest_sha256")
        )
        and all(
            original["comparison_controls"][field] == expected
            for field, expected in {
                "environment": content_sha256(draft["environment"]),
                "evidence_semantics": EVIDENCE_SEMANTICS,
                "routing_policy": ROUTING_POLICY,
                "branch_policy": content_sha256("prior-delivery-v5"),
                "cache_state": "warm",
                "timing_boundary": "reflex_application",
                "offered_concurrency": CAPS["offered_concurrency"],
            }.items()
        )
        and original["retrieval_diagnostics"]["turn_ids"] == sorted(DIAGNOSTIC_TURNS),
        "candidate does not match the baseline outside the Analyst treatment",
    )
    return {
        "schema_version": DECLARATION_VERSION,
        "kind": "runtime",
        "question": question,
        "contract_sha256": full["contract_sha256"],
        "candidate_task_ids": draft["selection"]["tasks"],
        "treatment": {
            "field": "retrieval_configuration",
            "left": content_sha256(left["retrieval_configuration"]),
            "right": content_sha256(right["retrieval_configuration"]),
        },
        "baseline": _binding(provenance),
    }


def preparation(
    support,
    assets,
    scratch,
    key,
    diagnostics,
    candidate=False,
    *,
    preview=False,
    analyst_prompt_version=None,
    panel_groq_key=None,
):
    from backend.configs.paths import PathSettings
    from backend.configs.search import KnowledgeGraphSearchSettings
    from backend.configs.storage import LocalStorageSettings, StorageSettings
    from backend.evaluation.application_delivery import (
        prepare_guarded_reflex_workflow,
        prepared_application_controls,
    )
    from backend.workflows.agents.retrieval_diagnostics import (
        prepare_retrieval_diagnostics,
    )

    storage_path = Path(assets["storage_dir"])
    encoder_path = Path(assets["embedder_model_path"])
    if preview:
        indexer = SimpleNamespace(
            path_settings=PathSettings(
                _env_file=None,
                local_storage_dir=storage_path,
                parsed_pdfs_dir=scratch / "parsed_pdfs",
                parsed_images_dir=scratch / "parsed_images",
                parsed_texts_dir=scratch / "parsed_texts",
            ),
            kg_search_settings=KnowledgeGraphSearchSettings(_env_file=None),
            get_retriever=lambda _: object(),
        )
    else:
        indexer, loaded_path, loaded_identity = support.load_prepared(
            {"assets": assets}, scratch, synthetic=False
        )
        require(
            loaded_path == encoder_path.resolve()
            and loaded_identity == assets["embedder_identity"]
            and indexer.path_settings.local_storage_dir.resolve()
            == storage_path.resolve(),
            "loaded storage or query encoder differs from the verified assets",
        )
    if candidate:
        indexer.kg_search_settings = indexer.kg_search_settings.model_copy(
            update={
                "analyst_retrieval_mode": "optimized",
                "analyst_reranker_mode": "disabled",
            }
        )
    if panel_groq_key is not None:
        indexer.kg_search_settings = indexer.kg_search_settings.model_copy(
            update={"visualizer_source_linked_focus": True}
        )
    models, limits = support.settings(MODEL, key, encoder_path)
    if panel_groq_key is not None:
        from pydantic import SecretStr

        from backend.configs.models import with_groq_control_roles

        models = with_groq_control_roles(models, SecretStr(panel_groq_key))
    if analyst_prompt_version is not None:
        require(
            not candidate
            and analyst_prompt_version in ANSWER_DEPTH_ARMS
            and models.analyst.prompt_version == "v6",
            "answer-depth experiment requires the legacy Analyst v6 reference",
        )
        if analyst_prompt_version != models.analyst.prompt_version:
            models.analyst = models.analyst.model_copy(
                update={"prompt_version": analyst_prompt_version}
            )
    storage = LocalStorageSettings(_env_file=None, storage_path=storage_path)
    storage_settings = StorageSettings(
        _env_file=None,
        document_storage=storage,
        index_storage=storage,
        vector_storage=storage,
        property_graph_storage=storage,
    )
    with prepare_retrieval_diagnostics(bool(diagnostics)):
        wrapper = prepare_guarded_reflex_workflow(
            limits,
            models_settings=models,
            path_settings=indexer.path_settings,
            storage_settings=storage_settings,
            indexer=indexer,
        )
    settings = limits.settings
    require(
        not settings.shared_quotas_enabled
        and settings.global_active_workflows == CAPS["offered_concurrency"]
        and settings.max_logical_llm_calls_per_turn == CAPS["max_turn_logical_calls"]
        and settings.max_llm_attempts_per_turn == CAPS["max_turn_attempts"]
        and settings.max_retries_per_turn == CAPS["max_turn_retries"]
        and settings.workflow_timeout_seconds == CAPS["workflow_seconds"]
        and settings.workflow_lease_seconds == CAPS["lease_seconds"],
        "prepared application admission caps differ",
    )
    controls = prepared_application_controls(wrapper, split_settings=True)
    if panel_groq_key is not None:
        from scripts.wp4_final_panel import role_bindings

        return indexer, wrapper, limits, role_bindings(wrapper, controls)
    roles, wire = support.preview_details(wrapper)
    require(
        all(roles[role]["request_timeout"] == CAPS["request_seconds"] for role in wire),
        "prepared provider request timeout differs",
    )
    require(
        controls["retrieval_configuration"]["analyst_variant"]
        == ("optimized" if candidate else "legacy_vector_context")
        and controls["retrieval_configuration"]["visualizer_variant"] == "optimized"
        and controls["retrieval_configuration"]["reranker"]
        == ("disabled" if candidate else "inactive"),
        "prepared retrieval settings differ",
    )
    require(
        wire.keys() == support.ROLE_CAPS.keys()
        and all(
            row["max_tokens"] == support.ROLE_CAPS[role] for role, row in wire.items()
        ),
        "prepared role token caps differ",
    )
    require(
        any(
            binding.get("response_format", {}).get("json_schema", {}).get("strict")
            is True
            for binding in wire["orchestrator"]["bindings"]
        ),
        "strict Orchestrator routing is unavailable",
    )
    return (
        indexer,
        wrapper,
        limits,
        {"effective_controls": controls, "roles": roles, "wire": wire},
    )


def fixed_role_serving(wire):
    """Derive configured role identities from the prepared fixed OpenRouter wire."""
    configured = {}
    for role, row in wire.items():
        provider = row["provider"]
        require(
            row["endpoint"] == ENDPOINT
            and row["model"] == MODEL
            and set(provider) <= {"only", "allow_fallbacks", "require_parameters"}
            and provider.get("only") == [UPSTREAM]
            and provider.get("allow_fallbacks") is False
            and (
                provider.get("require_parameters") is None
                or type(provider["require_parameters"]) is bool
            )
            and (role != "orchestrator" or provider["require_parameters"] is True)
            and all(
                binding.get("provider", provider) == provider
                for binding in row["bindings"]
            ),
            "prepared wire routing controls differ",
        )
        configured[role] = {
            "configured_sha256": content_sha256(
                ["openrouter", MODEL, UPSTREAM, provider.get("require_parameters")]
            ),
            "observed_sha256": None,
        }
    return configured


def verify_role_serving(plan, wire):
    if plan.get("schema_version") == FINAL_PANEL_PLAN:
        from scripts.wp4_final_panel import serving_bindings

        require(
            plan["serving_evidence_policy"] == FIXED_ROUTE_EVIDENCE_POLICY
            and plan["role_serving"] == serving_bindings(wire),
            "approved mixed role serving differs",
        )
        return
    configured = fixed_role_serving(wire)
    roles = plan["role_serving"]
    require(
        plan["serving_evidence_policy"] == FIXED_ROUTE_EVIDENCE_POLICY
        and isinstance(roles, dict)
        and roles.keys() == configured.keys()
        and all(
            isinstance(row, dict)
            and set(row) == {"configured_sha256", "observed_sha256"}
            and row["configured_sha256"] == configured[role]["configured_sha256"]
            and (row["observed_sha256"] is None or is_digest(row["observed_sha256"]))
            for role, row in roles.items()
        ),
        "approved per-role configured route differs",
    )


def load_transfer_policy(path, expected_sha=None):
    require(
        path.is_absolute()
        and path.resolve() == path
        and private(path)
        and private(path.parent, directory=True),
        "evaluation transfer policy must be an owner-only control",
    )
    with path.open("rb") as file:
        policy = TransferPolicy(file.read(16_385))
    require(
        expected_sha is None or policy.sha256 == expected_sha,
        "evaluation transfer policy digest differs",
    )
    return policy


def grant_limits(authorization):
    if authorization == FINAL_PANEL_AUTHORIZATION:
        from backend.evaluation.groq_application import (
            PANEL_FREE_ATTEMPTS,
            PANEL_TRIAL_MAX_USD,
        )

        return PANEL_FREE_ATTEMPTS, str(PANEL_TRIAL_MAX_USD)
    require(
        authorization == "one-wp3d-v5-full-application-run",
        "invalid authorization scope",
    )
    return ATTEMPTS, CAPS["spend_usd"]


def verified_grant(args, plan, plan_sha, selection, key):
    grant, grant_sha = read_private(args.grant)
    require(
        is_digest(args.grant_sha256) and grant_sha == args.grant_sha256,
        "grant bytes differ from the independently approved SHA-256",
    )
    approved_daily_batch_limit(plan, grant)
    now = datetime.now(UTC)
    starts, ends = (utc_time(grant[field]) for field in ("starts_at", "ends_at"))
    collection_seconds = grant["collection_seconds"]
    panel = plan.get("schema_version") == FINAL_PANEL_PLAN
    authorization = (
        FINAL_PANEL_AUTHORIZATION if panel else "one-wp3d-v5-full-application-run"
    )
    attempts, spend = grant_limits(authorization)
    require(
        grant.get("authorization") == authorization
        and grant.get("plan_sha256") == plan_sha
        and is_digest(plan.get("transfer_policy_sha256"))
        and grant.get("transfer_policy_sha256") == plan["transfer_policy_sha256"]
        and grant.get("source_archive_sha256")
        == plan["workflow_code"]["source_archive_sha256"]
        and grant.get("launcher_sha256") == digest(Path(__file__))
        and grant.get("benchmark_freeze_sha256") == selection["contract_sha256"]
        and grant.get("scratch") == str(args.scratch)
        and now.date() == starts.date() == ends.date()
        and starts <= now < ends
        and type(collection_seconds) is int
        and 0 < collection_seconds <= 1800
        and now + timedelta(seconds=collection_seconds + GRACE_SECONDS) <= ends
        and grant.get("spend_usd") == spend
        and grant.get("allowed_attempts") == attempts
        and grant.get("grace_seconds") == GRACE_SECONDS,
        "grant does not cover this exact execution",
    )
    identity = grant["identity"]
    require(
        set(identity) == {"key_sha256", "model", "upstream", "pool_id", "grant_id"}
        and identity.get("key_sha256") == hashlib.sha256(key.encode()).hexdigest()
        and identity.get("model") == MODEL
        and identity.get("upstream") == UPSTREAM
        and isinstance(identity.get("pool_id"), str)
        and identity["pool_id"].strip()
        and re.fullmatch(r"[A-Za-z0-9_-]{12,80}", identity.get("grant_id", "")),
        "unapproved key or request pool",
    )
    require(
        type(grant["demo_reserve"]) is int
        and grant["demo_reserve"] >= 20
        and isinstance(grant["refresh_files"], list)
        and len(grant["refresh_files"]) <= 2
        and len(set(grant["refresh_files"])) == len(grant["refresh_files"]),
        "invalid immutable reserve or refresh slots",
    )
    evidence_path = Path(grant["evidence_path"])
    evidence, evidence_sha = read_private(evidence_path)
    require(
        evidence_sha == grant["evidence_sha256"]
        and (panel or evidence_sha == plan["authorization_evidence"])
        and evidence["identity"] == identity
        and evidence["endpoint"] == ENDPOINT
        and evidence.get("transfer_policy_sha256") == plan["transfer_policy_sha256"]
        and isinstance(evidence.get("transfer_scope"), str)
        and bool(evidence["transfer_scope"].strip())
        and utc_time(evidence["verified_at"]).date() == now.date()
        and utc_time(evidence["verified_at"]) <= now < utc_time(evidence["valid_until"])
        and now + timedelta(seconds=collection_seconds)
        <= utc_time(evidence["valid_until"])
        and all(
            evidence.get(field) is True
            for field in (
                "fixed_free_route_verified",
                "all_charges_zero",
                "data_transfer_approved",
                "retention_and_training_verified",
                "documented_limits_reviewed",
                "advertised_capabilities_reviewed",
                "evaluation_egress_controls_verified",
            )
        ),
        "current serving, privacy, transfer, entitlement or spend proof is unavailable",
    )
    if panel:
        from scripts.wp4_final_panel import verify_release

        args.panel_binding = verify_release(args, plan, grant, now)
    return grant, grant_sha, now + timedelta(seconds=collection_seconds)


def claim_grant(ledger, grant_id, grant_sha):
    path = ledger.parent / f"wp3d-{grant_id}.claim"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(grant_sha + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _hard_application_deadline(_signum, _frame):
    raise KeyboardInterrupt("WP3D application deadline reached")


def stop_on_unavailable_route(guard):
    def check(response):
        if response.status_code in {401, 402, 403, 404}:
            raise EvaluationGuardUnavailable(
                "fixed provider rejected the approved route"
            )

    async def check_async(response):
        check(response)

    for sync, asynchronous in guard._clients:
        sync.event_hooks["response"].append(check)
        asynchronous.event_hooks["response"].append(check_async)


def collect(args):
    from backend.evaluation.application_delivery import run_reflex_task_benchmark
    from backend.evaluation.evaluation_reporting import TASK_RUN_CHECKPOINT, _write_json
    from backend.evaluation.task_benchmark import GeneratedTaskSetup
    from backend.utils.chat_limits import bind_evaluation_budget

    plan, plan_sha = read_private(args.plan)
    schema = plan["schema_version"]
    panel = schema == FINAL_PANEL_PLAN
    startup = checked_answer_depth_startup() if schema == ANSWER_DEPTH_PLAN else None
    suite, selection, comparison_sha = reviewed_selection(plan)
    key = os.environ.get("OPENROUTER_API_KEY")
    require(
        key and not os.environ.get("OFFLINE_NETWORK_LOG"),
        "no live credential/grant environment",
    )
    require(
        plan["workflow_code"] == source_controls(args.archive)
        and plan["environment"] == environment(schema)
        and plan["pilot_support_sha256"] == digest(args.pilot_support),
        "approved source, task selection, capture or runtime environment differs",
    )
    grant, grant_sha, deadline = verified_grant(args, plan, plan_sha, selection, key)
    attempts, _ = grant_limits(grant["authorization"])
    if panel:
        from backend.evaluation.groq_application import (
            PANEL_PAID_ATTEMPTS,
            PANEL_TRIAL_MAX_USD,
            GroqApplicationGuard,
        )
        from scripts.wp3d_quota_metadata import _key
        from scripts.wp4_final_panel import admission, verify_descriptor

        require(
            type(args.groq_key_fd) is int, "a protected Groq descriptor is required"
        )
        release_sha, groq_key_sha = args.panel_binding
        groq_key = _key(args.groq_key_fd)
        verify_descriptor(groq_key, groq_key_sha)
    daily_batch_limit = approved_daily_batch_limit(plan, grant)
    started = monotonic()
    with ExitStack() as cleanup:
        old_handler = signal.signal(signal.SIGALRM, _hard_application_deadline)
        cleanup.callback(signal.signal, signal.SIGALRM, old_handler)
        signal.setitimer(signal.ITIMER_REAL, grant["collection_seconds"])
        cleanup.callback(signal.setitimer, signal.ITIMER_REAL, 0)
        ledger, output, initial = map(
            Path, (grant["ledger"], grant["output"], grant["initial_quota"])
        )
        refresh_paths = tuple(map(Path, grant["refresh_files"]))
        require(
            str(ledger) == plan["ledger_path"]
            and ledger.is_absolute()
            and ledger.resolve() == ledger
            and private(ledger.parent, directory=True)
            and (not ledger.exists() or private(ledger))
            and (
                not ledger.with_suffix(".lock").exists()
                or private(ledger.with_suffix(".lock"))
            )
            and not ledger.is_relative_to(args.scratch)
            and output.parent == args.scratch
            and output.resolve() == output
            and not output.exists()
            and initial not in refresh_paths
            and all(
                path.is_absolute()
                and private(path.parent, directory=True)
                and not path.resolve().is_relative_to(args.scratch)
                and not path.resolve().is_relative_to(ledger.parent)
                for path in (initial, *refresh_paths)
            ),
            "quota, ledger or output root is outside the approved private layout",
        )
        require(
            len(os.sched_getaffinity(0)) <= 2
            and resource.getrlimit(resource.RLIMIT_AS) == (AS_BYTES, AS_BYTES)
            and all(
                os.environ.get(name)
                and Path(os.environ[name]).resolve().is_relative_to(args.scratch)
                for name in ("TMPDIR", "HOME", "XDG_CACHE_HOME", "HF_HOME", "NLTK_DATA")
            ),
            "reviewed CPU, memory or scratch isolation is absent",
        )
        write_roots = (args.scratch, ledger.parent)
        transfer_path = Path(plan["transfer_policy_path"])
        read_roots = (
            transfer_path,
            Path.cwd(),
            args.pilot_support,
            args.archive,
            args.plan,
            args.grant,
            *(
                Path(plan["assets"][key])
                for key in ("storage_dir", "embedder_model_path", "postprocess_path")
            ),
        )
        require(
            not any(
                path.resolve().is_relative_to(root)
                or root.is_relative_to(path.resolve())
                for path in read_roots
                for root in write_roots
            ),
            "the source, grant, plan, and prepared assets must be outside live write roots",
        )
        transfer_policy = load_transfer_policy(
            transfer_path, plan["transfer_policy_sha256"]
        )
        support = load_pilot_support(args.pilot_support)
        support.restrict_live_writes(args.scratch, ledger.parent)
        watch = support.start_scratch_watch(args.scratch, SCRATCH_BYTES)
        cleanup.callback(watch.set)
        require(
            verify_assets(plan["assets"]) == plan["asset_controls"],
            "prepared assets changed",
        )
        initial_quota, sha = read_quota(
            initial, grant["identity"], grant["demo_reserve"], daily_batch_limit
        )
        require(
            sha == grant["initial_quota_sha256"],
            "initial quota does not match the grant",
        )
        scope = content_sha256(
            {"grant_sha256": grant_sha, "identity": grant["identity"]}
        )
        guard_args = {
            "quota": initial_quota,
            "max_attempts": attempts,
            "quota_scope": scope,
            "max_refreshes": len(refresh_paths),
        }
        if panel:
            guard = GroqApplicationGuard(
                ledger,
                **guard_args,
                paid_path=args.scratch / "groq-paid",
                paid_attempts=PANEL_PAID_ATTEMPTS,
                paid_ceiling=PANEL_TRIAL_MAX_USD,
                expires_at=deadline,
                # The suite adjudicates the actual rendered follow-up before admission.
                approved_turns={
                    (task.id, turn.id): None
                    for task in suite.tasks
                    if task.id in selection["tasks"]
                    for turn in task.turns
                },
                transfer_policy_sha256=transfer_policy.sha256,
                groq_key_sha256=groq_key_sha,
                openrouter_key_sha256=grant["identity"]["key_sha256"],
                panel_grant_sha256=grant_sha,
                panel_trial=grant["trial"],
            )
        else:
            guard = EvaluationGuard(ledger, **guard_args, fixed_provider=UPSTREAM)
        with guard, bind_evaluation_budget(guard):
            day = guard.state["days"][guard.day]
            before = len(day["reservations"])
            require(
                day["ceiling"] - before >= attempts,
                "initial quota and ledger cannot cover the full allowance",
            )
            prompt_selection = (
                {"analyst_prompt_version": plan["analyst_prompt_version"]}
                if schema == ANSWER_DEPTH_PLAN
                else {}
            )
            if panel:
                marker = admission(
                    ledger,
                    grant["trial"],
                    release_sha,
                    recovery="interrupted_execution" in plan,
                )
                prompt_selection["panel_groq_key"] = groq_key
            indexer, wrapper, limits, loaded = preparation(
                support,
                plan["assets"],
                args.scratch,
                key,
                plan["diagnostic_turn_ids"],
                schema == CANDIDATE_PLAN,
                **prompt_selection,
            )
            require(
                all(plan[field] == value for field, value in loaded.items()),
                "loaded workflow differs from the approved wire and settings",
            )
            verify_role_serving(plan, loaded["roles"] if panel else loaded["wire"])
            baseline = plan["asset_controls"] | {
                "workflow_code": plan["workflow_code"],
                "serving_evidence_policy": plan["serving_evidence_policy"],
                "role_serving": plan["role_serving"],
                "transfer_policy_sha256": transfer_policy.sha256,
                "capture_contract": capture_contract(),
            }
            if panel:
                baseline["panel_grant_sha256"] = grant_sha
                baseline["panel_release_sha256"] = release_sha
                baseline["panel_trial"] = grant["trial"]
            controls = dict(loaded["effective_controls"])
            for field in ("model_admission", "retrieval_configuration"):
                baseline[field] = controls.pop(field)
            setup = GeneratedTaskSetup(
                **controls,
                comparison_plan_sha256=comparison_sha or plan_sha,
                storage_backend="local",
                environment=content_sha256(plan["environment"]),
                evidence_semantics=EVIDENCE_SEMANTICS,
                routing_policy=(
                    content_sha256(plan["role_serving"]) if panel else ROUTING_POLICY
                ),
                cache_state="warm",
                timing_boundary="reflex_application",
                task_ids=selection["tasks"],
                approved_review_turn_ids=plan["capture_turn_ids"],
                retrieval_diagnostic_turn_ids=plan["diagnostic_turn_ids"],
                baseline_controls=baseline,
            )
            window = SubmitWindow(
                guard,
                scope,
                grant["identity"],
                grant["demo_reserve"],
                refresh_paths,
                deadline,
            )
            if not panel:
                support.enforce_transport(guard, MODEL, UPSTREAM)
            stop_on_unavailable_route(guard)
            require(
                min(guard.fresh_seconds(), (deadline - guard._clock()).total_seconds())
                > TURN_WINDOW,
                "initial observation or grant is too old to start",
            )
            claim_grant(ledger, grant["identity"]["grant_id"], grant_sha)
            if panel:
                claim_grant(ledger, marker, release_sha)
            try:
                result = run_reflex_task_benchmark(
                    output,
                    setup=setup,
                    prepare_workflow=lambda _: wrapper,
                    limits=limits,
                    retrieval_settings=indexer.kg_search_settings,
                    get_document=lambda chunk_id: (
                        indexer.storage_context.docstore.get_document(
                            chunk_id, raise_error=False
                        )
                    ),
                    authorized=True,
                    private_scratch=args.scratch,
                    suite=suite,
                    before_submit=window.check,
                    transfer_policy=transfer_policy,
                )
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                try:
                    durable = json.loads(ledger.read_bytes())["days"][guard.day]
                    ledger_after = len(durable["reservations"])
                except (OSError, ValueError, TypeError, KeyError):
                    durable, ledger_after = {}, None
                accounted = (
                    ledger_after is not None and ledger_after - before == guard.attempts
                )
                if panel:
                    try:
                        settled = sorted(guard.paid_path.glob("*.settled.json"))
                        reserved = sorted(guard.paid_path.glob("*.reserved.json"))
                        accounted = bool(
                            accounted
                            and len(reserved) == len(settled) == len(guard.receipts)
                            and [json.loads(path.read_bytes()) for path in settled]
                            == guard.receipts
                        )
                    except (OSError, ValueError):
                        accounted = False
                receipt = {
                    "grant_sha256": grant_sha,
                    "plan_sha256": plan_sha,
                    **(
                        {"trial_id": plan["trial_id"], "interpreter_startup": startup}
                        if startup is not None
                        else {}
                    ),
                    **(
                        {"comparison_plan_sha256": comparison_sha}
                        if comparison_sha is not None
                        else {}
                    ),
                    "verified_prefix_artifacts": {
                        name: digest(output / name)
                        for name in (
                            TASK_RUN_CHECKPOINT,
                            "manifest.json",
                            "task_suite.json",
                        )
                        if (output / name).is_file()
                    },
                    "initial_quota_sha256": sha,
                    "quota_scope": scope,
                    "quota_source": QUOTA_SOURCE,
                    "elapsed_seconds": monotonic() - started,
                    "application_deadline": deadline.isoformat(),
                    "allowed_attempts": attempts,
                    "daily_batch_limit": daily_batch_limit,
                    "effective_daily_ceiling_before": day["ceiling"],
                    "effective_daily_ceiling_after": durable.get("ceiling"),
                    "ledger_before": before,
                    "ledger_after": ledger_after,
                    "accounting_reconciled": accounted,
                    **guard.provenance(),
                    "refreshes": [
                        row
                        for row in durable.get("refreshes", ())
                        if row["scope_sha256"] == scope
                    ],
                }
                _write_json(args.scratch / "execution-receipt.json", receipt)
                require(accounted, "guard and durable reservations differ")
            if panel:
                require(result["registered"], "final panel trial did not register")
                claim_grant(ledger, f"{marker}-reconciled", release_sha)
            print(
                json.dumps({"registered": result["registered"], "output": str(output)})
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("preview", "collect"):
        command = modes.add_parser(mode)
        for field in ("archive", "scratch", "pilot-support"):
            command.add_argument(f"--{field}", type=Path, required=True)
    for field in ("pilot-plan", "postprocess", "transfer-policy"):
        modes.choices["preview"].add_argument(f"--{field}", type=Path, required=True)
    modes.choices["preview"].add_argument("--baseline-run", type=Path)
    modes.choices["preview"].add_argument("--candidate-task", action="append")
    modes.choices["preview"].add_argument("--question")
    for field in ("plan", "grant"):
        modes.choices["collect"].add_argument(f"--{field}", type=Path, required=True)
    modes.choices["collect"].add_argument("--grant-sha256", required=True)
    modes.choices["collect"].add_argument("--panel-release", type=Path)
    modes.choices["collect"].add_argument("--panel-release-sha256")
    modes.choices["collect"].add_argument("--groq-key-fd", type=int)
    args = parser.parse_args(argv)
    os.umask(0o077)
    require(
        args.scratch.resolve() == args.scratch
        and args.scratch.is_relative_to(Path("/tmp"))
        and private(args.scratch, directory=True)
        and all(os.environ.get(name) == value for name, value in LOCAL_ENV.items())
        and not any(
            os.environ.get(name)
            for name in (
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "ALL_PROXY",
                "http_proxy",
                "https_proxy",
                "all_proxy",
            )
        ),
        "use the reviewed telemetry-free CPU environment and owner-only scratch",
    )
    if args.mode == "collect":
        collect(args)
        return
    from backend.utils.chat_limits import bind_evaluation_budget

    require(
        os.environ.get("OFFLINE_NETWORK_LOG")
        and not os.environ.get("OPENROUTER_API_KEY"),
        "preview requires the offline guard and no real credential",
    )
    require(
        len({bool(args.baseline_run), bool(args.candidate_task), bool(args.question)})
        == 1,
        "candidate preview requires a baseline, ordered whole tasks and a question",
    )
    _, draft = draft_inputs(
        args.pilot_plan,
        args.pilot_support,
        args.archive,
        args.postprocess,
        args.transfer_policy,
        args.candidate_task,
    )
    support = load_pilot_support(args.pilot_support)
    ledger = args.scratch / "preview-ledger.json"
    require(not ledger.exists(), "preview requires a fresh scratch ledger")
    quota = {
        "observed_at": datetime.now(UTC).isoformat(),
        "provider": "openrouter",
        "model": MODEL,
        "remaining_requests": draft["daily_batch_limit"],
        "demo_reserve": 0,
        "daily_batch_limit": draft["daily_batch_limit"],
    }
    with (
        EvaluationGuard(
            ledger, quota=quota, max_attempts=ATTEMPTS, fixed_provider=UPSTREAM
        ) as guard,
        bind_evaluation_budget(guard),
    ):
        _, _, _, loaded = preparation(
            support,
            draft["assets"],
            args.scratch,
            "offline-placeholder",
            draft["diagnostic_turn_ids"],
            args.candidate_task is not None,
            preview=True,
        )
        require(not any(guard.provenance().values()), "preview reserved a dispatch")
        draft["role_serving"] = fixed_role_serving(loaded["wire"])
        draft.update(loaded)
        if args.baseline_run is not None:
            draft["comparison"] = analyst_comparison_plan(
                draft, args.baseline_run, args.question
            )
            reviewed_selection(draft | {"status": "reviewed"})
        print(json.dumps(draft, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (EvaluationGuardUnavailable, ValueError, KeyError, OSError) as error:
        sys.exit(str(error))
