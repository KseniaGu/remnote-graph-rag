"""Run local retrieval benchmarks and debugging for Graph RAG retrieval.

By default this script scores reviewed benchmark cases from
backend/evaluation/cases/retrieval/benchmark_cases.jsonl against local production storage. Pass
--debug-default-queries to run the older exploratory query set without scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import tarfile
import time
from collections import Counter, deque
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from backend.configs.paths import PathSettings
    from backend.configs.search import KnowledgeGraphSearchSettings
    from backend.knowledge_graph.indexer import KnowledgeGraphIndexer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.evaluation.evaluation_reporting import (  # noqa: E402
    DEFAULT_EVALUATION_ROOT,
    allocate_run_dir,
    content_sha256,
    register_completed_run,
    register_failed_run,
    storage_snapshot_identity,
)
from backend.evaluation.retrieval_benchmark import (  # noqa: E402
    ActualEvidence,
    BenchmarkValidationError,
    CaseResult,
    EvidenceCatalog,
    ReferenceValidationReport,
    actual_evidence_from_analyst_result,
    actual_evidence_from_legacy_results,
    actual_evidence_from_visualizer_result,
    enrich_source_observations,
    load_benchmark_cases,
    render_context_relevance_review,
    render_markdown_summary,
    score_case,
    summarize_results,
    validate_benchmark_references,
)

DEFAULT_RUN_ROOT = (
    ROOT_DIR / "data" / "production" / "full_optimized_pipeline_run_updated"
)
DEFAULT_STORAGE_DIR = ROOT_DIR / "storage"
DEFAULT_RAW_DATA_DIR = ROOT_DIR / "data" / "raw" / "AI Research"
DEFAULT_EMBEDDER_DIR = ROOT_DIR / "models" / "all-MiniLM-L6-v2"
DEFAULT_BENCHMARK_FILE = (
    ROOT_DIR
    / "backend"
    / "evaluation"
    / "cases"
    / "retrieval"
    / "benchmark_cases.jsonl"
)

DEFAULT_ANALYST_QUERIES = [
    "Text Classification",
    "text classification datasets",
    "logistic regression for text classification",
    "Naive Bayes vs Logistic Regression",
    "CLIP training objective",
    "Kaggle agents / ReAct",
]

DEFAULT_VISUALIZER_QUERY_SETS = [
    ["Text Classification Methods"],
    ["Text Classification Datasets"],
    ["Naive Bayes", "Logistic Regression"],
    ["CLIP Training Objective"],
    ["CLIP architecture"],
    ["Kaggle agents", "ReAct orchestration"],
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate local Graph RAG retrieval outputs against reviewed benchmark cases.",
    )
    parser.add_argument(
        "--benchmark-file",
        type=Path,
        default=DEFAULT_BENCHMARK_FILE,
        help="JSONL benchmark file. Ignored when --debug-default-queries is used.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=None,
        help="Benchmark case id to run. Repeat for multiple cases.",
    )
    parser.add_argument(
        "--debug-default-queries",
        action="store_true",
        help="Run the exploratory default/ad hoc queries instead of scoring benchmark cases.",
    )
    parser.add_argument(
        "--fail-on-threshold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exit with code 1 when any benchmark case fails.",
    )
    parser.add_argument(
        "--validate-references-only",
        action="store_true",
        help="Validate benchmark evidence IDs against storage and exit without loading the index.",
    )
    parser.add_argument(
        "--allow-invalid-benchmark-references",
        action="store_true",
        help="Continue retrieval even if benchmark evidence IDs are stale or unavailable.",
    )
    parser.add_argument(
        "--comparison-setup",
        type=Path,
        help="Reviewed private setup JSON for a declared prepared-retrieval comparison.",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=DEFAULT_STORAGE_DIR,
        help="Local final_storage directory to load.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for outputs. By default, allocate an immutable timestamped "
            "directory under <evaluation-root>/runs."
        ),
    )
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        default=DEFAULT_EVALUATION_ROOT,
        help="Root for saved evaluation runs.",
    )
    parser.add_argument(
        "--write-relevance-review",
        type=Path,
        default=None,
        help="Write an observed top-10 Markdown review sheet without changing labels.",
    )
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=DEFAULT_RAW_DATA_DIR,
        help="Raw data directory recorded in PathSettings.",
    )
    parser.add_argument(
        "--parsed-pdfs-dir",
        type=Path,
        help="Parsed PDFs directory recorded in PathSettings.",
    )
    parser.add_argument(
        "--parsed-images-dir",
        type=Path,
        help="Parsed images directory recorded in PathSettings.",
    )
    parser.add_argument(
        "--parsed-texts-dir",
        type=Path,
        help="Parsed external text directory recorded in PathSettings.",
    )
    parser.add_argument(
        "--embedder-model-path",
        type=Path,
        default=None,
        help="Local HuggingFace embedder path. Defaults to EMBEDDER_MODEL_PATH, then models/all-MiniLM-L6-v2.",
    )
    parser.add_argument(
        "--analyst-reranker-mode",
        choices=["config", "disabled", "sentence_transformers", "ollama_llm_rerank"],
        default="config",
        help="Override Analyst reranker mode. 'config' uses KnowledgeGraphSearchSettings defaults.",
    )
    parser.add_argument(
        "--mode",
        choices=["both", "analyst", "visualizer"],
        default="both",
        help="Which retrieval path to run.",
    )
    parser.add_argument(
        "--analyst-variant",
        choices=["config", "optimized", "legacy_vector_context", "source_vector_only"],
        default="config",
        help=(
            "Analyst implementation to score. 'config' uses the runtime "
            "KnowledgeGraphSearchSettings selection."
        ),
    )
    parser.add_argument(
        "--visualizer-variant",
        choices=["config", "optimized", "legacy_vector_context"],
        default="config",
        help=(
            "Visualizer implementation to score. 'config' uses the runtime "
            "KnowledgeGraphSearchSettings selection."
        ),
    )
    parser.add_argument(
        "--analyst-query",
        action="append",
        default=None,
        help="Analyst query to run. Repeat for multiple queries.",
    )
    parser.add_argument(
        "--visualizer-query",
        action="append",
        default=None,
        help=(
            "Visualizer query set to run. Repeat for multiple plots. "
            "Use 'query one||query two' for a multi-query visualization request."
        ),
    )
    parser.add_argument(
        "--include-legacy-analyst",
        action="store_true",
        help="Also run the legacy VectorContextRetriever Analyst formatting path.",
    )
    parser.add_argument(
        "--include-legacy-visualizer",
        action="store_true",
        help="Also run the legacy VectorContextRetriever Visualizer formatting path.",
    )
    parser.add_argument(
        "--no-render-html",
        action="store_false",
        dest="render_html",
        help="Do not write Plotly HTML files for Visualizer outputs.",
    )
    parser.set_defaults(render_html=True)
    parser.add_argument(
        "--render-png",
        action="store_true",
        help="Write PNG images for Visualizer outputs. Requires Plotly image export support, usually kaleido.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open Visualizer figures interactively with Plotly show().",
    )
    args = parser.parse_args(argv)
    if (
        args.analyst_variant == "source_vector_only"
        and args.analyst_reranker_mode != "disabled"
    ):
        parser.error("source_vector_only requires --analyst-reranker-mode disabled")
    if args.analyst_variant == "source_vector_only" and (
        args.mode != "analyst" or args.debug_default_queries
    ):
        parser.error(
            "source_vector_only requires --mode analyst and scored benchmark mode"
        )
    return args


def timestamp_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def resolve_output_dir(output_dir: Path | None, evaluation_root: Path) -> Path:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    output_dir = allocate_run_dir("retrieval", evaluation_root)
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def resolve_embedder_path(requested_path: Path | None) -> Path:
    if requested_path is not None:
        return requested_path.expanduser().resolve()

    from backend.configs.models import ModelSettings

    configured_path = Path(ModelSettings().embedder.model_path).expanduser()
    if configured_path.exists():
        return configured_path.resolve()

    if DEFAULT_EMBEDDER_DIR.exists():
        return DEFAULT_EMBEDDER_DIR.resolve()

    return configured_path


def local_embedder_identity(model_path: Path) -> dict[str, str] | None:
    """Identifies a loaded local Hugging Face model by names and file contents."""
    digest = hashlib.sha256()
    has_weights = False
    pending = [model_path]
    try:
        if not (model_path / "config.json").is_file():
            return None
        while pending:
            for entry in sorted(pending.pop().iterdir()):
                if entry.is_dir():
                    # File links may point to Hugging Face cache blobs. Directory
                    # links make the scope of the model tree ambiguous.
                    if entry.is_symlink():
                        return None
                    pending.append(entry)
                    continue
                if not entry.is_file():
                    return None
                if re.fullmatch(
                    r"(?:model(?:-\d{5}-of-\d{5})?\.safetensors|pytorch_model(?:-\d{5}-of-\d{5})?\.bin)",
                    entry.name,
                ):
                    has_weights = True
                digest.update(entry.relative_to(model_path).as_posix().encode() + b"\0")
                with entry.open("rb") as handle:
                    digest.update(hashlib.file_digest(handle, "sha256").digest())
    except (OSError, UnicodeError):
        return None
    if not has_weights:
        return None
    return {"method": "local_huggingface_tree_v1", "sha256": digest.hexdigest()}


def make_query_sets(raw_query_sets: list[str] | None) -> list[list[str]]:
    if not raw_query_sets:
        return DEFAULT_VISUALIZER_QUERY_SETS

    query_sets: list[list[str]] = []
    for raw_query_set in raw_query_sets:
        queries = [part.strip() for part in raw_query_set.split("||") if part.strip()]
        if queries:
            query_sets.append(queries)
    return query_sets


def make_path_settings(args: argparse.Namespace) -> PathSettings:
    from backend.configs.paths import PathSettings

    parsed_root = (
        args.output_dir if args.comparison_setup else None
    ) or DEFAULT_RUN_ROOT
    return PathSettings(
        raw_data_dir=args.raw_data_dir,
        parsed_pdfs_dir=args.parsed_pdfs_dir or parsed_root / "parsed_pdfs",
        parsed_images_dir=args.parsed_images_dir or parsed_root / "parsed_images",
        parsed_texts_dir=args.parsed_texts_dir or parsed_root / "parsed_texts",
        local_storage_dir=args.storage_dir,
    )


def make_search_settings(args: argparse.Namespace) -> KnowledgeGraphSearchSettings:
    from backend.configs.search import KnowledgeGraphSearchSettings

    if args.analyst_reranker_mode == "config":
        return KnowledgeGraphSearchSettings()
    return KnowledgeGraphSearchSettings(
        analyst_reranker_mode=args.analyst_reranker_mode
    )


PREPARED_SETUP_V2 = "evaluation-prepared-retrieval-setup-v2"
PREPARED_ENCODER_OPTIONS = {
    "device": "cpu",
    "trust_remote_code": True,
    "embed_batch_size": 5,
    "local_files_only": True,
}


def load_indexer(
    args: argparse.Namespace, *, verified_encoder=False
) -> tuple[KnowledgeGraphIndexer, Path]:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    from backend.configs.storage import LocalStorageSettings, StorageSettings
    from backend.knowledge_graph.indexer import KnowledgeGraphIndexer
    from backend.knowledge_graph.storage import KnowledgeGraphStorage

    storage_dir = args.storage_dir.expanduser().resolve()
    if not storage_dir.exists():
        raise FileNotFoundError(f"Storage directory does not exist: {storage_dir}")

    embedder_path = resolve_embedder_path(args.embedder_model_path)
    if not embedder_path.exists():
        raise FileNotFoundError(
            f"Local embedder path does not exist: {embedder_path}. "
            "Pass --embedder-model-path or set EMBEDDER_MODEL_PATH."
        )

    args.storage_dir = storage_dir
    path_settings = make_path_settings(args)
    local_storage = LocalStorageSettings(storage_path=path_settings.local_storage_dir)
    storage_settings = StorageSettings(
        document_storage=local_storage,
        index_storage=local_storage,
        vector_storage=local_storage,
        property_graph_storage=local_storage,
    )
    embedder_options = dict(PREPARED_ENCODER_OPTIONS)
    if not verified_encoder:
        embedder_options.pop("device")
    if args.analyst_variant == "source_vector_only":
        embedder = HuggingFaceEmbedding(str(embedder_path), **embedder_options)
        from llama_index.core.storage.docstore import SimpleDocumentStore
        from llama_index.core.vector_stores import SimpleVectorStore

        for name in ("docstore.json", "default__vector_store.json"):
            if not (storage_dir / name).is_file():
                raise FileNotFoundError(f"Source-only storage missing {name}")
        storage = SimpleNamespace(
            docstore=SimpleDocumentStore.from_persist_dir(persist_dir=str(storage_dir)),
            vector_store=SimpleVectorStore.from_persist_dir(
                persist_dir=str(storage_dir)
            ),
        )
        return SimpleNamespace(
            index=None,
            storage_context=storage,
            embedder=embedder,
            kg_search_settings=make_search_settings(args),
        ), embedder_path
    kg_storage = KnowledgeGraphStorage(path_settings, storage_settings)
    embedder = HuggingFaceEmbedding(str(embedder_path), **embedder_options)
    indexer = KnowledgeGraphIndexer(
        kg_storage.storage_context,
        path_settings,
        storage_settings.document_storage.storage_type,
        make_search_settings(args),
        embedder,
        None,
    )
    indexer.load_index()
    return indexer, embedder_path


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def load_storage_reference_data(storage_dir: Path) -> dict[str, Any]:
    storage_dir = storage_dir.expanduser().resolve()
    source_metadata_by_id = load_source_metadata_by_id(storage_dir / "docstore.json")
    source_status_by_id = load_source_status_by_id(storage_dir)
    return {
        "source_metadata_by_id": source_metadata_by_id,
        "source_status_by_id": source_status_by_id,
        "embedded_source_ids": load_embedded_source_ids(
            storage_dir / "default__vector_store.json"
        ),
        "graph_triplets": load_graph_triplets(
            storage_dir / "property_graph_store.json"
        ),
    }


def declared_retrieval_setup(
    path, storage_dir, snapshot, embedder, settings, cases, contract_sha256
):
    """Verify selected snapshot and encoder identities outside the retrieval timer."""
    setup = json.loads(path.read_bytes())
    keys = {"plan_sha256", "environment", "corpus", "index_generation"}
    if any(
        not isinstance(setup.get(key), str)
        or len(setup[key]) != 64
        or any(char not in "0123456789abcdef" for char in setup[key])
        for key in keys
    ):
        raise ValueError("comparison setup requires reviewed SHA-256 identities")
    name = setup.get("index_manifest")
    snapshot_digests = {
        item.rpartition("@sha256:")[0]: item.rpartition("@sha256:")[2]
        for item in (snapshot or "").split("; ")
        if "@sha256:" in item
    }
    if not isinstance(name, str) or name not in snapshot_digests or not embedder:
        raise ValueError("declared index manifest or query embedder is unverified")
    payload = (storage_dir / name).read_bytes()
    index = json.loads(payload)
    if (
        hashlib.sha256(payload).hexdigest() != snapshot_digests[name]
        or index.get("embedder_identity") != embedder
        or index.get("corpus_sha256") != setup["corpus"]
        or index.get("index_generation_sha256") != setup["index_generation"]
    ):
        raise ValueError(
            "declared index does not verify query encoder, corpus, and generation"
        )
    if setup.get("cache_state") not in {"cold", "warm"}:
        raise ValueError("declared retrieval comparison needs an observed cache state")
    case_contracts = []
    for case in sorted(cases, key=lambda item: (item.mode, item.id)):
        contract = asdict(case)
        # Ranked relevance annotations belong to the selected snapshot.
        del contract["context_relevance"]
        case_contracts.append(contract)
    label_review = setup.get("label_review") or {}
    verified_snapshots = sorted(snapshot_digests.values())
    return {
        "comparison_plan_sha256": setup["plan_sha256"],
        "comparison_controls": {
            key: setup[key]
            for key in ("environment", "corpus", "index_generation", "cache_state")
        }
        | {
            "case_set": content_sha256(case_contracts),
            "settings": content_sha256(settings),
            "index_embedder_sha256": embedder["sha256"],
            "verified_storage_manifest_sha256": verified_snapshots,
            "offered_concurrency": 1,
            "timing_boundary": "prepared_retrieval_call",
            "label_snapshot_verified": (
                label_review.get("status") == "reviewed"
                and label_review.get("benchmark_sha256") == contract_sha256
                and label_review.get("storage_manifest_sha256") == verified_snapshots
            ),
        },
    }


def _file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepared_snapshot_assets(storage_dir):
    """Identify persisted storage bytes and the reference sidecars this runner reads."""
    storage_dir = storage_dir.expanduser().resolve()
    snapshot = storage_snapshot_identity(storage_dir)
    if not snapshot or any(
        not (storage_dir / name).is_file()
        for name in ("docstore.json", "default__vector_store.json")
    ):
        raise ValueError("prepared snapshot bytes are unavailable")
    postprocess = resolve_postprocess_dir(storage_dir)
    sidecars = (
        {}
        if postprocess is None
        else {
            name: _file_sha256(postprocess / name)
            for name in (
                "llm_concept_registry.jsonl",
                "llm_graph_projection_preview.jsonl",
                "llm_postprocess_decisions.jsonl",
            )
            if (postprocess / name).is_file()
        }
    )
    return {
        "manifest_sha256": sorted(
            item.rpartition("@sha256:")[2] for item in snapshot.split("; ")
        ),
        "assets_sha256": content_sha256(
            {
                "storage": {
                    path.name: _file_sha256(path) for path in storage_dir.glob("*.json")
                },
                "sidecars": sidecars,
            }
        ),
        "index_build_attestation": "unavailable",
    }


def prepared_workflow_identity(archive_path):
    """Bind the selected code and lock to the archive from which the runner executes."""
    runtime_files = [
        path.relative_to(ROOT_DIR)
        for folder in ("configs", "knowledge_graph", "utils", "workflows")
        for path in (ROOT_DIR / "backend" / folder).rglob("*.py")
    ] + [
        Path("backend/evaluation/retrieval_benchmark.py"),
        Path("scripts/evaluate_retrieval_pipeline.py"),
    ]
    with tarfile.open(archive_path) as archive:
        digests = {}
        for path in [*runtime_files, Path("uv.lock")]:
            member = archive.getmember(path.as_posix())
            if not member.isfile():
                raise ValueError("prepared source archive member is not a file")
            with archive.extractfile(member) as file:
                archived = hashlib.file_digest(file, "sha256").hexdigest()
            if archived != _file_sha256(ROOT_DIR / path):
                raise ValueError("prepared source differs from the archived runtime")
            digests[path.as_posix()] = archived
    return {
        "lock_sha256": digests.pop("uv.lock"),
        "runtime_sha256": content_sha256(digests),
        "source_archive_sha256": _file_sha256(archive_path),
    }


def prepared_comparison_setup(
    setup, args, indexer, snapshot, embedder, cases, contract
):
    """Verify same-snapshot retrieval controls before running any measured case."""
    if setup.get("cache_state") not in {"cold", "warm"}:
        raise ValueError("prepared comparison needs an observed cache state")
    plan = setup.get("plan_sha256")
    if plan is not None and (
        not isinstance(plan, str) or not re.fullmatch(r"[0-9a-f]{64}", plan)
    ):
        raise ValueError("prepared candidate requires a valid plan digest")
    if (
        not embedder
        or setup.get("snapshot_assets") != snapshot
        or setup.get("embedder") != embedder | {"parameters": PREPARED_ENCODER_OPTIONS}
    ):
        raise ValueError(
            "prepared comparison cannot verify the snapshot or query encoder"
        )
    workflow = prepared_workflow_identity(Path(setup["source_archive"]).expanduser())
    environment = content_sha256(
        {
            "python": sys.version,
            "machine": platform.machine(),
            "dependencies": sorted(
                (item.metadata["Name"], item.version) for item in distributions()
            ),
        }
    )
    reranker = indexer.kg_search_settings.analyst_reranker_mode
    reranker_settings = summarize_reranker_settings()
    if reranker != "disabled":
        model = local_embedder_identity(
            Path(reranker_settings["model_path"]).expanduser()
        )
        if reranker != "sentence_transformers" or not model:
            raise ValueError("prepared comparison requires a verified local reranker")
        reranker_settings["model_path"] = model
    retrieval = {
        "sha256": content_sha256(
            [indexer.kg_search_settings.model_dump(mode="json"), reranker_settings]
        ),
        "analyst_variant": resolve_benchmark_variant(args, indexer, "analyst"),
        "visualizer_variant": resolve_benchmark_variant(args, indexer, "visualizer"),
        "reranker": reranker,
    }
    full = [[case.mode, case.id] for case in load_benchmark_cases(args.benchmark_file)]
    selected = [[case.mode, case.id] for case in cases]
    if not selected or (not plan and selected != full):
        raise ValueError("prepared comparison baseline requires the full benchmark")
    label_binding = {
        "status": "reviewed",
        "benchmark_sha256": contract,
        "storage_manifest_sha256": snapshot["manifest_sha256"],
        "assets_sha256": snapshot["assets_sha256"],
    }
    verified_labels = setup.get("label_review") == label_binding
    return {
        "comparison_plan_sha256": plan,
        "baseline_controls": {
            "workflow_code": workflow,
            "retrieval_configuration": retrieval,
            "embedder": setup["embedder"],
            "snapshot_assets": snapshot,
            "capture_contract": content_sha256(
                ["prepared_retrieval_call", "retrieval-benchmark-v1"]
            ),
        },
        "comparison_controls": {
            "environment": environment,
            "case_set": content_sha256(selected),
            "cache_state": setup["cache_state"],
            "offered_concurrency": 1,
            "timing_boundary": "prepared_retrieval_call",
            "verified_storage_manifest_sha256": snapshot["manifest_sha256"],
            "label_snapshot_verified": verified_labels,
        },
        "full_prepared_cases": full,
        "planned_prepared_cases": selected,
        "snapshot_label_binding": label_binding if verified_labels else None,
    }


def load_source_metadata_by_id(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    source_metadata_by_id: dict[str, dict[str, Any]] = {}
    for node_id, record in (data.get("docstore/data") or {}).items():
        node_data = record.get("__data__", {}) if isinstance(record, dict) else {}
        metadata = node_data.get("metadata") or {}
        if not isinstance(metadata, dict):
            continue
        if metadata.get("docstore_node_kind") == "postprocessed_embedding_passage":
            continue
        source_id = str(metadata.get("chunk_id") or node_data.get("id_") or node_id)
        if source_id.startswith("chunk_"):
            source_metadata_by_id[source_id] = metadata
    return source_metadata_by_id


def load_source_status_by_id(storage_dir: Path) -> dict[str, dict[str, Any]]:
    postprocess_dir = resolve_postprocess_dir(storage_dir)
    if postprocess_dir is None:
        return {}
    statuses: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(postprocess_dir / "llm_postprocess_decisions.jsonl"):
        chunk_id = row.get("chunk_id")
        if not chunk_id:
            continue
        statuses[str(chunk_id)] = {
            "postprocess_action": row.get("action"),
            "postprocess_issue_types": row.get("issue_types") or [],
            "postprocess_warnings": row.get("warnings") or [],
        }
    return statuses


def resolve_postprocess_dir(storage_dir: Path) -> Path | None:
    manifest_path = storage_dir / "postprocessed_graph_storage_manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    postprocess_dir = manifest.get("postprocess_dir")
    if not postprocess_dir:
        return None
    path = Path(str(postprocess_dir))
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path


def load_embedded_source_ids(path: Path) -> set[str] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    embedded_ids: set[str] = set()
    for source_id in data.get("embedding_dict") or {}:
        source_id = str(source_id)
        if source_id.startswith("chunk_") and "::passage_" not in source_id:
            embedded_ids.add(source_id)

    metadata_dict = data.get("metadata_dict") or {}
    if isinstance(metadata_dict, dict):
        for metadata in metadata_dict.values():
            if not isinstance(metadata, dict):
                continue
            parent_id = str(
                metadata.get("parent_chunk_id") or metadata.get("chunk_id") or ""
            )
            if parent_id.startswith("chunk_"):
                embedded_ids.add(parent_id)
    return embedded_ids


def load_graph_triplets(path: Path) -> set[tuple[str, str, str]] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    graph_triplets: set[tuple[str, str, str]] = set()
    for triplet in data.get("triplets") or []:
        if isinstance(triplet, (list, tuple)) and len(triplet) == 3:
            subject_id, predicate, object_id = triplet
            graph_triplets.add((str(subject_id), str(predicate), str(object_id)))
    return graph_triplets


def load_benchmark_inputs(
    args: argparse.Namespace,
) -> tuple[list[Any], EvidenceCatalog]:
    case_ids = set(args.case_id) if args.case_id else None
    cases = load_benchmark_cases(args.benchmark_file, mode=args.mode, case_ids=case_ids)
    catalog = EvidenceCatalog.from_storage_dir(
        args.storage_dir.expanduser().resolve(), root_dir=ROOT_DIR
    )
    return cases, catalog


def validate_benchmark_inputs(
    args: argparse.Namespace,
    output_dir: Path,
    *,
    cases: list[Any] | None = None,
    catalog: EvidenceCatalog | None = None,
) -> tuple[list[Any], EvidenceCatalog, ReferenceValidationReport]:
    loaded_cases, loaded_catalog = (
        load_benchmark_inputs(args)
        if cases is None or catalog is None
        else (cases, catalog)
    )
    storage_reference_data = load_storage_reference_data(args.storage_dir)
    report = validate_benchmark_references(
        loaded_cases, loaded_catalog, **storage_reference_data
    )
    write_json(
        output_dir / "benchmark_reference_report.json",
        report.model_dump(exclude_none=True),
    )
    return loaded_cases, loaded_catalog, report


def summarize_reference_report(report: ReferenceValidationReport) -> str:
    if report.passed:
        return "Benchmark reference validation passed."
    issues = []
    issue_fields = {
        "missing source chunks": report.missing_source_chunk_ids,
        "source chunks without embeddings": report.source_chunk_ids_not_embedded,
        "disabled source chunks": report.disabled_source_chunk_ids,
        "quarantined source chunks": report.quarantined_source_chunk_ids,
        "missing concepts": report.missing_concept_ids,
        "missing relations": report.missing_relation_ids,
        "relations missing graph triplets": report.relation_ids_missing_graph_triplet,
    }
    for label, values in issue_fields.items():
        if values:
            issues.append(f"{label}: {len(values)}")
    return "Benchmark reference validation failed: " + ", ".join(issues)


def summarize_search_settings(settings: Any) -> dict[str, Any]:
    payload = (
        settings.model_dump(mode="json")
        if hasattr(settings, "model_dump")
        else dict(settings)
    )
    selected_fields = [
        "analyst_retrieval_mode",
        "visualizer_retrieval_mode",
        "analyst_source_candidate_k",
        "analyst_source_final_k",
        "analyst_source_min_relative_score",
        "analyst_source_min_raw_margin",
        "analyst_source_min_keep",
        "analyst_source_max_per_path",
        "analyst_source_exact_topic_boost",
        "analyst_source_fill_min_score",
        "analyst_source_fill_min_relative_score",
        "analyst_relation_final_k",
        "analyst_relation_min_relative_score",
        "analyst_relation_min_raw_margin",
        "analyst_relation_seed_extra_k",
        "analyst_relation_seed_min_score",
        "analyst_context_max_chars",
        "analyst_graph_depth",
        "analyst_graph_relation_limit",
        "analyst_reranker_mode",
        "analyst_source_rerank_candidate_k",
        "analyst_source_rerank_max_chars",
        "analyst_relation_reranker_enabled",
        "analyst_relation_rerank_candidate_k",
        "analyst_relation_rerank_max_chars",
        "analyst_relation_require_source_evidence",
        "visualizer_anchor_top_k",
        "visualizer_anchor_min_score",
        "visualizer_source_candidate_k",
        "visualizer_concept_candidate_k",
        "visualizer_max_nodes",
        "visualizer_max_edges",
        "visualizer_min_nodes",
        "visualizer_max_edges_per_node",
        "visualizer_graph_depth",
        "visualizer_allow_synthetic_edges",
        "visualizer_synthetic_edge_limit",
        "visualizer_anchor_source_filter",
        "visualizer_include_isolated_nodes",
        "visualizer_synthetic_edge_label",
        "visualizer_show_chunks",
        "visualizer_denied_relation_labels",
    ]
    return {field: payload.get(field) for field in selected_fields if field in payload}


def summarize_reranker_settings() -> dict[str, Any]:
    from backend.configs.models import RerankerSettings

    settings = RerankerSettings()
    payload = settings.model_dump(mode="json")
    model_path = Path(str(payload.get("model_path", ""))).expanduser()
    payload["model_path_exists"] = model_path.exists()
    return payload


def safe_slug(text: str, max_len: int = 80) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    slug = re.sub(r"_+", "_", slug).strip("._-")
    return (slug or "query")[:max_len]


def count_marker_lines(output: str, marker: str) -> int:
    return sum(1 for line in output.splitlines() if line.startswith(marker))


def summarize_analyst_output(query: str, output: str, pipeline: str) -> dict[str, Any]:
    return {
        "pipeline": pipeline,
        "query": query,
        "chars": len(output),
        "source_count": count_marker_lines(output, "[SOURCE]"),
        "source_path_count": count_marker_lines(output, "[SOURCE PATH]"),
        "relation_count": count_marker_lines(output, "[RELATION]"),
        "has_no_results_sentinel": output.strip() == "No relevant information found.",
        "contains_mentions_relation": "-> MENTIONS ->" in output,
        "output": output,
    }


def run_analyst(
    indexer: KnowledgeGraphIndexer,
    queries: list[str],
    output_dir: Path,
    *,
    include_legacy: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    blocks: list[str] = []

    from backend.workflows.agents.analyst_retrieval import AnalystRetrievalPipeline
    from backend.workflows.agents.tools import search_knowledge_base

    current_tool = search_knowledge_base(
        analyst_pipeline=AnalystRetrievalPipeline(indexer)
    )
    analyst_runs: list[tuple[str, Any]] = [("current", current_tool)]

    if include_legacy:
        legacy_retriever = indexer.get_retriever(
            indexer.kg_search_settings.retriever_params
        )
        analyst_runs.append(
            ("legacy_vector_context", search_knowledge_base(legacy_retriever, None))
        )

    splitter = "\n" + "-" * 99 + "\n"
    for pipeline_name, tool in analyst_runs:
        for idx, query in enumerate(queries, start=1):
            output = tool.invoke({"queries": [query]})
            rows.append(summarize_analyst_output(query, output, pipeline_name))
            blocks.append(
                f"{pipeline_name.upper()} {idx} EXAMPLE RESULTS:{splitter}{output}{splitter}"
            )

    (output_dir / "analyst_results.txt").write_text("\n".join(blocks), encoding="utf-8")
    write_jsonl(output_dir / "analyst_results.jsonl", rows)
    return rows


def graph_metrics(
    nodes: list[str], triplets: list[tuple[str, str, str]]
) -> dict[str, Any]:
    node_set = set(nodes)
    degree: dict[str, int] = dict.fromkeys(nodes, 0)
    adjacency: dict[str, set[str]] = {node: set() for node in nodes}
    dangling_edges = 0
    generic_edges = 0
    relation_counts = Counter()

    for subject, predicate, object_ in triplets:
        relation_counts[predicate] += 1
        if predicate == "RELATED_TO":
            generic_edges += 1
        if subject not in node_set or object_ not in node_set:
            dangling_edges += 1
            continue
        degree[subject] += 1
        degree[object_] += 1
        adjacency[subject].add(object_)
        adjacency[object_].add(subject)

    visited: set[str] = set()
    component_sizes: list[int] = []
    for node in nodes:
        if node in visited:
            continue
        queue: deque[str] = deque([node])
        visited.add(node)
        size = 0
        while queue:
            current = queue.popleft()
            size += 1
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        component_sizes.append(size)

    isolated_nodes = [node for node, count in degree.items() if count == 0]
    return {
        "node_count": len(nodes),
        "edge_count": len(triplets),
        "dangling_edge_count": dangling_edges,
        "generic_edge_count": generic_edges,
        "isolated_node_count": len(isolated_nodes),
        "isolated_nodes": isolated_nodes,
        "component_count": len(component_sizes),
        "component_sizes": sorted(component_sizes, reverse=True),
        "max_degree": max(degree.values(), default=0),
        "degree_by_node": degree,
        "relation_count_by_label": dict(sorted(relation_counts.items())),
    }


def describe_graph_nodes(
    indexer: KnowledgeGraphIndexer,
    nodes: list[str],
    triplets: list[tuple[str, str, str]],
    metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    degree_by_node = metrics.get("degree_by_node", {})
    try:
        graph = indexer.generate_nx_graph_from(nodes, triplets)
    except Exception as exc:
        return [
            {
                "id": node,
                "label": node,
                "hover": node,
                "degree": degree_by_node.get(node, 0),
                "error": repr(exc),
            }
            for node in nodes
        ]

    details: list[dict[str, Any]] = []
    for node in nodes:
        data = graph.nodes[node] if node in graph.nodes else {}
        details.append(
            {
                "id": node,
                "label": data.get("text", node),
                "hover": data.get("hover", data.get("text", node)),
                "degree": degree_by_node.get(node, 0),
            }
        )
    return details


def render_visualization(
    indexer: KnowledgeGraphIndexer,
    nodes: list[str],
    triplets: list[tuple[str, str, str]],
    queries: list[str],
    graph_dir: Path,
    *,
    pipeline_name: str,
    render_html: bool,
    render_png: bool,
    show: bool,
) -> dict[str, str]:
    from backend.configs.constants import TITLE_MAX_LENGTH

    if not nodes and not triplets:
        return {}

    title = " & ".join(queries)
    title = (
        (title[:TITLE_MAX_LENGTH] + "...") if len(title) > TITLE_MAX_LENGTH else title
    )
    figure = indexer.get_graph_visualization(nodes, triplets, title=title.title())
    output_paths: dict[str, str] = {}
    basename = f"{pipeline_name}_{safe_slug('_'.join(queries))}"

    if render_html:
        html_path = graph_dir / f"{basename}.html"
        figure.write_html(str(html_path))
        output_paths["html"] = str(html_path)

    if render_png:
        png_path = graph_dir / f"{basename}.png"
        try:
            figure.write_image(str(png_path))
            output_paths["png"] = str(png_path)
        except Exception as exc:
            output_paths["png_error"] = repr(exc)

    if show:
        figure.show()

    return output_paths


def run_visualizer(
    indexer: KnowledgeGraphIndexer,
    query_sets: list[list[str]],
    output_dir: Path,
    *,
    include_legacy: bool,
    render_html: bool,
    render_png: bool,
    show: bool,
) -> list[dict[str, Any]]:
    graph_dir = output_dir / "visualizer_graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    from backend.workflows.agents.tools import get_subgraphs_to_visualize
    from backend.workflows.agents.visualizer_retrieval import (
        VisualizerRetrievalPipeline,
    )

    current_tool = get_subgraphs_to_visualize(
        visualizer_pipeline=VisualizerRetrievalPipeline(indexer)
    )
    visualizer_runs: list[tuple[str, Any]] = [("current", current_tool)]

    if include_legacy:
        legacy_retriever = indexer.get_retriever(
            indexer.kg_search_settings.visualizer_retriever_params
        )
        visualizer_runs.append(
            ("legacy_vector_context", get_subgraphs_to_visualize(legacy_retriever))
        )

    for pipeline_name, tool in visualizer_runs:
        for queries in query_sets:
            nodes, triplets, returned_queries = tool.invoke({"queries": queries})
            metrics = graph_metrics(nodes, triplets)
            node_details = describe_graph_nodes(indexer, nodes, triplets, metrics)
            render_paths = render_visualization(
                indexer,
                nodes,
                triplets,
                returned_queries,
                graph_dir,
                pipeline_name=pipeline_name,
                render_html=render_html,
                render_png=render_png,
                show=show,
            )
            rows.append(
                {
                    "pipeline": pipeline_name,
                    "queries": queries,
                    "returned_queries": returned_queries,
                    "nodes": nodes,
                    "node_details": node_details,
                    "triplets": triplets,
                    "metrics": metrics,
                    "render_paths": render_paths,
                }
            )

    write_json(output_dir / "visualizer_results.json", rows)
    return rows


def merge_actual_evidence(items: list[ActualEvidence]) -> ActualEvidence:
    source_ids: list[str] = []
    source_paths: list[str] = []
    source_paths_by_id: dict[str, list[str]] = {}
    source_excerpts: dict[str, str] = {}
    concept_ids: list[str] = []
    concept_labels: list[str] = []
    relation_ids: list[str] = []
    relations = []
    graph_metrics: dict[str, Any] = {}

    for item in items:
        source_ids.extend(item.source_chunk_ids_ranked)
        source_paths.extend(item.source_paths)
        source_paths_by_id.update(item.source_paths_by_id)
        source_excerpts.update(item.source_excerpts)
        concept_ids.extend(item.concept_ids)
        concept_labels.extend(item.concept_labels)
        relation_ids.extend(item.relation_ids)
        relations.extend(item.relations)
        graph_metrics.update(item.graph_metrics)

    return ActualEvidence(
        source_chunk_ids_ranked=list(dict.fromkeys(source_ids)),
        source_paths=list(dict.fromkeys(source_paths)),
        source_paths_by_id=source_paths_by_id,
        source_excerpts=source_excerpts,
        concept_ids=list(dict.fromkeys(concept_ids)),
        concept_labels=list(dict.fromkeys(concept_labels)),
        relation_ids=list(dict.fromkeys(relation_ids)),
        relations=relations,
        graph_metrics=graph_metrics,
    )


def resolve_benchmark_variant(
    args: argparse.Namespace, indexer: KnowledgeGraphIndexer, mode: str
) -> str:
    requested = getattr(args, f"{mode}_variant")
    if requested != "config":
        return requested
    return str(getattr(indexer.kg_search_settings, f"{mode}_retrieval_mode"))


def retrieve_legacy_query_evidence(
    retriever: Any, queries: list[str], *, analyst: bool
) -> list[Any]:
    """Runs the production legacy retrieval boundary and retain structured evidence."""
    from backend.configs.constants import MIN_RELEVANCE_SCORE
    from backend.workflows.agents.retrieval_evidence import (
        QueryEvidenceResult,
        evidence_from_retrieved_node,
    )

    query_results: list[QueryEvidenceResult] = []
    for query in queries:
        nodes = retriever.retrieve(query)
        if analyst:
            nodes = [
                node
                for node in nodes[:10]
                if getattr(node, "score", None) is None
                or node.score >= MIN_RELEVANCE_SCORE
            ]
        evidence_items = []
        for rank, node in enumerate(nodes, start=1):
            evidence_items.extend(
                evidence_from_retrieved_node(node, query=query, rank=rank)
            )
        query_results.append(QueryEvidenceResult(query=query, items=evidence_items))
    return query_results


def run_benchmark(
    indexer: KnowledgeGraphIndexer,
    args: argparse.Namespace,
    output_dir: Path,
    *,
    embedder_path: Path,
    cases: list[Any] | None = None,
    catalog: EvidenceCatalog | None = None,
    reference_report: ReferenceValidationReport | None = None,
    observed_storage_snapshot: str | None = None,
) -> tuple[list[CaseResult], dict[str, Any]]:
    from backend.workflows.agents.analyst_retrieval import AnalystRetrievalPipeline
    from backend.workflows.agents.retrieval_evidence import (
        format_visualization_results,
    )
    from backend.workflows.agents.visualizer_retrieval import (
        VisualizerRetrievalPipeline,
    )

    if cases is None or catalog is None:
        cases, catalog = load_benchmark_inputs(args)

    case_modes = {case.mode for case in cases}
    analyst_variant = (
        resolve_benchmark_variant(args, indexer, "analyst")
        if "analyst" in case_modes
        else "not_run"
    )
    visualizer_variant = (
        resolve_benchmark_variant(args, indexer, "visualizer")
        if "visualizer" in case_modes
        else "not_run"
    )
    analyst_pipeline = (
        AnalystRetrievalPipeline(
            indexer, source_only=analyst_variant == "source_vector_only"
        )
        if analyst_variant in {"optimized", "source_vector_only"}
        and "analyst" in case_modes
        else None
    )
    visualizer_pipeline = (
        VisualizerRetrievalPipeline(indexer)
        if visualizer_variant == "optimized" and "visualizer" in case_modes
        else None
    )
    analyst_retriever = (
        indexer.get_retriever(indexer.kg_search_settings.retriever_params)
        if analyst_variant == "legacy_vector_context" and "analyst" in case_modes
        else None
    )
    legacy_source_access = None
    if analyst_retriever is not None:
        from backend.workflows.agents.retrieval_access import RetrievalStoreAccess

        legacy_source_access = RetrievalStoreAccess(indexer)
    visualizer_retriever = (
        indexer.get_retriever(indexer.kg_search_settings.visualizer_retriever_params)
        if visualizer_variant == "legacy_vector_context" and "visualizer" in case_modes
        else None
    )

    results: list[CaseResult] = []
    actual_rows: list[dict[str, Any]] = []

    for case in cases:
        variant = analyst_variant if case.mode == "analyst" else visualizer_variant
        observation = {
            "retrieval_seconds": None,
            "timing_boundary": "retrieval calls only; excludes initialization, evidence normalization and scoring",
            "candidate_count": None,
            "final_count": None,
            "context_count": None,
            "context_count_reason": "benchmark does not render the final context",
            "normalized_source_count": None,
            "embedding_operations": None,
            "reranking_operations": None,
            "reranking_failures": None,
            "requested_reranker_mode": args.analyst_reranker_mode
            if case.mode == "analyst"
            else None,
            "effective_reranker_mode": None,
            "peak_memory_bytes": None,
        }
        try:
            if case.mode == "analyst":
                if analyst_pipeline is not None:
                    analyst_pipeline.start_observation()
                    start = time.perf_counter()
                    try:
                        raw_results = [
                            analyst_pipeline._search_one(query)
                            for query in case.queries
                        ]
                    finally:
                        observation["retrieval_seconds"] = time.perf_counter() - start
                        observation.update(analyst_pipeline.finish_observation())
                    observation["requested_reranker_mode"] = args.analyst_reranker_mode
                    observation["candidate_count"] = sum(
                        item["diagnostics"]["candidate_count"] for item in raw_results
                    )
                    observation["final_count"] = sum(
                        item["diagnostics"]["final_count"] for item in raw_results
                    )
                    observation.update(analyst_pipeline.observe_context(raw_results))
                    observation["context_count_reason"] = None
                    query_actuals = [
                        actual_evidence_from_analyst_result(item, catalog)
                        for item in raw_results
                    ]
                    actual = merge_actual_evidence(query_actuals)
                elif analyst_retriever is not None:
                    start = time.perf_counter()
                    try:
                        query_results = retrieve_legacy_query_evidence(
                            analyst_retriever, case.queries, analyst=True
                        )
                    finally:
                        observation["retrieval_seconds"] = time.perf_counter() - start
                    actual = actual_evidence_from_legacy_results(query_results, catalog)
                    actual = enrich_source_observations(
                        actual,
                        legacy_source_access.docstore_node,
                    )
                else:
                    raise BenchmarkValidationError(
                        f"Unsupported Analyst benchmark variant: {variant}"
                    )
            else:
                if visualizer_pipeline is not None:
                    start = time.perf_counter()
                    try:
                        nodes, triplets, returned_queries = (
                            visualizer_pipeline.visualize(case.queries)
                        )
                    finally:
                        observation["retrieval_seconds"] = time.perf_counter() - start
                elif visualizer_retriever is not None:
                    start = time.perf_counter()
                    try:
                        query_results = retrieve_legacy_query_evidence(
                            visualizer_retriever, case.queries, analyst=False
                        )
                    finally:
                        observation["retrieval_seconds"] = time.perf_counter() - start
                    nodes, triplets, returned_queries = format_visualization_results(
                        query_results
                    )
                else:
                    raise BenchmarkValidationError(
                        f"Unsupported Visualizer benchmark variant: {variant}"
                    )
                metrics = graph_metrics(nodes, triplets)
                node_details = describe_graph_nodes(indexer, nodes, triplets, metrics)
                actual = actual_evidence_from_visualizer_result(
                    nodes=nodes,
                    triplets=triplets,
                    node_details=node_details,
                    metrics=metrics,
                    catalog=catalog,
                )
                actual.graph_metrics["returned_queries"] = returned_queries
        except BenchmarkValidationError:
            raise
        except Exception as exc:
            actual = ActualEvidence(retrieval_error=type(exc).__name__)

        if not actual.retrieval_error:
            observation["normalized_source_count"] = len(actual.source_chunk_ids_ranked)
        if analyst_pipeline is not None and case.mode == "analyst":
            effective = observation["effective_reranker_mode"]
            reason = None
            if actual.retrieval_error:
                reason = "retrieval failed"
            elif effective in {"fallback", "partial", "not_invoked"}:
                reason = f"reranker {effective}"
            elif effective is None:
                reason = "reranker disposition unavailable"
            observation["comparison_measurement_valid"] = reason is None
            observation["comparison_measurement_reason"] = reason
        elif getattr(args, "comparison_setup", None):
            observation["effective_reranker_mode"] = "not_invoked"
            observation["comparison_measurement_valid"] = (
                not actual.retrieval_error
                and observation["retrieval_seconds"] is not None
            )
            observation["comparison_measurement_reason"] = (
                None
                if observation["comparison_measurement_valid"]
                else "retrieval failed or timing unavailable"
            )
        else:
            observation["comparison_measurement_valid"] = None
            observation["comparison_measurement_reason"] = (
                "not observed for this retrieval path"
            )
        result = score_case(
            case,
            actual,
            catalog,
            variant=variant,
            observed_storage_snapshot=observed_storage_snapshot,
        )
        result.observability = observation
        results.append(result)
        actual_rows.append(
            {
                "case_id": case.id,
                "mode": case.mode,
                "variant": variant,
                "queries": case.queries,
                "actual_evidence": actual.compact(),
                "observability": observation,
            }
        )

    summary = summarize_results(results)
    metadata = {
        "storage_dir": str(args.storage_dir),
        "output_dir": str(output_dir),
        "embedder_model_path": str(embedder_path),
        "benchmark_file": str(args.benchmark_file),
        "mode": args.mode,
        "case_ids": args.case_id or [],
        "analyst_variant": analyst_variant,
        "visualizer_variant": visualizer_variant,
        "requested_analyst_reranker_mode": args.analyst_reranker_mode,
        "analyst_reranker_mode": indexer.kg_search_settings.analyst_reranker_mode,
        "effective_search_settings": summarize_search_settings(
            indexer.kg_search_settings
        ),
        "reranker_settings": summarize_reranker_settings(),
        "benchmark_reference_report": reference_report.model_dump(exclude_none=True)
        if reference_report
        else None,
        "summary": summary,
    }

    write_json(output_dir / "summary.json", summary)
    write_jsonl(
        output_dir / "case_results.jsonl",
        [result.model_dump(exclude_none=True) for result in results],
    )
    write_jsonl(output_dir / "actual_evidence.jsonl", actual_rows)
    (output_dir / "summary.md").write_text(
        render_markdown_summary(summary, results), encoding="utf-8"
    )
    return results, metadata


def build_manifest(
    args: argparse.Namespace,
    output_dir: Path,
    embedder_path: Path,
    analyst_queries: list[str],
    visualizer_query_sets: list[list[str]],
    analyst_rows: list[dict[str, Any]],
    visualizer_rows: list[dict[str, Any]],
    *,
    effective_search_settings: dict[str, Any],
    reranker_settings: dict[str, Any],
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "storage_dir": str(args.storage_dir),
        "output_dir": str(output_dir),
        "embedder_model_path": str(embedder_path),
        "mode": args.mode,
        "requested_analyst_reranker_mode": args.analyst_reranker_mode,
        "analyst_reranker_mode": effective_search_settings.get("analyst_reranker_mode"),
        "effective_search_settings": effective_search_settings,
        "reranker_settings": reranker_settings,
        "include_legacy_analyst": args.include_legacy_analyst,
        "include_legacy_visualizer": args.include_legacy_visualizer,
        "render_html": args.render_html,
        "render_png": args.render_png,
        "analyst_queries": analyst_queries,
        "visualizer_query_sets": visualizer_query_sets,
        "analyst_summary": [
            {
                "pipeline": row["pipeline"],
                "query": row["query"],
                "chars": row["chars"],
                "source_count": row["source_count"],
                "relation_count": row["relation_count"],
                "has_no_results_sentinel": row["has_no_results_sentinel"],
                "contains_mentions_relation": row["contains_mentions_relation"],
            }
            for row in analyst_rows
        ],
        "visualizer_summary": [
            {
                "pipeline": row["pipeline"],
                "queries": row["queries"],
                "node_count": row["metrics"]["node_count"],
                "edge_count": row["metrics"]["edge_count"],
                "component_count": row["metrics"]["component_count"],
                "isolated_node_count": row["metrics"]["isolated_node_count"],
                "generic_edge_count": row["metrics"]["generic_edge_count"],
                "dangling_edge_count": row["metrics"]["dangling_edge_count"],
                "render_paths": row["render_paths"],
            }
            for row in visualizer_rows
        ],
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.comparison_setup and (
        args.debug_default_queries or args.validate_references_only
    ):
        print(
            "Comparison setup requires a scored prepared-retrieval run.",
            file=sys.stderr,
        )
        return 2
    output_dir: Path | None = None
    retrieval_inputs = {
        "storage_backend": "local",
        "storage_snapshot": None,
        "benchmark_contract_sha256": None,
        "embedder_identity": None,
    }
    invocation = {
        "benchmark_file": str(args.benchmark_file),
        "mode": args.mode,
        "case_ids": args.case_id or [],
        "analyst_variant": args.analyst_variant,
        "visualizer_variant": args.visualizer_variant,
        "analyst_reranker_mode": args.analyst_reranker_mode,
    }
    try:
        prepared_setup = None
        if args.comparison_setup:
            setup = json.loads(args.comparison_setup.read_bytes())
            if setup.get("schema_version") == PREPARED_SETUP_V2:
                prepared_setup = setup
        if args.validate_references_only and args.output_dir is None:
            output_dir = args.evaluation_root / "validation" / timestamp_id()
            output_dir.mkdir(parents=True, exist_ok=False)
        elif args.output_dir is not None and not (
            args.validate_references_only or args.debug_default_queries
        ):
            try:
                args.output_dir.mkdir(parents=True, exist_ok=False)
            except FileExistsError as exc:
                if args.comparison_setup:
                    raise FileExistsError(
                        f"{args.output_dir}: leave the prepared retrieval output leaf absent"
                    ) from exc
                raise
            output_dir = args.output_dir
        else:
            output_dir = resolve_output_dir(args.output_dir, args.evaluation_root)
        if args.comparison_setup:
            args.output_dir = output_dir
        analyst_queries = args.analyst_query or DEFAULT_ANALYST_QUERIES
        visualizer_query_sets = make_query_sets(args.visualizer_query)

        print(f"Writing outputs to: {output_dir}")
        benchmark_cases: list[Any] | None = None
        benchmark_catalog: EvidenceCatalog | None = None
        reference_report: ReferenceValidationReport | None = None
        prepared_assets = prepared_encoder = None
        if not args.debug_default_queries:
            retrieval_inputs["storage_snapshot"] = storage_snapshot_identity(
                args.storage_dir
            )
            retrieval_inputs["benchmark_contract_sha256"] = hashlib.sha256(
                args.benchmark_file.read_bytes()
            ).hexdigest()
            if prepared_setup is not None:
                prepared_assets = prepared_snapshot_assets(args.storage_dir)
                prepared_encoder = local_embedder_identity(
                    resolve_embedder_path(args.embedder_model_path)
                )
                if (
                    not prepared_encoder
                    or prepared_setup.get("snapshot_assets") != prepared_assets
                    or prepared_setup.get("embedder")
                    != prepared_encoder | {"parameters": PREPARED_ENCODER_OPTIONS}
                ):
                    raise ValueError(
                        "prepared comparison cannot verify the snapshot or query encoder"
                    )
            benchmark_cases, benchmark_catalog, reference_report = (
                validate_benchmark_inputs(args, output_dir)
            )
            print(summarize_reference_report(reference_report))
            print(
                f"- Reference report: {output_dir / 'benchmark_reference_report.json'}"
            )
            if args.validate_references_only:
                return 0 if reference_report.passed else 2
            if (
                not reference_report.passed
                and not args.allow_invalid_benchmark_references
            ):
                raise BenchmarkValidationError(
                    "Benchmark references are invalid. "
                    "Fix the benchmark file or pass --allow-invalid-benchmark-references to continue."
                )

        print(f"Loading local storage from: {args.storage_dir}")
        if prepared_setup is None:
            indexer, embedder_path = load_indexer(args)
        else:
            indexer, embedder_path = load_indexer(args, verified_encoder=True)
        print(f"Using embedder: {embedder_path}")

        if not args.debug_default_queries:
            retrieval_inputs["embedder_identity"] = local_embedder_identity(
                embedder_path
            )
            comparison = {}
            if args.comparison_setup:
                if not reference_report.passed:
                    raise ValueError(
                        "comparison setup requires verified benchmark references"
                    )
                if prepared_setup is None:
                    comparison = declared_retrieval_setup(
                        args.comparison_setup,
                        args.storage_dir,
                        retrieval_inputs["storage_snapshot"],
                        retrieval_inputs["embedder_identity"],
                        summarize_search_settings(indexer.kg_search_settings)
                        | {"reranker_settings": summarize_reranker_settings()},
                        benchmark_cases,
                        retrieval_inputs["benchmark_contract_sha256"],
                    )
                else:
                    if retrieval_inputs["embedder_identity"] != prepared_encoder:
                        raise ValueError("query encoder changed during index loading")
                    comparison = prepared_comparison_setup(
                        prepared_setup,
                        args,
                        indexer,
                        prepared_assets,
                        prepared_encoder,
                        benchmark_cases,
                        retrieval_inputs["benchmark_contract_sha256"],
                    )
            results, metadata = run_benchmark(
                indexer,
                args,
                output_dir,
                embedder_path=embedder_path,
                cases=benchmark_cases,
                catalog=benchmark_catalog,
                reference_report=reference_report,
                observed_storage_snapshot=retrieval_inputs["storage_snapshot"],
            )
            if (
                args.comparison_setup
                and storage_snapshot_identity(args.storage_dir)
                != retrieval_inputs["storage_snapshot"]
            ):
                raise ValueError("selected storage manifests changed during retrieval")
            if args.comparison_setup:
                if prepared_setup is not None and (
                    prepared_snapshot_assets(args.storage_dir) != prepared_assets
                    or local_embedder_identity(embedder_path) != prepared_encoder
                    or _file_sha256(args.benchmark_file)
                    != retrieval_inputs["benchmark_contract_sha256"]
                ):
                    raise ValueError(
                        "prepared asset or benchmark bytes changed during retrieval"
                    )
                comparison["artifact_sha256"] = {
                    name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                    for name in ("case_results.jsonl", "actual_evidence.jsonl")
                }
            summary = metadata["summary"]
            if args.write_relevance_review is not None:
                from backend.workflows.agents.retrieval_access import (
                    RetrievalStoreAccess,
                )

                review_source_access = RetrievalStoreAccess(
                    indexer, include_graph=args.analyst_variant != "source_vector_only"
                )
                args.write_relevance_review.parent.mkdir(parents=True, exist_ok=True)
                args.write_relevance_review.write_text(
                    render_context_relevance_review(
                        benchmark_cases or [],
                        results,
                        observed_storage_snapshot=retrieval_inputs["storage_snapshot"],
                        source_node_lookup=review_source_access.docstore_node,
                    ),
                    encoding="utf-8",
                )
            register_completed_run(
                output_dir,
                run_kind="retrieval",
                invocation=invocation,
                configuration={
                    "storage_dir": str(args.storage_dir),
                    "embedder_model_path": str(embedder_path),
                    "analyst_retrieval_mode": getattr(
                        indexer.kg_search_settings, "analyst_retrieval_mode", None
                    ),
                    "visualizer_retrieval_mode": getattr(
                        indexer.kg_search_settings, "visualizer_retrieval_mode", None
                    ),
                    "benchmark_schema_version": "retrieval-benchmark-v1",
                    "retrieval_inputs": retrieval_inputs,
                },
                metadata={**metadata, **retrieval_inputs, **comparison},
            )
            print("Retrieval benchmark complete.")
            print(f"- Summary: {output_dir / 'summary.md'}")
            print(f"- Case results: {output_dir / 'case_results.jsonl'}")
            print(f"- Actual evidence: {output_dir / 'actual_evidence.jsonl'}")
            print(
                f"- Passed: {summary['passed_count']}/{summary['case_count'] - summary['incomplete_count']} complete cases"
            )
            if summary["incomplete_count"]:
                print(
                    f"- Incomplete (unavailable checks): {summary['incomplete_count']}"
                )
            if summary["failed_count"]:
                print(f"- Failed cases: {', '.join(summary['failed_case_ids'])}")
                return 1 if args.fail_on_threshold else 0
            return 0

        analyst_rows: list[dict[str, Any]] = []
        visualizer_rows: list[dict[str, Any]] = []

        if args.mode in {"both", "analyst"}:
            analyst_rows = run_analyst(
                indexer,
                analyst_queries,
                output_dir,
                include_legacy=args.include_legacy_analyst,
            )

        if args.mode in {"both", "visualizer"}:
            visualizer_rows = run_visualizer(
                indexer,
                visualizer_query_sets,
                output_dir,
                include_legacy=args.include_legacy_visualizer,
                render_html=args.render_html,
                render_png=args.render_png,
                show=args.show,
            )

        manifest = build_manifest(
            args,
            output_dir,
            embedder_path,
            analyst_queries,
            visualizer_query_sets,
            analyst_rows,
            visualizer_rows,
            effective_search_settings=summarize_search_settings(
                indexer.kg_search_settings
            ),
            reranker_settings=summarize_reranker_settings(),
        )
        write_json(output_dir / "manifest.json", manifest)

        print("Retrieval debug run complete.")
        print(f"- Manifest: {output_dir / 'manifest.json'}")
        if analyst_rows:
            print(f"- Analyst text: {output_dir / 'analyst_results.txt'}")
            print(f"- Analyst JSONL: {output_dir / 'analyst_results.jsonl'}")
        if visualizer_rows:
            print(f"- Visualizer JSON: {output_dir / 'visualizer_results.json'}")
            if args.render_html or args.render_png:
                print(f"- Visualizer graphs: {output_dir / 'visualizer_graphs'}")
        return 0
    except (BenchmarkValidationError, OSError, RuntimeError) as exc:
        if (
            output_dir is not None
            and not args.validate_references_only
            and not args.debug_default_queries
        ):
            register_failed_run(
                output_dir,
                run_kind="retrieval",
                invocation=invocation,
                error=f"{type(exc).__name__}: {exc}",
                configuration={"retrieval_inputs": retrieval_inputs},
                metadata=retrieval_inputs,
            )
        print(f"Retrieval evaluation setup failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
