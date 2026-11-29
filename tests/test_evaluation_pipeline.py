"""End-to-end offline examples for the ordinary evaluation commands."""

import hashlib
import json
from unittest.mock import Mock

import pytest
from synthetic_analyst import FakeTextNode, FakeVectorStore, make_indexer, make_metadata
from synthetic_retrieval_case import make_case_payload
from synthetic_runtime import make_scenario, root_run

from scripts import evaluate_retrieval_pipeline as retrieval
from scripts.build_evaluation_report import main as report
from scripts.evaluate import main as evaluate


def test_offline_replay_and_report(tmp_path, monkeypatch):
    from backend.workflows.agents.factory import AgentsFactory
    from scripts import evaluate_runtime_workflow as runtime

    scenarios, trace = (tmp_path / name for name in ("scenarios.json", "trace.json"))
    scenarios.write_text(json.dumps([make_scenario().model_dump(mode="json")]))
    trace.write_text(json.dumps(root_run()))
    run = tmp_path / "replay"
    forbidden = Mock(side_effect=AssertionError("unexpected dispatch"))
    monkeypatch.setattr(runtime, "run_controlled_live_scenario", forbidden)
    monkeypatch.setattr(runtime, "evaluate_with_openevals_judge", forbidden)
    monkeypatch.setattr(AgentsFactory, "get_llm_by_role", forbidden)
    assert (
        evaluate(
            [
                "offline",
                "--scenarios",
                str(scenarios),
                "--trace-export",
                str(trace),
                "--output-dir",
                str(run),
            ]
        )
        == 0
    )

    manifest = json.loads((run / "manifest.json").read_text())
    case = json.loads((run / "case_results.jsonl").read_text())
    assert manifest["status"] == "completed"
    assert (
        manifest["scenario_contract_sha256"]
        == hashlib.sha256(scenarios.read_bytes()).hexdigest()
    )
    assert manifest["provider_calls_made_by_offline_scoring"] == 0
    assert case["passed"] is True
    monkeypatch.setattr(runtime, "score_runtime_record", forbidden)
    for _ in range(2):
        assert report([str(run), "--output-dir", str(tmp_path / "report")]) == 0
    saved = json.loads((tmp_path / "report" / "comparison.json").read_text())
    assert saved["runs"][0]["counts"]["passed"] == 1
    assert (
        saved["runs"][0]["rows"][0]["metrics"]["worker_steps"]["value"]
        == case["metrics"]["worker_steps"]
    )
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    ("snapshot_state", "embedder_state"),
    [
        ("matching", "matching"),
        ("mismatching", "matching"),
        ("missing", "matching"),
        ("matching", "different"),
        ("matching", "unavailable"),
    ],
)
def test_prepared_retrieval_and_comparison(
    tmp_path, monkeypatch, snapshot_state, embedder_state
):
    storage = tmp_path / "alternate-store"
    storage.mkdir()
    snapshot = storage / "fixture_manifest.json"
    reviewed_bytes = b'{"fixture_generation":1}\n'
    reviewed_identity = (
        f"{snapshot.name}@sha256:{hashlib.sha256(reviewed_bytes).hexdigest()}"
    )
    if snapshot_state != "missing":
        snapshot.write_bytes(
            reviewed_bytes
            if snapshot_state == "matching"
            else b'{"fixture_generation":2}\n'
        )
    contract = tmp_path / "benchmark.jsonl"
    contract.write_text(
        json.dumps(
            make_case_payload(
                id="report_fixture",
                queries=["Adam"],
                expected_evidence={
                    "source_chunk_ids": {"required_all": ["chunk_good"]},
                    "required_answer_points": ["adaptive moments"],
                },
                forbidden_evidence={},
                thresholds={"evidence_chunk_recall": 1.0},
                context_relevance={
                    "review_status": "reviewed",
                    "storage_snapshot": reviewed_identity,
                    "labels": {"chunk_good": "relevant", "chunk_other": "irrelevant"},
                    "answer_point_evidence": {"adaptive moments": ["chunk_good"]},
                },
            )
        )
        + "\n"
    )
    docs = {
        "chunk_good": FakeTextNode(
            "chunk_good", "Adam uses adaptive moments.", make_metadata()
        ),
        "chunk_other": FakeTextNode(
            "chunk_other", "Unrelated topic.", make_metadata(chunk_id="chunk_other")
        ),
    }

    left_model, right_model = (
        tmp_path / name for name in ("left-embedder", "right-embedder")
    )
    for model in (left_model, right_model):
        model.mkdir()
        (model / "config.json").write_text("{}")
        if model == left_model or embedder_state != "unavailable":
            weights = (
                b"different weights"
                if model == right_model and embedder_state == "different"
                else b"fixture weights"
            )
            (model / "model.safetensors").write_bytes(weights)

    def fixture_indexer(args):
        assert args.storage_dir == storage
        ids = ["chunk_good"] if args.analyst_variant == "optimized" else ["chunk_other"]
        return make_indexer(
            FakeVectorStore(ids), docs
        ), args.embedder_model_path.resolve()

    monkeypatch.setattr(retrieval, "load_indexer", fixture_indexer)
    left, right = tmp_path / "left", tmp_path / "right"
    manifests = []
    for destination, variant, score, model in (
        (left, "source_vector_only", 0, left_model),
        (right, "optimized", 0.1, right_model),
    ):
        assert evaluate(
            [
                "retrieval",
                "--benchmark-file",
                str(contract),
                "--storage-dir",
                str(storage),
                "--embedder-model-path",
                str(model),
                "--mode",
                "analyst",
                "--analyst-variant",
                variant,
                "--analyst-reranker-mode",
                "disabled",
                "--output-dir",
                str(destination),
            ]
        ) == (0 if score > 0 else 1)
        manifest = json.loads((destination / "manifest.json").read_text())
        manifests.append(manifest)
        row = json.loads((destination / "case_results.jsonl").read_text())
        assert manifest["status"] == "completed"
        assert manifest["analyst_variant"] == variant
        assert manifest["storage_snapshot"] == retrieval.storage_snapshot_identity(
            storage
        )
        assert (
            manifest["benchmark_contract_sha256"]
            == hashlib.sha256(contract.read_bytes()).hexdigest()
        )
        assert set(manifest["artifacts"]) >= {
            "case_results.jsonl",
            "actual_evidence.jsonl",
        }
        assert (destination / "actual_evidence.jsonl").is_file()
        if snapshot_state == "matching":
            assert row["scores"]["context_precision_at_10"] == score
        else:
            assert row["scores"].get("context_precision_at_10") is None
            assert row["scores"].get("context_recall") is None
            assert row["diagnostics"]["context_relevance_unavailable_reason"] in (
                "snapshot_missing",
                "snapshot_mismatch",
            )
        assert row["passed"] is (score > 0)

    destination = tmp_path / "comparison"
    for _ in range(2):
        assert report([str(left), str(right), "--output-dir", str(destination)]) == 0
    saved_report = (destination / "comparison.json").read_text()
    comparison = json.loads(saved_report)
    first, second = [manifest["embedder_identity"] for manifest in manifests]
    assert first["method"] == "local_huggingface_tree_v1"
    assert len(first["sha256"]) == 64
    assert [run["provenance"]["embedder_identity"] for run in comparison["runs"]] == [
        first,
        second,
    ]
    assert str(left_model) not in saved_report and str(right_model) not in saved_report
    if embedder_state != "matching":
        assert first != second
        assert comparison["comparison"]["pairs"] == []
        assert comparison["comparison"]["status"] == "exploratory"
        expected = (
            "embedder_identity_mismatch"
            if embedder_state == "different"
            else "embedder_identity_unverified"
        )
        assert comparison["comparison"]["reason"] == expected
        assert "embedder_identity" in comparison["comparison"]["treatment_differences"]
        assert expected.replace("_", " ") in (destination / "comparison.md").read_text()
        assert (
            manifests[0]["evaluation_fingerprint"]
            != manifests[1]["evaluation_fingerprint"]
        )
        assert (second is None) == (embedder_state == "unavailable")
    elif snapshot_state == "matching":
        assert first == second
        assert (
            comparison["comparison"]["pairs"][0]["deltas"]["context_precision_at_10"]
            == 0.1
        )
    elif snapshot_state == "missing":
        assert comparison["comparison"]["pairs"] == []
    else:
        assert (
            "context_precision_at_10"
            not in comparison["comparison"]["pairs"][0]["deltas"]
        )
    assert comparison["runs"][0]["counts"]["failed"] == 1
    assert (
        comparison["runs"][0]["rows"][0]["metrics"]["concept_recall"]["value"] is None
    )
