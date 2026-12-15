import hashlib
import json

import pytest

from scripts.build_evaluation_report import main


def write_run(path, manifest, **artifacts):
    path.mkdir()
    (path / "manifest.json").write_text(json.dumps(manifest))
    for name, rows in artifacts.items():
        (path / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    return path


def retrieval_run(path, *, precision, variant, status="completed", snapshot="a"):
    return write_run(
        path,
        {
            "run_id": path.name,
            "run_kind": "retrieval",
            "status": status,
            "evaluation_fingerprint": "0" * 24,
            "benchmark_schema_version": "retrieval-benchmark-v1",
            "benchmark_contract_sha256": "1" * 64,
            "storage_snapshot": f"fixture_manifest.json@sha256:{snapshot * 64}",
            "storage_backend": "local",
            "embedder_identity": {
                "method": "local_huggingface_tree_v1",
                "sha256": "2" * 64,
            },
            "mode": "analyst",
            "analyst_variant": variant,
            "analyst_reranker_mode": "disabled",
            "configuration_snapshot": {"private": "DO-NOT-EXPORT-ME"},
        },
        case_results=[
            {
                "case_id": "pair",
                "mode": "analyst",
                "variant": variant,
                "passed": precision > 0,
                "scores": {
                    "context_precision_at_10": precision,
                    "context_recall": None,
                },
                "diagnostics": {
                    "context_relevance_review_status": "reviewed",
                    "context_relevance_storage_snapshot": f"fixture_manifest.json@sha256:{snapshot * 64}",
                },
                "actual_evidence": {"private": "DO-NOT-EXPORT-ME"},
                "failures": ["DO-NOT-EXPORT-ME"],
                "observability": {"timing_boundary": "DO-NOT-EXPORT-ME"},
            }
        ],
    )


def test_saved_reports_are_repeatable_and_compare_stored_scores(tmp_path, monkeypatch):
    from backend.evaluation import runtime_evaluation

    def forbidden(*args, **kwargs):
        pytest.fail("saved report invoked runtime scoring or judging")

    for name in ("score_runtime_record", "evaluate_with_openevals_judge"):
        monkeypatch.setattr(runtime_evaluation, name, forbidden)
    left = retrieval_run(tmp_path / "left", precision=0, variant="source_vector_only")
    right = retrieval_run(tmp_path / "right", precision=0.1, variant="optimized")
    output = tmp_path / "out"
    args = [str(left), str(right / "manifest.json"), "--output-dir", str(output)]
    source = {
        path: path.read_bytes() for arm in (left, right) for path in arm.iterdir()
    }
    for _ in range(2):
        assert main(args) == 0
        if _ == 0:
            original = {path: path.read_bytes() for path in output.iterdir()}
        assert {path: path.read_bytes() for path in output.iterdir()} == original
    assert all(path.read_bytes() == value for path, value in source.items())
    report = json.loads((output / "comparison.json").read_bytes())
    assert report["schema_version"] == "evaluation-comparison-v1"
    assert report["runs"][0]["counts"]["failed"] == 1
    assert (
        report["runs"][0]["rows"][0]["metrics"]["context_precision_at_10"]["value"] == 0
    )
    assert report["runs"][0]["rows"][0]["metrics"]["context_recall"]["value"] is None
    assert report["comparison"]["matched_cases"] == 1
    assert report["comparison"]["pairs"][0]["deltas"]["context_precision_at_10"] == 0.1
    assert "DO-NOT-EXPORT-ME" not in b"".join(original.values()).decode()
    assert main([str(left), "--output-dir", str(left)]) == 2
    assert all(path.read_bytes() == value for path, value in source.items())


def test_missing_snapshot_or_failed_run_does_not_produce_pairs(tmp_path):
    left = retrieval_run(tmp_path / "left", precision=0, variant="optimized")
    right = retrieval_run(
        tmp_path / "right", precision=0.1, variant="optimized", snapshot="b"
    )
    failed = retrieval_run(
        tmp_path / "failed", precision=0, variant="optimized", status="failed"
    )
    output = tmp_path / "out"
    assert main([str(left), str(right), "--output-dir", str(output)]) == 0
    report_path = output / "comparison.json"
    assert not json.loads(report_path.read_text())["comparison"]["pairs"]
    assert main([str(failed), "--output-dir", str(output)]) == 0
    arm = json.loads(report_path.read_text())["runs"][0]
    assert arm["counts"]["scored"] == 0
    assert not arm["rows"]


def test_duplicate_runtime_identity_and_unproven_judge(tmp_path):
    observation = {
        "run_id": "trace-private",
        "scenario_id": "case",
        "repetition": 1,
        "scenario_version": 1,
        "source_mode": "offline_trace",
    }
    scored = {**observation, "passed": True}
    manifest = {"run_kind": "judge", "run_id": "judge", "status": "completed"}
    run = write_run(
        tmp_path / "judge",
        manifest,
        runtime_records=[observation, observation],
        case_results=[scored],
        judge_results=[
            {
                **observation,
                "dimension": "claim_faithfulness",
                "status": "success",
                "score": 1,
            }
        ],
    )
    output = tmp_path / "out"
    args = [str(run), "--output-dir", str(output)]
    assert main(args) == 2
    (run / "runtime_records.jsonl").write_text(json.dumps(observation) + "\n")
    assert main(args) == 0
    report = json.loads((output / "comparison.json").read_text())
    arm = report["runs"][0]
    assert "unproven_judge_association" in arm["diagnostics"]
    assert arm["rows"][0]["metrics"]["claim_faithfulness"]["value"] is None


def test_report_refuses_artifact_destination_symlink(tmp_path):
    run = retrieval_run(tmp_path / "run", precision=0, variant="optimized")
    source = run / "case_results.jsonl"
    original = source.read_bytes()
    output = tmp_path / "out"
    output.mkdir()
    (output / "comparison.json").symlink_to(source)
    assert main([str(run), "--output-dir", str(output)]) == 2
    assert source.read_bytes() == original


def test_proven_judge_association_keeps_usage_and_spending_separate(tmp_path):
    source = {
        "run_id": "private-observation",
        "scenario_id": "case",
        "repetition": 1,
        "scenario_version": 2,
        "source_mode": "controlled_live",
        "usage": {"usage_method": "event_unique_v1"},
    }
    run = write_run(
        tmp_path / "judge",
        {
            "status": "completed",
            "run_kind": "judge",
            "invocation": {"source_records_file_sha256": "a" * 64},
            "configuration_snapshot": {
                "executor_configuration": {
                    "evaluation_guard": {"provider_attempts": 3, "web_attempts": 0},
                }
            },
        },
        runtime_records=[source],
        case_results=[{**source, "passed": True, "metrics": {"provider_attempts": 1}}],
        judge_results=[
            {
                **source,
                "dimension": "claim_faithfulness",
                "rubric_version": "runtime-semantic-v2",
                "status": "success",
                "grounded_claim_rate": 0,
                "usage": {"provider_attempts": 1},
                "reason": "DO-NOT-EXPORT-ME",
            }
        ],
    )
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    for name in ("runtime_records", "judge_results"):
        manifest[f"{name}_sha256"] = hashlib.sha256(
            (run / f"{name}.jsonl").read_bytes()
        ).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / "out"
    assert main([str(run), "--output-dir", str(output)]) == 0
    (arm,) = json.loads((output / "comparison.json").read_text())["runs"]
    (row,) = arm["rows"]
    assert row["metrics"]["claim_faithfulness"]["value"] == 0
    assert (
        row["metrics"]["claim_faithfulness"]["usage"]["provider_attempts"]["value"] == 1
    )
    assert row["metrics"]["answer_completeness"]["value"] is None
    assert arm["scored_observation_usage"]["provider_attempts"]["value"] == 1
    assert arm["spending"]["provider_attempts"]["value"] == 3
    assert arm["spending"]["web_attempts"]["value"] == 0
    assert "DO-NOT-EXPORT-ME" not in (output / "comparison.json").read_text()

    results = run / "judge_results.jsonl"
    result = json.loads(results.read_bytes())
    result["grounded_claim_rate"] = 1
    results.write_text(json.dumps(result) + "\n")
    assert main([str(run), "--output-dir", str(output)]) == 0
    (arm,) = json.loads((output / "comparison.json").read_text())["runs"]
    assert "unproven_judge_association" in arm["diagnostics"]
    assert arm["rows"][0]["metrics"]["claim_faithfulness"]["value"] is None


def test_interrupted_checkpoint_with_truncated_row_remains_inspectable(tmp_path):
    run = tmp_path / "interrupted"
    run.mkdir()
    (run / "partial_judge_results.jsonl").write_text('{"status":"success"}\n{"status"')
    output = tmp_path / "out"
    assert main([str(run), "--output-dir", str(output)]) == 0
    (arm,) = json.loads((output / "comparison.json").read_text())["runs"]
    assert arm["provenance"]["status"] == "incomplete"
    assert arm["counts"]["rows"] == 0
    assert arm["checkpoints"]["partial_judge_results.jsonl"] is None
    assert "malformed_checkpoint" in arm["diagnostics"]


def test_report_refuses_destination_referenced_by_dangling_source_link(tmp_path):
    run = tmp_path / "interrupted"
    run.mkdir()
    output = tmp_path / "out"
    source = run / "manifest.json"
    source.symlink_to(output / "comparison.json")
    assert main([str(run), "--output-dir", str(output)]) == 2
    assert source.is_symlink()
    assert not output.exists()


@pytest.mark.parametrize("effective", ["fallback", "partial"])
def test_invalid_reranker_measurement_stays_visible_without_deltas(tmp_path, effective):
    left = retrieval_run(tmp_path / "left", precision=0, variant="optimized")
    right = retrieval_run(tmp_path / "right", precision=0.1, variant="optimized")
    rows = right / "case_results.jsonl"
    row = json.loads(rows.read_text())
    row["observability"] = {
        "comparison_measurement_valid": False,
        "effective_reranker_mode": effective,
    }
    rows.write_text(json.dumps(row) + "\n")
    output = tmp_path / "view"
    assert main([str(left), str(right), "--output-dir", str(output)]) == 0
    report = json.loads((output / "comparison.json").read_text())
    assert report["runs"][1]["rows"][0]["effective_reranker"] == effective
    assert report["comparison"]["pairs"][0]["deltas"] == {}
    assert (
        report["comparison"]["pairs"][0]["unavailable"]["context_precision_at_10"]
        == "retrieval_measurement_invalid"
    )
