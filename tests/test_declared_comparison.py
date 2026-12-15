import hashlib
import json

import pytest

from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.saved_run_report import review_saved_case
from scripts.build_evaluation_report import main
from tests.test_saved_run_report import retrieval_run, write_run


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def declare(path, kind, question, runs, treatment):
    plan = {
        "schema_version": "evaluation-comparison-declaration-v1",
        "kind": kind,
        "question": question,
        "treatment": treatment,
    }
    for run in runs:
        manifest_path = run / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["comparison_plan_sha256"] = content_sha256(plan)
        manifest["comparison_fixture"] = True
        manifest_path.write_text(json.dumps(manifest))
    path.write_text(
        json.dumps(
            {
                **plan,
                "arms": [
                    {
                        "manifest_sha256": file_digest(run / "manifest.json"),
                        "artifacts": {
                            item.name: file_digest(item)
                            for item in sorted(run.glob("*.jsonl"))
                        },
                    }
                    for run in runs
                ],
            }
        )
    )
    return path


def test_declared_embedder_pair_is_bound_to_saved_inputs(tmp_path):
    left = retrieval_run(
        tmp_path / "left", precision=0, variant="optimized", snapshot="a"
    )
    right = retrieval_run(
        tmp_path / "right", precision=0.1, variant="optimized", snapshot="b"
    )
    for arm, embedder in ((left, "2"), (right, "3")):
        path = arm / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["benchmark_contract_sha256"] = embedder * 64
        manifest["embedder_identity"]["sha256"] = embedder * 64
        manifest["comparison_controls"] = {
            "environment": "4" * 64,
            "corpus": "5" * 64,
            "index_generation": "6" * 64,
            "settings": "8" * 64,
            "case_set": "7" * 64,
            "cache_state": "warm",
            "offered_concurrency": 1,
            "timing_boundary": "prepared_retrieval_call",
            "label_snapshot_verified": True,
            "index_embedder_sha256": embedder * 64,
            "verified_storage_manifest_sha256": ["a" * 64 if arm == left else "b" * 64],
        }
        path.write_text(json.dumps(manifest))
        case_path = arm / "case_results.jsonl"
        case = json.loads(case_path.read_bytes())
        case["observability"]["comparison_measurement_valid"] = True
        case_path.write_text(json.dumps(case) + "\n")
    declaration = declare(
        tmp_path / "declaration.json",
        "retrieval",
        "PRIVATE_SENTINEL",
        (left, right),
        {"field": "embedder_identity", "left": "2" * 64, "right": "3" * 64},
    )
    output = tmp_path / "report"
    args = [
        str(left),
        str(right),
        "--declaration",
        str(declaration),
        "--output-dir",
        str(output),
    ]
    assert main(args) == 0
    report_path = output / "comparison.json"
    original = report_path.read_bytes()
    assert b"PRIVATE_SENTINEL" not in original
    pair = json.loads(original)["comparison"]["pairs"][0]
    assert pair["deltas"]["context_precision_at_10"] == 0.1
    assert main(args) == 0
    assert report_path.read_bytes() == original
    saved_cases = (right / "case_results.jsonl").read_bytes()
    with (right / "case_results.jsonl").open("a") as handle:
        handle.write("\n")
    assert main(args) == 0
    comparison = json.loads(report_path.read_bytes())["comparison"]
    assert comparison["reason"] == "declaration_artifact_mismatch"
    assert comparison["pairs"] == []
    (right / "case_results.jsonl").write_bytes(saved_cases)
    assert main(args) == 0
    assert report_path.read_bytes() == original


def test_scripted_modes_and_known_populations_are_preserved(tmp_path):
    rows = [
        {
            "run_id": population or "unresolved",
            "scenario_id": str(index),
            "repetition": 1,
            "scenario_version": 1,
            "source_mode": "scripted",
            "provenance": {"evidence_population": population},
            "passed": True,
        }
        for index, population in enumerate(
            ("scripted_benchmark", "fault_injection", None)
        )
    ]
    run = write_run(
        tmp_path / "run",
        {"run_kind": "offline", "status": "completed"},
        runtime_records=rows,
        case_results=rows,
    )
    args = [str(run), "--output-dir", str(tmp_path / "out")]
    assert main(args) == 0
    report = json.loads((tmp_path / "out" / "comparison.json").read_bytes())
    projected = report["runs"][0]["rows"]
    assert [row["mode"] for row in projected] == ["scripted"] * 3
    assert [row["evidence_population"] for row in projected] == [
        "scripted_benchmark",
        "fault_injection",
        "unresolved",
    ]


def test_prepared_setup_verifies_encoder_and_detached_label_review(tmp_path):
    import pytest

    from scripts.evaluate_retrieval_pipeline import (
        DEFAULT_BENCHMARK_FILE,
        declared_retrieval_setup,
        load_benchmark_cases,
        storage_snapshot_identity,
    )

    storage = tmp_path / "storage"
    storage.mkdir()
    manifest_path = storage / "index_manifest.json"
    identity = {"method": "local_huggingface_tree_v1", "sha256": "a" * 64}
    manifest_path.write_text(
        json.dumps(
            {
                "embedder_identity": identity,
                "corpus_sha256": "b" * 64,
                "index_generation_sha256": "c" * 64,
            }
        )
    )
    cases = load_benchmark_cases(DEFAULT_BENCHMARK_FILE)
    raw_contract = file_digest(DEFAULT_BENCHMARK_FILE)
    setup_path = tmp_path / "setup.json"
    setup = {
        "plan_sha256": "d" * 64,
        "environment": "e" * 64,
        "corpus": "b" * 64,
        "index_generation": "c" * 64,
        "index_manifest": manifest_path.name,
        "cache_state": "warm",
        "label_review": {
            "status": "reviewed",
            "benchmark_sha256": raw_contract,
            "storage_manifest_sha256": [file_digest(manifest_path)],
        },
    }
    setup_path.write_text(json.dumps(setup))
    snapshot = storage_snapshot_identity(storage)
    result = declared_retrieval_setup(
        setup_path, storage, snapshot, identity, {}, cases, raw_contract
    )
    assert result["comparison_controls"]["label_snapshot_verified"] is True
    result = declared_retrieval_setup(
        setup_path, storage, snapshot, identity, {}, cases, "f" * 64
    )
    assert result["comparison_controls"]["label_snapshot_verified"] is False
    with pytest.raises(ValueError, match="verify query encoder"):
        declared_retrieval_setup(
            setup_path,
            storage,
            snapshot,
            {**identity, "sha256": "f" * 64},
            {},
            cases,
            raw_contract,
        )


def runtime_arm(
    path,
    *,
    prompt="a",
    population="generated_response",
    branch="default",
    branch_policy="5" * 64,
    timing="controlled_workflow",
    judge=None,
    wrong_source=False,
    routing="1",
    free=False,
):
    kind = "judge" if judge else "live"
    record = {
        "run_id": "observation",
        "scenario_id": "PRIVATE_RUNTIME_CASE",
        "scenario_version": 1,
        "repetition": 1,
        "source_mode": "controlled_live"
        if population == "generated_response"
        else "scripted",
        "final_response": "PRIVATE_PAYLOAD"
        if prompt == "a"
        else "PRIVATE_VARIANT_PAYLOAD",
        "input": {"user_message": "PRIVATE_INPUT"},
        "evidence_capture_status": "captured",
        "providers": [
            {
                "configured_provider": "openrouter",
                "configured_model": "openrouter/free" if free else "fixture/app",
                "provider": "openrouter",
                "model": "fixture/app-version-2",
            }
        ],
        "provenance": {
            "evidence_population": population,
            "episode_branch": {
                "task": "fixture-task",
                "branch": branch,
                "policy_sha256": branch_policy,
                "scoring_intent_sha256": "6" * 64,
                "response_dependent": True,
            },
            "serving": {
                "configured_sha256": "7" * 64,
                "observed_sha256": "8" * 64,
                "fallback_disabled": True,
            },
            "delivery_sha256": "9" * 64,
            "admitted_evidence_sha256": "0" * 64,
        },
    }
    controls = dict.fromkeys(
        (
            "environment",
            "case_set",
            "settings",
            "tools",
            "evidence_semantics",
            "routing_policy",
        ),
        "1" * 64,
    )
    controls.update(
        routing_policy=routing * 64,
        branch_policy=branch_policy,
        prompts=prompt * 64,
        cache_state="warm",
        timing_boundary=timing,
        offered_concurrency=1,
        verified_storage_manifest_sha256=["2" * 64],
    )
    manifest = {
        "run_kind": kind,
        "run_id": path.name,
        "status": "completed",
        "evaluation_fingerprint": "a" * 24,
        "scenario_contract_sha256": "3" * 64,
        "storage_backend": "local",
        "storage_snapshot": "index_manifest.json@sha256:" + "2" * 64,
        "comparison_controls": controls,
    }
    result = {
        key: record[key]
        for key in (
            "run_id",
            "scenario_id",
            "scenario_version",
            "repetition",
            "source_mode",
        )
    }
    result.update(
        passed=prompt == "a",
        metrics={"tool_calls": 0 if prompt == "a" else 1, "latency_seconds": 1},
    )
    extra = {}
    if judge:
        controls.update(
            judge_model=fixture_judge_identity(judge),
            judge_settings="b" * 64,
            human_labels="c" * 64,
        )
        manifest["invocation"] = {"source_records_file_sha256": "d" * 64}
        extra["judge_results"] = [
            {
                **result,
                "dimension": "conversational_continuity",
                "source_observation_sha256": "0" * 64
                if wrong_source
                else content_sha256(record),
                "delivery_sha256": "9" * 64,
                "admitted_evidence_sha256": "0" * 64,
                "rubric_version": "runtime-semantic-v2",
                "status": "success",
                "score": judge == "b",
                "judge_provider": "openrouter",
                "judge_model": f"fixture/judge-{judge}",
                "observed_provider": "openrouter",
                "observed_model": f"fixture/judge-{judge}-v2",
                "reason": "PRIVATE_JUDGE_RATIONALE",
                "fixture_evaluation_record": {
                    "schema_version": "synthetic-case-evaluation-v1",
                    "input": {
                        "response": record["final_response"],
                        "evidence_sha256": "0" * 64,
                        "criterion": "conversational_continuity",
                    },
                    "raw": json.dumps(
                        {"score": judge == "b", "reason": "PRIVATE_JUDGE_RATIONALE"}
                    ),
                    "parsed": {
                        "score": judge == "b",
                        "reason": "PRIVATE_JUDGE_RATIONALE",
                    },
                    "threshold": True,
                    "eligibility": "eligible",
                    "aggregation": {
                        "rule": "eligible_boolean_assessment",
                        "denominator": 1,
                    },
                },
            }
        ]
    run = write_run(
        path, manifest, runtime_records=[record], case_results=[result], **extra
    )
    if extra:
        manifest.update(
            runtime_records_sha256=file_digest(run / "runtime_records.jsonl"),
            judge_results_sha256=file_digest(run / "judge_results.jsonl"),
        )
        (run / "manifest.json").write_text(json.dumps(manifest))
    return run


def fixture_judge_identity(version):
    models = (f"fixture/judge-{version}", f"fixture/judge-{version}-v2")
    return content_sha256(
        [
            {
                "provider": "openrouter",
                "model": hashlib.sha256(model.encode()).hexdigest()[:20],
            }
            for model in models
        ]
    )


def declared_report(tmp_path, kind, left, right, field, expected):
    declaration = declare(
        tmp_path / "plan.json",
        kind,
        "What is the effect of the selected change?",
        (left, right),
        {"field": field, "left": expected[0], "right": expected[1]},
    )
    out = tmp_path / "out"
    assert (
        main(
            [
                str(left),
                str(right),
                "--declaration",
                str(declaration),
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
    payload = (out / "comparison.json").read_bytes()
    assert b"PRIVATE_" not in payload and b"fixture/" not in payload
    return json.loads(payload)


def test_runtime_comparison_keeps_failures_and_withholds_incompatible_timing(tmp_path):
    left = runtime_arm(tmp_path / "left")
    right = runtime_arm(tmp_path / "right", prompt="b", timing="reflex_application")
    report = declared_report(
        tmp_path, "runtime", left, right, "prompts", ("a" * 64, "b" * 64)
    )
    pair = report["comparison"]["pairs"][0]
    assert pair["deltas"] == {"tool_calls": 1}
    assert pair["outcomes"] == ["passed", "failed"]
    assert (
        pair["unavailable"]["latency_seconds"]
        == "timing_controls_unverified_or_different"
    )


def test_runtime_comparison_excludes_incompatible_branches_and_scripted(tmp_path):
    left = runtime_arm(tmp_path / "left")
    right = runtime_arm(tmp_path / "right", prompt="b", branch="alternate")
    report = declared_report(
        tmp_path, "runtime", left, right, "prompts", ("a" * 64, "b" * 64)
    )
    assert report["comparison"]["pairs"][0]["reason"] == "episode_branch_incompatible"
    assert report["comparison"]["metric_pairs"] == {}
    left = runtime_arm(tmp_path / "fault", population="fault_injection")
    right = runtime_arm(
        tmp_path / "scripted", prompt="b", population="scripted_benchmark"
    )
    report = declared_report(
        tmp_path, "runtime", left, right, "prompts", ("a" * 64, "b" * 64)
    )
    assert (
        report["comparison"]["pairs"][0]["reason"] == "ineligible_evidence_population"
    )
    assert report["comparison"]["matched_cases"] == 0


def test_unpinned_serving_only_pairs_for_declared_routing_policy(tmp_path):
    left = runtime_arm(tmp_path / "left", free=True)
    right = runtime_arm(tmp_path / "right", free=True, prompt="b")
    report = declared_report(
        tmp_path, "runtime", left, right, "prompts", ("a" * 64, "b" * 64)
    )
    assert report["comparison"]["pairs"][0]["reason"] == "serving_identity_unverified"
    right = runtime_arm(tmp_path / "right-policy", free=True, routing="2")
    report = declared_report(
        tmp_path, "runtime", left, right, "routing_policy", ("1" * 64, "2" * 64)
    )
    assert report["comparison"]["pairs"][0]["deltas"]["tool_calls"] == 0


@pytest.mark.parametrize("later", ["prior-delivery-v4", "prior-delivery-v5"])
def test_runtime_comparison_withholds_pairs_across_branch_policies(tmp_path, later):
    left = runtime_arm(
        tmp_path / "v3", branch_policy=content_sha256("prior-delivery-v3")
    )
    right = runtime_arm(
        tmp_path / later, prompt="b", branch_policy=content_sha256(later)
    )
    report = declared_report(
        tmp_path, "runtime", left, right, "prompts", ("a" * 64, "b" * 64)
    )
    comparison = report["comparison"]
    assert comparison["reason"] == "required_control_unverified_or_different"
    assert comparison["matched_cases"] == 0
    assert comparison["metric_pairs"] == {}


@pytest.mark.parametrize(
    "left_turns,right_turns,comparable",
    [
        (None, [], True),
        (None, ["turn-a"], False),
        (["turn-a"], ["turn-b"], False),
        (["turn-a"], ["turn-a"], True),
    ],
)
def test_declared_timing_requires_matching_effective_retrieval_capture(
    tmp_path,
    left_turns,
    right_turns,
    comparable,
):
    left = runtime_arm(tmp_path / "off")
    right = runtime_arm(tmp_path / "on", prompt="b")
    for run, captured_turns in ((left, left_turns), (right, right_turns)):
        path = run / "manifest.json"
        manifest = json.loads(path.read_bytes())
        controls = manifest["comparison_controls"]
        if captured_turns is not None:
            controls["retrieval_diagnostics"] = content_sha256(captured_turns)
        path.write_text(json.dumps(manifest))
        records = run / "runtime_records.jsonl"
        record = json.loads(records.read_bytes())
        record["provenance"]["timing_boundary"] = controls["timing_boundary"]
        records.write_text(json.dumps(record) + "\n")
    report = declared_report(
        tmp_path, "runtime", left, right, "prompts", ("a" * 64, "b" * 64)
    )["comparison"]
    assert (
        "retrieval_diagnostics" in report["treatment_differences"]
    ) is not comparable
    [pair] = report["pairs"]
    assert pair["deltas"]["tool_calls"] == 1
    assert ("latency_seconds" in pair["deltas"]) is comparable


def test_app_prompt_comparison_uses_each_arms_own_saved_judgment(tmp_path):
    left = runtime_arm(tmp_path / "left", judge="a")
    right = runtime_arm(tmp_path / "right", prompt="b", judge="a")
    report = declared_report(
        tmp_path, "judge", left, right, "prompts", ("a" * 64, "b" * 64)
    )
    assert report["comparison"]["pairs"][0]["deltas"] == {
        "conversational_continuity": 0
    }


def test_judge_comparison_resolves_private_sources_and_withholds_unbound_result(
    tmp_path,
):
    left = runtime_arm(tmp_path / "left", judge="a")
    right = runtime_arm(tmp_path / "right", judge="b")
    expected = (fixture_judge_identity("a"), fixture_judge_identity("b"))
    report = declared_report(tmp_path, "judge", left, right, "judge_model", expected)
    pair = report["comparison"]["pairs"][0]
    assert pair["deltas"] == {"conversational_continuity": 1}
    private = review_saved_case(right, pair["locators"][1])
    assert private["execution"]["final_response"] == "PRIVATE_PAYLOAD"
    assert (
        private["judgments"]["conversational_continuity"]["reason"]
        == "PRIVATE_JUDGE_RATIONALE"
    )
    evaluation = private["judgments"]["conversational_continuity"][
        "fixture_evaluation_record"
    ]
    assert evaluation["input"]["response"] == private["execution"]["final_response"]
    assert json.loads(evaluation["raw"]) == evaluation["parsed"]
    assert evaluation["aggregation"]["denominator"] == 1
    wrong = runtime_arm(tmp_path / "wrong", judge="b", wrong_source=True)
    report = declared_report(tmp_path, "judge", left, wrong, "judge_model", expected)
    assert (
        report["comparison"]["pairs"][0]["unavailable"]["conversational_continuity"]
        == "judge_source_or_rubric_unverified"
    )


def test_retrospective_setup_binds_registered_source_and_checks_evidence(tmp_path):
    import pytest

    from backend.evaluation.runtime_evaluation import load_runtime_records
    from scripts.evaluate_runtime_workflow import _declared_judge_source

    folder = runtime_arm(tmp_path / "source")
    records_path = folder / "runtime_records.jsonl"
    raw = json.loads(records_path.read_bytes())
    raw["provenance"]["bounded_evidence_matches_delivery"] = True
    records_path.write_text(json.dumps(raw) + "\n")
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["artifact_sha256"] = {records_path.name: file_digest(records_path)}
    manifest_path.write_text(json.dumps(manifest))
    setup_path = tmp_path / "judge_setup.json"
    setup_path.write_text(
        json.dumps(
            {
                "plan_sha256": "d" * 64,
                "source_manifest_sha256": file_digest(manifest_path),
                "human_labels_sha256": "e" * 64,
            }
        )
    )
    records = load_runtime_records(records_path)
    comparison = _declared_judge_source(
        setup_path, records_path, file_digest(records_path), records
    )
    assert comparison["comparison_controls"]["human_labels"] == "e" * 64
    records[0].provenance["bounded_evidence_matches_delivery"] = False
    with pytest.raises(ValueError, match="evidence is unverified"):
        _declared_judge_source(
            setup_path, records_path, file_digest(records_path), records
        )
