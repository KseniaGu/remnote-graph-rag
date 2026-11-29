import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import backend.evaluation.evaluation_reporting as evaluation_reporting
from backend.evaluation.evaluation_reporting import (
    allocate_run_dir,
    current_evaluation_fingerprint,
    register_completed_run,
)
from scripts.build_evaluation_report import main as report_main


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def write_identity_fixture(root: Path) -> None:
    files = {
        "pyproject.toml": "[project]\nname = 'fixture'\n",
        "uv.lock": "version = 1\n",
        "backend/evaluation/cases/runtime/scenarios.json": "[]\n",
        "backend/evaluation/cases/retrieval/benchmark_cases.jsonl": "{}\n",
        "scripts/evaluate_runtime_workflow.py": "RUNTIME = 1\n",
        "scripts/evaluate_retrieval_pipeline.py": "RETRIEVAL = 1\n",
        "scripts/build_evaluation_report.py": "REPORT = 1\n",
        "backend/app.py": "APPLICATION = 1\n",
        "backend/llm/prompts/judge.txt": "prompt-v1\n",
        "storage/application_manifest.json": '{"snapshot": 1}\n',
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


class EvaluationReportingTests(unittest.TestCase):
    def test_snapshot_records_effective_openrouter_reasoning_without_credentials(self):
        from pydantic import SecretStr

        from backend.configs.models import get_model_settings

        settings = get_model_settings()
        settings.analyst.api_key = SecretStr("synthetic-secret")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_identity_fixture(root)
            with (
                patch.object(evaluation_reporting, "ROOT", root),
                patch(
                    "backend.configs.models.get_model_settings", return_value=settings
                ),
            ):
                snapshot = evaluation_reporting.build_evaluation_snapshot({})
        models = snapshot["fingerprint_input"]["application_configuration"]["models"]
        self.assertEqual("openrouter", models["analyst"]["provider"])
        self.assertEqual("openrouter/free", models["analyst"]["model_name"])
        self.assertEqual({"effort": "low"}, models["analyst"]["reasoning"])
        self.assertEqual(8192, models["analyst"]["max_tokens"])
        self.assertEqual(120.0, models["analyst"]["request_timeout"])
        self.assertEqual(1024, models["researcher"]["with_tools"]["max_tokens"])
        self.assertEqual(4096, models["researcher"]["structured"]["max_tokens"])
        self.assertEqual("[REDACTED]", models["analyst"]["api_key"])
        self.assertNotIn("synthetic-secret", json.dumps(snapshot))

    def test_reported_source_revisions_do_not_split_content_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fingerprints = set()
            for revision in ("revision-a", "revision-b"):
                run_dir = allocate_run_dir("retrieval", root)
                write_jsonl(run_dir / "case_results.jsonl", [])
                manifest = register_completed_run(
                    run_dir,
                    run_kind="retrieval",
                    invocation={"mode": "analyst"},
                    configuration={"source_revision": revision},
                )
                fingerprints.add(manifest["evaluation_fingerprint"])

            self.assertFalse((root / "fingerprints").exists())
            self.assertFalse((root / "latest.json").exists())

        self.assertEqual(1, len(fingerprints))

    def test_every_relevant_identity_category_changes_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            repository_root = Path(tmp)
            write_identity_fixture(repository_root)
            relevant_files = [
                repository_root / "backend" / "app.py",
                repository_root / "backend" / "llm" / "prompts" / "judge.txt",
                repository_root
                / "backend"
                / "evaluation"
                / "cases"
                / "runtime"
                / "scenarios.json",
                repository_root
                / "backend"
                / "evaluation"
                / "cases"
                / "retrieval"
                / "benchmark_cases.jsonl",
                repository_root / "pyproject.toml",
                repository_root / "uv.lock",
                repository_root / "storage" / "application_manifest.json",
            ]
            with patch.object(evaluation_reporting, "ROOT", repository_root):
                previous = current_evaluation_fingerprint()
                for index, path in enumerate(relevant_files, start=1):
                    path.write_text(
                        path.read_text(encoding="utf-8") + f"change-{index}\n",
                        encoding="utf-8",
                    )
                    observed = current_evaluation_fingerprint()
                    self.assertNotEqual(previous, observed, path)
                    previous = observed
                (repository_root / "backend" / ".DS_Store").write_text(
                    "irrelevant", encoding="utf-8"
                )
                self.assertEqual(previous, current_evaluation_fingerprint())

    def test_cli_reports_the_explicit_run_fingerprints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_ids = []
            for kind in ("retrieval", "live"):
                run_dir = allocate_run_dir(kind, root)
                write_jsonl(run_dir / "case_results.jsonl", [])
                manifest = register_completed_run(
                    run_dir,
                    run_kind=kind,
                    invocation={"fixture": kind},
                )
                run_ids.append(manifest["run_id"])

            output = root / "comparison"
            result = report_main(
                [
                    *(str(root / "runs" / name) for name in run_ids),
                    "--output-dir",
                    str(output),
                ]
            )
            self.assertEqual(0, result)
            report = json.loads((output / "comparison.json").read_text())
            self.assertEqual(
                [manifest["evaluation_fingerprint"]] * 2,
                [run["provenance"]["fingerprint"] for run in report["runs"]],
            )

    def test_versioned_run_manifest_is_readable_without_rewriting_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = allocate_run_dir("retrieval", root)
            write_jsonl(run_dir / "case_results.jsonl", [])
            manifest = register_completed_run(
                run_dir, run_kind="retrieval", invocation={}
            )
            manifest["report_schema_version"] = (
                f"{evaluation_reporting.REPORT_SCHEMA_VERSION}-v2"
            )
            saved = run_dir / "manifest.json"
            encoded = json.dumps(manifest).encode()
            saved.write_bytes(encoded)
            self.assertTrue(
                evaluation_reporting.is_evaluation_report_schema(
                    manifest["report_schema_version"]
                )
            )
            output_dir = root / "reports"
            self.assertEqual(
                0, report_main([str(saved), "--output-dir", str(output_dir)])
            )
            self.assertEqual(encoded, saved.read_bytes())
            report = json.loads((output_dir / "comparison.json").read_text())
            self.assertEqual(
                manifest["evaluation_fingerprint"],
                report["runs"][0]["provenance"]["fingerprint"],
            )

    def test_generated_reports_do_not_change_content_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_identity_fixture(root)
            with patch.object(evaluation_reporting, "ROOT", root):
                before = current_evaluation_fingerprint()
                run_dir = allocate_run_dir("retrieval", root / "data" / "evaluation")
                write_jsonl(run_dir / "case_results.jsonl", [])
                register_completed_run(run_dir, run_kind="retrieval", invocation={})
                self.assertEqual(
                    0,
                    report_main([str(run_dir), "--output-dir", str(root / "reports")]),
                )
                self.assertEqual(before, current_evaluation_fingerprint())
