import hashlib
import json
from pathlib import Path


def test_saved_system_edition_keeps_its_original_inputs_and_provenance():
    reports = Path(__file__).resolve().parents[1] / "reports/evaluation"
    history = reports / "history"
    provenance = json.loads((reports / "latest_provenance.json").read_bytes())
    edition = history / provenance["publication_id"]
    for alias, archived in (
        ("latest.json", "report.json"),
        ("latest_provenance.json", "provenance.json"),
    ):
        assert (reports / alias).read_bytes() == (edition / archived).read_bytes()

    latest_markdown = (reports / "latest.md").read_text()
    assert f"](history/{edition.name}/provenance.json)" in latest_markdown
    assert "](experiments/retrieval-comparison/report.md)" in latest_markdown

    august = history / "2026-08-22_f8d6f3b6f3e0"
    inputs = {
        "reference_scorecard": august / "scorecard.json",
        "reference_provenance": august / "provenance.json",
        "runtime": history / "controlled-observations/runtime.json",
        "derived": reports / "inputs/runtime-metrics.json",
        "judge": reports / "inputs/system-judge-status.json",
    }
    assert {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in inputs.items()
    } == provenance["input_hashes"]
    assert (edition / "runtime-metrics.json").read_bytes() == inputs[
        "derived"
    ].read_bytes()
