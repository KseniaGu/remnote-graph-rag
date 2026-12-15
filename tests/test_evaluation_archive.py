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

    archived_markdown = (edition / "report.md").read_bytes()
    assert (reports / "latest.md").read_bytes() == archived_markdown.replace(
        b"](./provenance.json)", f"](history/{edition.name}/provenance.json)".encode()
    ).replace(
        b"](../../experiments/retrieval-comparison/report.md)",
        b"](experiments/retrieval-comparison/report.md)",
    )

    august = history / "2026-08-22_f8d6f3b6f3e0"
    inputs = {
        "reference_scorecard": august / "scorecard.json",
        "reference_provenance": august / "provenance.json",
        "runtime": history / "controlled-observations/runtime.json",
        "derived": edition / "runtime-metrics.json",
        "judge": edition / "system-judge-status.json",
    }
    assert {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in inputs.items()
    } == provenance["input_hashes"]
