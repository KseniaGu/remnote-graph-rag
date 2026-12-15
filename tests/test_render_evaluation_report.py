import json
import re


def test_offline_report_displays_saved_values_and_keeps_private_fields_out(tmp_path):
    from scripts.render_evaluation_report import main

    precision = "context_precision_at_10"
    sentinel = "WP6A-PRIVATE-SENTINEL"
    literal = "timing_controls_unverified_or_different <em>literal</em>"

    def row(locator, outcome, value):
        return {
            "locator": locator,
            "outcome": outcome,
            "metrics": {precision: {"value": value}},
            "source_artifact": f"/private/{sentinel}/case_results.jsonl",
        }

    left, right, withheld_left, withheld_right, unmatched = [
        char * 64 for char in "abcde"
    ]
    projection = {
        "schema_version": "evaluation-comparison-v1",
        "runs": [
            {
                "rows": [
                    row(left, "failed", 0),
                    row(withheld_left, "failed", 0.4),
                    row(unmatched, "passed", 0.5),
                ],
                "provenance": {"configuration_snapshot": sentinel},
            },
            {"rows": [row(right, "passed", 0.1), row(withheld_right, "passed", 0.7)]},
        ],
        "comparison": {
            "status": "paired",
            "reason": None,
            "declaration": {"scope": "fixture_rehearsal"},
            "metric_pairs": {precision: 1},
            "pairs": [
                {
                    "locators": [left, right],
                    "deltas": {precision: 0.1},
                    "unavailable": {"latency_seconds": literal},
                },
                {
                    "locators": [withheld_left, withheld_right],
                    "deltas": {},
                    "unavailable": {precision: "review_snapshot_unverified"},
                },
            ],
        },
        "raw_payload": sentinel,
    }
    source = tmp_path / "comparison.json"
    source.write_text(json.dumps(projection))
    original = source.read_bytes()
    output = tmp_path / "report.html"
    assert main([str(source), "--output", str(output)]) == 0
    html = output.read_text()
    assert "Synthetic fixture rehearsal" in html
    assert "Eligible Precision@10 pairs: 1" in html
    assert "<td>+0.1</td>" in html
    assert (
        "Unavailable (timing_controls_unverified_or_different &lt;em&gt;literal&lt;/em&gt;)"
        in html
    )
    assert "Unavailable (review_snapshot_unverified)" in html
    assert "Unpaired" in html
    assert f"failed<br><code>{left}</code>" in html
    assert f"passed<br><code>{right}</code>" in html
    for locator in (withheld_left, withheld_right, unmatched):
        assert f"<code>{locator}</code>" in html
    assert not re.search(r"<script[^>]+\bsrc=", html)
    chart = re.search(r'Plotly\.newPlot\(\s*"precision-chart",\s*(\[.*?\]),\s*\{', html)
    assert chart
    traces = json.loads(chart[1])
    assert [(trace["name"], trace["x"], trace["y"]) for trace in traces] == [
        ("Left", [1], [0]),
        ("Right", [1], [0.1]),
    ]
    for omitted in (
        sentinel,
        "source_artifact",
        "configuration_snapshot",
        "raw_payload",
    ):
        assert omitted not in html
    assert main([str(source), "--output", str(output)]) == 2
    assert output.read_text() == html
    assert source.read_bytes() == original

    projection["schema_version"] = "evaluation-comparison-v2"
    source.write_text(json.dumps(projection))
    unsupported = source.read_bytes()
    unused_output = tmp_path / "unused.html"
    assert main([str(source), "--output", str(unused_output)]) == 2
    assert not unused_output.exists()
    assert source.read_bytes() == unsupported
