"""Render a saved evaluation comparison as a self-contained HTML file."""

import argparse
import json
import sys
from html import escape
from math import isfinite
from pathlib import Path

from plotly.io import to_html

SCHEMA = "evaluation-comparison-v1"
PRECISION = "context_precision_at_10"
LATENCY = "latency_seconds"


def _arm_cell(row):
    if row is None:
        return "Unpaired"
    return f"{escape(row['outcome'])}<br><code>{escape(row['locator'])}</code>"


def _unavailable(reason):
    return f"Unavailable ({escape(reason)})" if reason else "Unavailable"


def _number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("expected a finite saved metric")
    return value


def _delta_cell(pair, metric):
    deltas = pair["deltas"]
    if metric in deltas:
        return f"{_number(deltas[metric]):+.12g}"
    return _unavailable(pair["unavailable"].get(metric) or pair.get("reason"))


def _table_row(number, left, right, precision, latency):
    return (
        f'<tr><th scope="row">{number}</th>'
        f"<td>{_arm_cell(left)}</td><td>{_arm_cell(right)}</td>"
        f"<td>{precision}</td><td>{latency}</td></tr>"
    )


def _chart(case_numbers, left_values, right_values):
    traces = [
        {
            "type": "bar",
            "name": arm,
            "x": case_numbers,
            "y": values,
            "texttemplate": "%{y}",
            "textposition": "outside",
            "cliponaxis": False,
        }
        for arm, values in (("Left", left_values), ("Right", right_values))
        if case_numbers
    ]
    layout = {
        "template": "none",
        "title": "Weighted Precision@10 by eligible case pair",
        "barmode": "group",
        "xaxis": {"title": "Case", "type": "category"},
        "yaxis": {"rangemode": "tozero"},
    }
    if not case_numbers:
        layout["annotations"] = [
            {
                "text": "No eligible Precision@10 pairs",
                "x": 0.5,
                "y": 0.5,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
            }
        ]
    return to_html(
        {"data": traces, "layout": layout},
        full_html=False,
        include_plotlyjs=True,
        config={"displayModeBar": False, "responsive": True},
        div_id="precision-chart",
    )


def render(report: dict) -> str:
    if not isinstance(report, dict) or report.get("schema_version") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}")

    runs = report["runs"]
    if len(runs) not in (1, 2):
        raise ValueError("expected one or two saved runs")
    left, right = runs if len(runs) == 2 else (runs[0], {"rows": []})
    comparison = report["comparison"] or {}
    declaration = comparison.get("declaration", {})
    synthetic = declaration.get("scope") == "fixture_rehearsal"
    label = "<p><strong>Synthetic fixture rehearsal</strong></p>" if synthetic else ""
    reason = comparison.get("reason")
    status = f"<p>Comparison {_unavailable(reason)}</p>" if reason else ""

    # Historical WP1C pairs identify their rows by case and mode.
    def row_key(row):
        if declaration:
            return row["locator"]
        return row["case"], row["mode"]

    left_rows = {row_key(row): row for row in left["rows"]}
    right_rows = {row_key(row): row for row in right["rows"]}
    paired_locators = set()
    table_rows, case_numbers, left_values, right_values = [], [], [], []
    for number, pair in enumerate(comparison.get("pairs", ()), start=1):
        if declaration:
            left_key, right_key = pair["locators"]
        else:
            left_key = right_key = (pair["case"], pair["mode"])
        left_row, right_row = left_rows[left_key], right_rows[right_key]
        paired_locators.add((0, left_row["locator"]))
        paired_locators.add((1, right_row["locator"]))
        table_rows.append(
            _table_row(
                number,
                left_row,
                right_row,
                _delta_cell(pair, PRECISION),
                _delta_cell(pair, LATENCY),
            )
        )
        if PRECISION in pair["deltas"]:
            case_numbers.append(number)
            left_values.append(_number(left_row["metrics"][PRECISION]["value"]))
            right_values.append(_number(right_row["metrics"][PRECISION]["value"]))

    for arm, rows in enumerate((left, right)):
        for row in rows["rows"]:
            if (arm, row["locator"]) in paired_locators:
                continue
            left_row, right_row = (row, None) if arm == 0 else (None, row)
            unavailable = _unavailable(reason)
            table_rows.append(
                _table_row(
                    len(table_rows) + 1, left_row, right_row, unavailable, unavailable
                )
            )

    denominator = (
        comparison["metric_pairs"].get(PRECISION, 0)
        if declaration
        else len(case_numbers)
    )
    if type(denominator) is not int or denominator != len(case_numbers):
        raise ValueError("saved Precision@10 denominator does not match eligible pairs")
    chart = _chart(case_numbers, left_values, right_values)
    rows_html = "\n".join(table_rows)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; connect-src 'none'">
<title>Saved evaluation comparison</title>
<style>
body {{ font: 1rem/1.5 system-ui, sans-serif; max-width: 76rem; margin: 2rem auto; padding: 0 1rem; }}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ padding: .5rem; text-align: left; vertical-align: top; border-bottom: 1px solid #ccc; }}
td {{ overflow-wrap: anywhere; }}
</style>
</head>
<body>
<main>
<h1>Saved evaluation comparison</h1>
{label}
<p>Eligible Precision@10 pairs: {denominator}</p>
{status}
{chart}
<table>
<caption>Case outcomes and saved comparisons</caption>
<thead><tr><th scope="col">Case</th><th scope="col">Left outcome and locator</th>
<th scope="col">Right outcome and locator</th><th scope="col">Precision@10 Δ (right − left)</th>
<th scope="col">Latency Δ (right − left, s)</th></tr></thead>
<tbody>
{rows_html}
</tbody>
</table>
</main>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path, help="Saved comparison.json.")
    parser.add_argument("--output", type=Path, required=True, help="Fresh HTML path.")
    args = parser.parse_args(argv)
    try:
        html = render(json.loads(args.comparison.read_bytes()))
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(html)
    except (
        AttributeError,
        KeyError,
        OSError,
        OverflowError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"Render failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
