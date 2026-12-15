# Evaluation reports

Download the [standalone evaluation dashboard](evaluation-report.html) and open
it in a browser. It includes saved application trials, case timelines,
component studies, evaluator calibration and Evaluation History. The HTML
bundles its evidence and assets for offline viewing.

The [dated publication index](index.md) lists the archived reports and their
provenance. The [evaluation runbook](../../docs/full_evaluation_report_runbook.md#regenerate-the-evaluation-dashboard)
covers offline regeneration, adding saved evaluations and promoting reviewed
editions. Raw runs, selections, ledgers and design records stay in Git-excluded
private storage. The maintained dashboard builder, templates and curated study
evidence live under [scripts](../../scripts/evaluation_dashboard/).

## System Evaluation

System Evaluation describes how the assembled application behaves on defined
cases. Retrieval metrics assess evidence and graph support; runtime metrics cover
routing, agents, tools, arguments, fallback and completion. Reliability and
efficiency record failures, latency, attempts, retries, web use and available
token usage. Optional judges assess answer and graph quality. Coverage and
provenance identify what was evaluated and under which configuration.

| Example | Result | Population and units |
| --- | ---: | --- |
| Runtime deterministic success | 10 / 12 | October 2026 completed live executions; 3 of 15 planned were interrupted |
| Retrieval case pass rate | 33.3% | August 2026, 12 benchmark cases; relevance labels incomplete |
| Judge answer and graph quality | N/A | October pilot: 4 eligible inputs, no successful scores |

See the [October consolidated edition](history/system-evaluation-v2-controlled-observations-1640fed21174/report.md)
and its [provenance](history/system-evaluation-v2-controlled-observations-1640fed21174/provenance.json).
These observations apply to their recorded versions and dates. Imported traces
and live executions have different origins and must be interpreted separately.

Historical links to `latest.md`, `latest.json` and `latest_provenance.json`
continue to resolve to the frozen October consolidated edition. Dashboard
regeneration writes to a fresh private destination and leaves these files alone.

A deterministic pass covers gating checks; worker-step and Tavily-search bounds
can gate, while several other budgets are report-only. Each metric uses its own
eligible denominator. N/A means unavailable or inapplicable, not zero. Workflow
compliance does not prove that retrieved evidence supports an answer, and evidence
support does not establish generated-answer quality.

## Optimization Experiments

Experiments compare targeted design choices under explicitly recorded conditions,
cohorts and limitations. The [experiment catalog](experiments/README.md) includes
the retrieval comparison; its measurements are not system-evaluation scores.

## Automated Software Checks

Synthetic and mocked tests exercise application and evaluator contracts without
turning CI into a live evaluation. See the [offline testing instructions](../../docs/project_overview.md#setup-and-offline-checks)
and [CI workflow definition](../../.github/workflows/quality.yml). Methodology and execution
are described in the [evaluation guide](../../docs/runtime_evaluation.md) and
[report runbook](../../docs/full_evaluation_report_runbook.md).
