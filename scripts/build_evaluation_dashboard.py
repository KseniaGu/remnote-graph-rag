"""Build the standalone evaluation dashboard from an explicit private selection."""

import argparse
import base64
import hashlib
import json
from collections import Counter
from datetime import date
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from plotly.offline import get_plotlyjs

from backend.evaluation.saved_run_report import _load_run
from backend.evaluation.task_benchmark import read_task_run

SCRIPTS = Path(__file__).resolve().parent
ASSETS = SCRIPTS / "evaluation_dashboard"
POPULATIONS = {
    "generated_response": "Empirical application",
    "fault_injection": "Fault-injection fixture",
    "scripted_benchmark": "Scripted fixture",
}
TASKS = (
    "local-explanation",
    "local-comparison",
    "true-local-miss",
    "clarify-ambiguity",
    "scope-refusal",
    "direct-map",
    "local-map-miss",
    "normal-quiz",
    "stuck-quiz",
    "explain-to-map",
    "resolve-term",
    "topic-switch",
)
ROLES = (
    "orchestrator",
    "retriever",
    "analyst",
    "mentor",
    "researcher",
    "researcher_with_tools",
    "researcher_structured",
)
TOOLS = (
    "search_knowledge_base",
    "get_subgraphs_to_visualize",
    "deep_web_research",
    "ResearchResult",
)
MODELS = ("nvidia/nemotron-3.5-super-vl:free", "openai/gpt-oss-20b", "openrouter/free")
OUTCOMES = (
    "answer",
    "graph",
    "limitation",
    "no_results",
    "error",
    "empty",
    "incomplete",
    "interrupted",
    "timeout",
    "cancelled",
    "rejected",
    "completed",
    "failed",
    "success",
)
BRANCHES = (
    "initial",
    "scaling",
    "large_scores",
    "contextual_map",
    "mamba_state_space_edge",
    "contextual_medusa",
    "verification",
    "retry",
    "retry_with_evidence",
    "retry_without_evidence",
    "leave_colbert",
    "mamba_sequence_model_edge",
    "missing_edge",
    "missing_map",
    "model_family",
    "other_hint",
    "other_question",
    "prediction_heads",
    "query_key_match",
    "retry_scaling",
    "retry_values",
    "same_term",
    "sequence_model",
    "supported_alternative_edge",
    "values",
    "weighted_sum",
)
STATUSES = (
    "success",
    "completed",
    "failed",
    "error",
    "no_results",
    "topic_mismatch",
    "empty",
    "sources_exhausted",
    "retriever_no_tool_call",
    "invalid_retriever_output",
    "invalid_response",
    "no_matching_prior_delivery_branch",
    "prior_delivery_unavailable",
    "execution_interrupted",
    "provider_capacity_stop",
    "provider_provenance_stop",
    "unsupported_scripted_branch",
    "captured",
    "unavailable",
    "ordinary",
    "detailed",
)
DIMENSIONS = (
    "routing",
    "tools",
    "scope",
    "retrieval",
    "fallback",
    "reliability",
    "termination",
    "budget",
    "delivery",
    "must_have",
    "critical_error",
    "grounding",
    "graph",
    "modality",
    "continuity",
)
METRICS = (
    "worker_steps",
    "tool_calls",
    "graph_nodes",
    "graph_edges",
    "logical_llm_calls",
    "provider_attempts",
    "retries",
    "tavily_searches",
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "latency_seconds",
    "path_efficiency_ratio",
    "loop_detected",
    "repeated_action_count",
    "tool_selection_correct",
    "tool_argument_valid",
    "fallback_correct",
    "unnecessary_web",
    "output_limit_hit",
)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choice(value, values):
    return value if value in values else None


def number(value):
    return value if type(value) in (int, float) and isfinite(value) else None


def stats(values):
    ordered = sorted(v for v in values if v is not None)
    n = len(ordered)
    return {
        "n": n,
        "median": median(ordered) if n else None,
        "min": ordered[0] if n else None,
        "max": ordered[-1] if n else None,
        "p90": ordered[ceil(n * 0.9) - 1] if n >= 20 else None,
    }


def bound(base, ref):
    path = (base / ref["path"]).resolve()
    if digest(path) != ref["sha256"]:
        raise ValueError("Selected input digest mismatch")
    return path


def names(ids, known, prefix):
    return {
        key: key if key in known else f"{prefix} {i}" for i, key in enumerate(ids, 1)
    }


def configuration(manifest, observations):
    controls = manifest.get("baseline_controls", {})
    retrieval = controls.get("retrieval_configuration", {})
    review = next(
        (
            row.get("private_review") or {}
            for row in observations
            if (row.get("private_review") or {})
            .get("effective_model_settings", {})
            .get("availability")
            == "captured"
        ),
        {},
    )
    settings = review.get("effective_model_settings", {}).get("value") or {}
    records = []
    for role in ROLES:
        if role not in settings:
            continue
        row = settings[role]
        prompt = row.get("prompt_version")
        if isinstance(prompt, dict):
            prompt = " / ".join(
                v
                for k in ("routing", "graph_index")
                if (
                    v := choice(
                        prompt.get(k), ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8")
                    )
                )
            )
        else:
            prompt = choice(prompt, ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"))
        reasoning = row.get("reasoning_settings") or {}
        records.append(
            {
                "role": role,
                "provider": choice(
                    row.get("provider"), ("openrouter", "groq", "ollama")
                ),
                "model": choice(row.get("model_name"), MODELS),
                "prompt": prompt or None,
                "max_tokens": number(row.get("max_tokens")),
                "temperature": number(row.get("temperature")),
                "top_p": number(row.get("top_p")),
                "timeout": number(row.get("request_timeout")),
                "reasoning": choice(
                    reasoning.get("effort") or row.get("reasoning_effort"),
                    ("none", "low", "medium", "high"),
                ),
            }
        )
    options = (
        "legacy_vector_context",
        "optimized",
        "baseline",
        "disabled",
        "cross_encoder",
        "hybrid",
    )
    return {
        "roles": records,
        "analyst_retrieval": choice(retrieval.get("analyst_variant"), options),
        "visualizer_retrieval": choice(retrieval.get("visualizer_variant"), options),
        "reranker": choice(retrieval.get("reranker"), options),
        "storage": choice(manifest.get("storage_backend"), ("local", "remote")),
        "cache": choice(
            manifest.get("comparison_controls", {}).get("cache_state"),
            ("warm", "cold", "cached", "replayed"),
        ),
        "concurrency": number(
            manifest.get("comparison_controls", {}).get("offered_concurrency")
        ),
    }


def turn_projection(observation, score):
    runtime = observation["runtime"]
    provenance = runtime["provenance"]
    measurement = provenance.get("application_measurement") or {}
    offsets = measurement.get("offsets") or {}
    review = observation.get("private_review") or {}
    diagnostics = (review.get("retrieval_diagnostics") or {}).get("value") or {}
    stages = (measurement.get("execution") or {}).get("stages") or []
    tools = measurement.get("tool_invocations") or []
    events = diagnostics.get("events") or []
    evidence = observation.get("admitted_response_evidence")
    artifact = observation.get("artifact")
    coverage = runtime["usage"].get("token_coverage") or {}
    cutoff = [
        len(value["retained"])
        for event in events
        if event.get("stage") == "legacy_after_cutoff"
        and isinstance(value := event["result"].get("value"), dict)
        and isinstance(value.get("retained"), list)
    ]
    return {
        "delivery": choice(measurement.get("outcome"), OUTCOMES),
        "origin": choice(measurement.get("origin"), ("workflow", "cache")),
        "branch": choice(observation["submission"].get("branch"), BRANCHES),
        "first": number(offsets.get("first_useful_output")),
        "terminal": number(offsets.get("terminal_delivery")),
        "metrics": {
            key: val
            for key in METRICS
            if (val := score.get("native_metrics", {}).get(key)) is not None
            and (number(val) is not None or type(val) is bool)
        },
        "checks": {
            key: dict(
                Counter(
                    c["status"]
                    for c in score.get("checks", [])
                    if c["dimension"] == key
                    and c["status"]
                    in ("pass", "fail", "not_observed", "not_applicable")
                )
            )
            for key in (*DIMENSIONS, "efficiency", "recovery")
            if any(c["dimension"] == key for c in score.get("checks", []))
        },
        "failures": [
            choice(f.get("code"), STATUSES) or "Other recorded failure"
            for f in runtime["failures"]
        ],
        "route": [
            role for name in runtime["worker_sequence"] if (role := choice(name, ROLES))
        ],
        "stages": [
            {
                "label": choice(s.get("agent") or s.get("name"), (*ROLES, *TOOLS))
                or "Recorded stage",
                "start": number(s.get("start_offset")),
                "end": number(s.get("end_offset")),
                "outcome": choice(s.get("outcome"), OUTCOMES),
            }
            for s in [*stages, *tools]
        ],
        "usage": {
            key: {
                field: number(vals.get(field))
                for field in ("observed", "attempted", "subtotal")
            }
            for key in ("input_tokens", "output_tokens", "total_tokens")
            if isinstance(vals := coverage.get(key), dict)
        },
        "paid": {
            "attempts": len(provenance["groq_paid_receipts"]),
            "usd": round(
                sum(float(r["settled_usd"]) for r in provenance["groq_paid_receipts"]),
                8,
            ),
            "source": "Uncached-tariff estimate",
            "reasoning_tokens": sum(
                r["reasoning_tokens"] for r in provenance["groq_paid_receipts"]
            )
            if all(
                number(r.get("reasoning_tokens")) is not None
                for r in provenance["groq_paid_receipts"]
            )
            else None,
        }
        if provenance.get("groq_paid_receipts")
        and all(
            r.get("cost_source") == "uncached_tariff_estimate" and "settled_usd" in r
            for r in provenance["groq_paid_receipts"]
        )
        else None,
        "retrieval": {
            "statuses": [
                choice(x, STATUSES) or "Other recorded status"
                for x in runtime["retrieval_statuses"]
            ],
            "outcome": choice(runtime.get("retrieval_outcome"), STATUSES),
            "capture": choice(provenance.get("retrieval_capture_mode"), STATUSES),
            "queries": len(
                {
                    (e.get("invocation"), e["query_ordinal"])
                    for e in events
                    if type(e.get("query_ordinal")) is int
                }
            )
            if events
            else None,
            "stages": dict(
                Counter(
                    {
                        stage: sum(e.get("stage") == stage for e in events)
                        for stage in (
                            "route",
                            "query",
                            "vector_response",
                            "topic_check",
                            "legacy_after_cutoff",
                            "legacy_score_filter",
                            "visualizer_anchors",
                            "context_cap",
                        )
                        if any(e.get("stage") == stage for e in events)
                    }
                )
            ),
            "selected_at_cutoff": sum(cutoff) if cutoff else None,
            "local_results": number(observation.get("local_result_count")),
            "bounded_evidence": len(runtime["bounded_evidence"])
            if runtime.get("evidence_capture_status") == "captured"
            else None,
            "admitted_sources": len(evidence["sources"]) if evidence else None,
            "admitted_concepts": len(evidence["concept_ids"]) if evidence else None,
            "relationship_context": evidence.get("has_relationship_context")
            if evidence
            else None,
            "graph_edges": len(artifact["edges"]) if artifact else None,
            "graph_sourced_edges": sum(
                bool(e.get("evidence_source_ids")) for e in artifact["edges"]
            )
            if artifact
            else None,
            "graph_synthetic_edges": sum(
                e.get("synthetic") is True for e in artifact["edges"]
            )
            if artifact
            else None,
        },
    }


def observed_serving(observations):
    """Count public serving identities, preferring attested Groq receipts over client aliases."""
    totals = Counter()
    for observation in observations:
        counts = Counter()
        runtime = observation["runtime"]
        receipts = runtime["provenance"].get("groq_paid_receipts") or []
        for row in runtime.get("providers") or []:
            model = choice(row.get("model"), MODELS)
            provider = choice(row.get("provider"), ("Nvidia", "groq", "ollama"))
            counts[(provider, model)] += 1
        # The OpenAI-compatible transport can report an alias for the Groq route.
        for receipt in receipts:
            model = choice((receipt.get("serving") or {}).get("observed_model"), MODELS)
            if model and receipt.get("provider") == "groq" and counts[(None, model)]:
                counts[(None, model)] -= 1
                counts[("groq", model)] += 1
        totals.update(counts)
    return [
        {"provider": provider, "model": model, "attempts": n}
        for (provider, model), n in totals.items()
        if n
    ]


def load_trial(base, ref):
    path = bound(base, ref)
    if path.name == "partial_task_run.json":
        partial = read(path)
        if partial.get("status") != "interrupted":
            raise ValueError("Select a terminal interrupted checkpoint")
        return (
            {
                "trial": ref["trial"],
                "date": date.fromisoformat(ref["date"]).isoformat(),
                "status": "Interrupted",
                "population": "Interrupted",
                "boundary": "reflex_application",
                "checkpoint_observations": len(partial["observations"]),
                "rows": [],
                "tasks": {},
                "config": {},
            },
            {"provenance": {"manifest_sha256": ref["sha256"]}},
            {},
        )
    if path.name != "manifest.json":
        raise ValueError("Select a registered manifest.json")
    folder = path.parent
    source = {}
    saved = _load_run(folder, comparison_source=source)
    manifest = source["manifest"]
    if saved["diagnostics"]:
        raise ValueError("Selected run has saved-evidence diagnostics")
    stamp = date.fromisoformat(manifest["created_at"][:10]).isoformat()
    trial = ref["trial"]
    if type(trial) is not int or trial < 1:
        raise ValueError("Trial ordinals must be positive integers")
    if manifest["status"] != "completed":
        return (
            {
                "trial": trial,
                "date": stamp,
                "status": "Incomplete",
                "population": "Interrupted",
                "boundary": None,
                "rows": [],
                "tasks": {},
                "config": {},
            },
            saved,
            source,
        )
    for key in (
        "task_observations.json",
        "task_summary.json",
        "runtime_records.jsonl",
        "case_results.jsonl",
    ):
        if manifest["artifact_sha256"].get(key) != digest(folder / key):
            raise ValueError("Selected application artifact digest mismatch")
    summary = read_task_run(folder)
    obs = read(folder / "task_observations.json")
    tasks = manifest.get("planned_task_ids")
    turns = manifest.get("planned_turn_ids")
    is_fixture = manifest.get("comparison_fixture") is True or obs[
        "evidence_population"
    ] in ("scripted_benchmark", "fault_injection")
    if is_fixture and not turns:
        turns = [row["turn_id"] for row in summary["turn_results"]]
        tasks = [row["task_id"] for row in summary["task_results"]]
    if not tasks or not turns:
        raise ValueError(
            "Empirical application requires registered offered tasks and turns"
        )
    index = {row["turn_id"]: row for row in summary["turn_results"]}
    task_index = {row["task_id"]: row for row in summary["task_results"]}
    observations = {row["submission"]["turn_id"]: row for row in obs["observations"]}
    if set(observations) - set(turns) or any(
        index[t]["task_id"] not in tasks for t in turns
    ):
        raise ValueError("Saved observations disagree with registered offered cohort")
    task_labels = names(tasks, TASKS, "Task")
    turn_labels = names(
        turns, tuple(f"{task}.t{i}" for task in TASKS for i in (1, 2, 3)), "Turn"
    )
    rows = []
    for key in turns:
        score = index[key]
        observation = observations.get(key)
        stop = obs["stops"].get(key)
        rows.append(
            {
                "turn": turn_labels[key],
                "task": task_labels[score["task_id"]],
                "state": "Submitted"
                if observation
                else "Withheld"
                if stop
                else "Unsubmitted",
                "stop": choice(stop, STATUSES)
                or ("Other recorded stop" if stop else None),
                "verdict": choice(
                    score["verdict"], ("pass", "fail", "unscorable", "missing")
                )
                if observation
                else None,
                **(turn_projection(observation, score) if observation else {}),
            }
        )
    return (
        {
            "trial": trial,
            "date": stamp,
            "status": "Registered",
            "population": "Transport fixture"
            if is_fixture and obs["evidence_population"] == "generated_response"
            else POPULATIONS[obs["evidence_population"]],
            "boundary": saved["provenance"]["comparison_controls"]["timing_boundary"]
            or ("Scripted presentation" if is_fixture else None),
            "rows": rows,
            "tasks": {
                task_labels[k]: choice(
                    task_index[k]["verdict"],
                    ("pass", "fail", "unscorable", "missing", "partial"),
                )
                for k in tasks
            },
            "config": configuration(manifest, observations.values()),
            "serving": observed_serving(observations.values()),
        },
        saved,
        source,
    )


def reviewed_comparison(base, ref, loaded, curated):
    review = read(bound(base, ref))
    identities = [
        [item["manifest_sha"] for item in arm] for arm in review["identities"]
    ]
    arms = [loaded[i] for i in ref["groups"]]
    for arm, expected in zip(arms, identities, strict=True):
        found = [item[1]["provenance"]["manifest_sha256"] for item in arm]
        if found != expected or any(
            item[0]["population"] != "Empirical application" for item in arm
        ):
            raise ValueError(
                "Reviewed comparison does not bind the selected empirical arms"
            )
    keys = {(row["trial"], row["turn"]) for row in review["pairs"]}
    index = [
        {(t[0]["trial"], row["turn"]): row for t in arm for row in t[0]["rows"]}
        for arm in arms
    ]
    pairs = []
    for row in review["pairs"]:
        key = row["trial"], row["turn"]
        left, right = (arm[key] for arm in index)
        for native, recorded in zip(
            (left, right), (row["reference"], row["candidate"]), strict=True
        ):
            if recorded is None:
                if native["state"] == "Submitted":
                    raise ValueError("Reviewed withheld turn was submitted")
                continue
            for metric in ("first", "terminal"):
                if native.get(metric) is not None and recorded[metric] is not None:
                    if abs(native[metric] - recorded[metric]) <= 0.00051:
                        continue
                elif native.get(metric) is None and recorded[metric] is None:
                    continue
                raise ValueError("Reviewed clock does not reproduce")
        pairs.append(
            {
                "trial": key[0],
                "turn": left["turn"],
                "reference": left,
                "candidate": right,
                "reason": "Candidate turn withheld by the branch selector"
                if row["exclude"]
                else None,
            }
        )
    cohort = []
    for arm in arms:
        rows = [
            r
            for item, _, _ in arm
            for r in item["rows"]
            if (item["trial"], r["turn"]) in keys
        ]
        cohort.append(
            {
                "planned": len(rows),
                "submitted": sum(r["state"] == "Submitted" for r in rows),
                "first": sum(r.get("first") is not None for r in rows),
                "attempts": sum(
                    r.get("metrics", {}).get("provider_attempts", 0) for r in rows
                ),
                "outcomes": dict(
                    Counter(r["delivery"] for r in rows if r.get("delivery"))
                ),
                "verdicts": dict(Counter(r["verdict"] for r in rows if r["verdict"])),
            }
        )
    clocks = []
    for label, metric, output in (
        ("First useful · same class", "first", "same-useful"),
        ("First useful · answers", "first", "answer"),
        ("First useful · graphs", "first", "graph"),
        ("Terminal · same useful class", "terminal", "same-useful"),
        ("Terminal · same outcome", "terminal", "same"),
        ("Terminal · all structural pairs", "terminal", "any"),
    ):
        eligible = []
        for pair in pairs:
            a, b = pair["reference"], pair["candidate"]
            if pair["reason"] or a.get(metric) is None or b.get(metric) is None:
                continue
            if output != "any" and a.get("delivery") != b.get("delivery"):
                continue
            if output == "same-useful" and a.get("delivery") not in ("answer", "graph"):
                continue
            if output in ("answer", "graph") and a.get("delivery") != output:
                continue
            eligible.append([pair["trial"], pair["turn"], a[metric], b[metric]])
        before = [p[2] for p in eligible]
        after = [p[3] for p in eligible]
        deltas = [b - a for a, b in zip(before, after, strict=True)]
        clocks.append(
            {
                "label": label,
                "reference": stats(before),
                "candidate": stats(after),
                "delta": stats(deltas),
                "faster": sum(d < 0 for d in deltas),
                "points": eligible,
            }
        )
    worksheet = []
    if "semantic_review" in ref:
        review_ref = ref["semantic_review"]
        bound(base, review_ref)
        if review_ref["sha256"] != curated["worksheet_sha256"]:
            raise ValueError("Qualitative digest does not match the curated worksheet")
        for note in curated["worksheet"]:
            key = 1, note["turn"]
            left, right = (arm[key] for arm in index)
            if left["state"] != "Submitted":
                raise ValueError("Qualitative worksheet lost its reference observation")
            worksheet.append(
                {**note, "candidate_available": right["state"] == "Submitted"}
            )
    return {
        "groups": ref["groups"],
        "cohort": cohort,
        "clocks": clocks,
        "worksheet": worksheet,
        "outlier": curated["wp4_outlier"],
        "assessment": curated["wp4_assessment"],
        "formal": "Withheld · configured role serving differs",
    }


def load_dashboard(selection_path):
    selection = read(selection_path)
    if selection["schema"] != "wp6b-selection-v1":
        raise ValueError("Unsupported dashboard selection")
    base = selection_path.resolve().parent
    curated = read(ASSETS / "evidence" / "studies.json")
    groups, loaded = [], {}
    for i, group in enumerate(selection["groups"]):
        # Labels and links are reviewed presentation metadata. No paths from inputs are projected.
        label = group["label"]
        if (
            not label
            or len(label) > 80
            or any(not (c.isalnum() or c in " -·()") for c in label)
        ):
            raise ValueError("Use a short public group label")
        trials = sorted(
            [load_trial(base, row) for row in group["trials"]],
            key=lambda row: row[0]["trial"],
        )
        if not trials or len({row[0]["trial"] for row in trials}) != len(trials):
            raise ValueError("Each group requires unique trial ordinals")
        if len({row[1]["provenance"]["manifest_sha256"] for row in trials}) != len(
            trials
        ):
            raise ValueError("One manifest cannot represent multiple trials in a group")
        if len({row[0]["population"] for row in trials}) != 1:
            raise ValueError("Keep empirical, interrupted and fixture groups separate")
        loaded[i] = trials
        # Stable public handles without exposing private locators or receipt IDs.
        for projected, saved, _ in trials:
            manifest_digest = saved["provenance"]["manifest_sha256"]
            projected["identity"] = hashlib.sha256(
                f"wp6b-trial:{manifest_digest}".encode()
            ).hexdigest()[:16]
        groups.append({"label": label, "trials": [row[0] for row in trials]})
    if len({group["label"] for group in groups}) != len(groups):
        raise ValueError("Use a unique public group label for each group")
    if not groups:
        raise ValueError("Select at least one saved evaluation")
    comparison = selection.get("reviewed_comparison")
    dates = [t["date"] for g in groups for t in g["trials"]]
    return {
        "as_of": max(dates),
        "schema": "wp6b-portfolio-v1",
        "studies": curated["studies"],
        "methodology": curated["methodology"],
        "groups": groups,
        "comparison": reviewed_comparison(base, comparison, loaded, curated)
        if comparison
        else None,
    }


def render(report):
    data = json.dumps(
        report, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    folder = ASSETS / "templates" / "dashboard"
    fonts = SCRIPTS.parent / "assets" / "fonts"
    font = base64.b64encode((fonts / "archivo.woff2").read_bytes()).decode()
    css = (folder / "dashboard.css").read_text(encoding="utf-8")
    css = css.replace("ARCHIVO_DATA", font)
    license_text = (fonts / "archivo-OFL.txt").read_text(encoding="utf-8")
    template = (folder / "index.html").read_text(encoding="utf-8")
    template = template.replace("/* STYLES */", f"/* {license_text} */\n{css}")
    scripts = (
        "shared.js",
        "studies.js",
        "performance.js",
        "components.js",
        "application.js",
        "cases.js",
        "methods.js",
        "navigation.js",
    )
    javascript = "\n".join(
        (folder / name).read_text(encoding="utf-8") for name in scripts
    )
    template = template.replace("/* REVIEW_JS */", javascript)
    return template.replace("/* PLOTLY_BUNDLE */", get_plotlyjs()).replace(
        "/* PORTFOLIO_DATA */", data
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path, help="Explicit private selection JSON")
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh standalone HTML path"
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Compatibility flag for the default dashboard rendering",
    )
    args = parser.parse_args()
    try:
        html = render(load_dashboard(args.selection))
        with args.output.open("x", encoding="utf-8") as target:
            target.write(html)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
    ) as exc:
        # Private input errors may contain filesystem paths or unreviewed values.
        if isinstance(exc, (FileNotFoundError, FileExistsError)):
            parser.exit(
                2, "Report build stopped: missing input or output already exists.\n"
            )
        if type(exc) is ValueError and str(exc).startswith(
            (
                "Selected ",
                "Reviewed ",
                "Empirical ",
                "Use a ",
                "Each group",
                "One manifest",
                "Keep empirical",
                "Select ",
                "Qualitative ",
                "Trial ",
            )
        ):
            parser.exit(2, f"Report build stopped: {exc}.\n")
        parser.exit(
            2, "Report build stopped: invalid or incompatible dashboard inputs.\n"
        )


if __name__ == "__main__":
    main()
