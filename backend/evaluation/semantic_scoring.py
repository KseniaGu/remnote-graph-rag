"""Versioned numeric rubrics and sanitized projections for saved semantic grades."""

from math import fsum

from backend.evaluation.evaluation_reporting import content_sha256

VERSION = "wp3d-semantic-pilot-v2"
NUMERIC_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "pattern": r"\S"},
        "score": {"type": "number", "minimum": 0, "maximum": 10},
    },
    "required": ["reason", "score"],
    "additionalProperties": False,
}
NORMALIZATION = "raw-over-ten-v1"
EVIDENCE_POLICY = "verified-saved-delivery-v2"
THRESHOLD = {"relevance": 7, "pedagogy": 7, "graph": 7}
ANCHORS = {
    "relevance": (
        "0: The reply addresses the wrong task or is unrelated.",
        "2: One isolated part of the reply relates to the request, but the main reply drifts.",
        "5: The task is recognizable, with substantial topic drift or only partial responsiveness.",
        "8: The reply stays focused on nearly all of the request, with minor drift or incompleteness.",
        "10: The reply sustains focus on the request and uses applicable history throughout.",
    ),
    "pedagogy": (
        "0: The teaching move defeats the learner's stated goal.",
        "2: The move offers little help or largely removes the opportunity to answer.",
        "5: Guidance is partly useful, with a material mismatch to the level, attempt, or teaching move.",
        "8: The move mostly fits the learner and preserves the opportunity, with a minor lapse.",
        "10: The move suits the learner and preserves the task-specific learning opportunity.",
    ),
    "graph": (
        "0: The graph is irrelevant or fundamentally wrong.",
        "2: The graph has isolated relevant concepts with major errors or little meaningful support.",
        "5: A relevant sketch has material concept gaps, relationship errors, or unsupported edges.",
        "8: Most concepts and relationships are appropriate, with minor gaps, errors or weak support.",
        "10: Concept coverage and meaningful relationships are appropriate, correct and supported, including valid alternatives.",
    ),
}
DRAFT_DIAGNOSTIC_JUDGES = {
    "fixture-json-v2",
    "deepeval-4.3.6-fixed-fixture-v2",
}
HOSTED_JUDGE = "openrouter-qwen38-deepinfra-fp8-deepeval-4.3.6-fixed-v2"
CLAIM_VERDICTS = ("supported", "unsupported", "contradicted", "insufficient_evidence")
ESSENTIAL_VERDICTS = ("met", "missing", "incorrect")
INVALID_REASONS = {
    "invalid_response",
    "no_material_claims_extracted",
    "invalid_answer_span_reference",
    "duplicate_extracted_claim",
    "incomplete_claim_judgments",
    "invalid_evidence_span_reference",
    "incomplete_essential_judgments",
}
PROJECTION_REASONS = INVALID_REASONS | {
    "claim_coverage_incomplete",
    "insufficient_evidence",
    "offline_response_unavailable",
    "offline_responses_not_selected",
    "generated_finalized_delivery_unavailable",
    "exact_final_response_unavailable",
    "verified_analyst_evidence_unavailable",
    "registered_application_observation_unavailable",
    "no_prior_antecedent",
    "prior_delivered_history_unavailable",
    "no_delivered_graph",
    "graph_delivery_unverified",
    "graph_edge_evidence_unavailable",
    "graph_tool_evidence_binding_unverified",
    "graph_criteria_unavailable",
    "completeness_criteria_unavailable",
    "pedagogy_criteria_unavailable",
    "mentor_delivery_unavailable",
    "learner_attempt_unverified",
    "rendered_input_exceeds_envelope",
    "exact_payload_transfer_not_authorized",
    "sensitive_evaluator_payload",
    "historical_span_builders_unavailable",
    "semantic_campaign_stopped",
    "semantic_dispatch_unreconciled",
}


def rubric_steps(dimension):
    return (
        "Use the following 0–10 anchors and interpolate between them. Fractional scores are allowed.",
        *ANCHORS[dimension],
        "Return a finite numeric score from 0 through 10 inclusive and a concise, nonblank explanation that quotes or identifies decisive evidence.",
    )


def score_fields(dimension, raw):
    if type(raw) not in (int, float) or not 0 <= raw <= 10:
        raise ValueError(
            "score must be a finite number within the inclusive range 0–10"
        )
    return {
        "normalized_score": raw / 10,
        "adequacy": "adequate" if raw >= THRESHOLD[dimension] else "below_threshold",
    }


def completeness_credit(parsed, requirements):
    rows = parsed["judgments"]
    counts = {
        label: sum(row["verdict"] == label for row in rows)
        for label in ESSENTIAL_VERDICTS
    }
    parsed.update(
        essential_counts=counts,
        planned_essentials=len(requirements),
        normalized_score=counts["met"] / len(requirements),
    )
    critical = {row["essential_id"] for row in requirements if row.get("critical")}
    if critical:
        parsed["critical_essentials"] = {
            "met": sum(
                row["verdict"] == "met" and row["essential_id"] in critical
                for row in rows
            ),
            "planned": len(critical),
        }


def faithfulness_credit(judgments, total):
    counts = {
        label: sum(row["verdict"] == label for row in judgments)
        for label in CLAIM_VERDICTS
    }
    assessable = len(judgments) - counts["insufficient_evidence"]
    return {
        "counts": counts,
        "total_claims": total,
        "assessable_claims": assessable,
        "coverage": assessable / total if total else None,
        "support_among_assessable": counts["supported"] / assessable
        if assessable
        else None,
        "critical_errors": counts["contradicted"],
    }


def project_semantic_report(receipt):
    """Omit private payloads, identities, locator, explanations, and reviewer text."""
    judge = receipt.get("judge_identity")
    hosted = judge == HOSTED_JUDGE
    if receipt.get("version") != VERSION or not (
        hosted or judge in DRAFT_DIAGNOSTIC_JUDGES
    ):
        raise ValueError("semantic projection requires a continuous scoring receipt")
    if hosted:
        receipt_digest = receipt.get("campaign_receipt_sha256")
        if (
            receipt.get("protocol") != "guarded_hosted_saved_response"
            or receipt.get("mock_dispatches") != 0
            or receipt.get("hosted_dispatches") != len(receipt["attempts"])
            or receipt_digest != content_sha256(receipt["attempts"])
        ):
            raise ValueError("hosted projection requires a matching campaign receipt")
    rows = []
    for row in receipt["rows"]:
        dimension = row["dimension"]
        result = row.get("raw_result", {})
        reason = row.get("reason")
        audit = row.get("owner_audit", {})
        status = (
            "valid"
            if result
            else "invalid"
            if reason in INVALID_REASONS
            else "withheld"
        )
        item = {
            "task": row["task"],
            "turn": row["turn"],
            "dimension": dimension,
            "method": row["method"],
            "case_policy_sha256": row["case_policy_sha256"],
            "status": status,
            "reason": reason
            if reason in PROJECTION_REASONS
            else "capture_or_policy_unavailable"
            if reason
            else None,
            "eligible": row["eligible"],
            "attempted": bool(row.get("generation_sequences")),
            "review_status": "reviewed" if audit else "unreviewed",
            "normalized_score": result.get("normalized_score"),
        }
        if dimension in ANCHORS:
            item.update(
                raw_score=result.get("score"),
                adequacy=result.get("adequacy"),
                corrected_normalized_score=audit.get("corrected_normalized_score"),
            )
        if dimension == "continuity":
            item["verdict"] = result.get("verdict")
        if dimension == "faithfulness" and "claim_diagnostics" in row:
            item["claim_diagnostics"] = row["claim_diagnostics"]
        if dimension == "completeness" and result:
            for key in (
                "essential_counts",
                "planned_essentials",
                "critical_essentials",
            ):
                if key in result:
                    item[key] = result[key]
        rows.append(item)

    dimensions = {}
    for dimension, counts in receipt["counts"].items():
        valid = [
            row
            for row in rows
            if row["dimension"] == dimension and row["status"] == "valid"
        ]
        values = [
            float(row["verdict"] == "met")
            if dimension == "continuity"
            else row["normalized_score"]
            for row in valid
        ]
        values = [score for score in values if score is not None]
        dimensions[dimension] = {
            **counts,
            "selected": counts["planned"],
            "eligible": counts["applicable"],
            "scored": len(values),
            "met_fraction" if dimension == "continuity" else "mean_score": fsum(values)
            / len(values)
            if values
            else None,
        }
    return {
        "version": "wp3d-semantic-projection-v1",
        "protocol": VERSION,
        "judge_identity": judge,
        **({"campaign_receipt_sha256": receipt_digest} if hosted else {}),
        "normalization": NORMALIZATION,
        "evidence_policy": EVIDENCE_POLICY,
        "adequacy_thresholds": dict(THRESHOLD),
        "adequacy_boundary": "inclusive",
        "dimensions": dimensions,
        "rows": rows,
        "rubric_sha256": content_sha256(receipt["dispatch"]),
    }


def compare_semantic_reports(left, right):
    """Compare rows sharing the same grading and eligibility contracts."""
    controls = (
        "version",
        "protocol",
        "judge_identity",
        "normalization",
        "evidence_policy",
        "adequacy_thresholds",
        "adequacy_boundary",
        "rubric_sha256",
    )
    if any(
        key not in left or key not in right or left[key] != right[key]
        for key in controls
    ):
        raise ValueError("semantic comparison requires identical grading controls")

    def rows(report):
        return {
            (row["task"], row["turn"], row["dimension"]): row for row in report["rows"]
        }

    first, second = rows(left), rows(right)
    pairs, missing = [], []
    for key in sorted(first.keys() | second.keys()):
        a, b = first.get(key), second.get(key)
        reference = dict(zip(("task", "turn", "dimension"), key, strict=True))
        if not a or not b:
            missing.append({**reference, "reason": "row_unmatched"})
        elif any(a[field] != b[field] for field in ("method", "case_policy_sha256")):
            missing.append({**reference, "reason": "row_grading_policy_mismatch"})
        elif any(row["status"] != "valid" or not row["eligible"] for row in (a, b)):
            missing.append({**reference, "reason": "row_grade_unavailable"})
        else:
            continuity = key[2] == "continuity"
            before, after = [
                float(row["verdict"] == "met")
                if continuity
                else row["normalized_score"]
                for row in (a, b)
            ]
            pairs.append(
                {**reference, "left": before, "right": after, "delta": after - before}
            )
    return {"matched": len(pairs), "pairs": pairs, "withheld": missing}
