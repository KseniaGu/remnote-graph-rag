"""Token coverage checks for the runtime executor summary."""

from backend.evaluation.evaluation_reporting import _token_usage_summary


def _usage(
    input_, output, total, observed, attempted, *, complete, method="event_unique_v1"
):
    return {
        "usage_method": method,
        "provider_attempts": attempted,
        "input_tokens": input_,
        "output_tokens": output,
        "total_tokens": total,
        "token_coverage": {
            name: {
                "observed": observed,
                "attempted": attempted,
                "subtotal": value,
                "complete": complete,
            }
            for name, value in (
                ("input_tokens", input_),
                ("output_tokens", output),
                ("total_tokens", total),
            )
        },
    }


def _event_record(usage, *event_ids):
    return {"usage": usage, "providers": [{"run_id": value} for value in event_ids]}


def test_token_summary_counts_complete_zero_and_excludes_partial_totals():
    complete = _usage(4, 6, 10, 1, 1, complete=True)
    zero = _usage(0, 0, 0, 1, 1, complete=True)
    partial = _usage(None, None, None, 1, 2, complete=False)
    partial["token_coverage"]["total_tokens"]["subtotal"] = 7
    legacy = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    records = [
        _event_record(complete, "one"),
        _event_record(zero, "two"),
        _event_record(partial, "three"),
        {"usage": legacy},
    ]
    result = _token_usage_summary(records)
    assert result["total_tokens"]["count"] == 2
    assert result["total_tokens"]["mean"] == 5
    coverage = result["token_coverage"]["total_tokens"]
    assert coverage["complete_runs"] == 2
    assert coverage["eligible_runs"] == 4
    assert coverage["observed_attempts"] == 3
    assert coverage["attempted"] is None  # legacy attempt denominator unknown
    assert coverage["known_attempted"] == 4
    assert coverage["partial_observed_subtotal"] == 7


def test_legacy_positive_live_attempts_remain_lower_bound_not_token_completeness():
    legacy = {
        "source_mode": "controlled_live",
        "usage": {"provider_attempts": 3, "total_tokens": 0},
    }
    result = _token_summary_for_test(legacy)
    assert result["known_attempted"] == 3
    assert result["attempted"] is None
    assert result["complete_runs"] == 0
    legacy["usage"]["provider_attempts"] = 0
    assert _token_summary_for_test(legacy)["known_attempted"] == 0
    assert _token_summary_for_test(legacy)["attempted"] is None


def _token_summary_for_test(record):
    return _token_usage_summary([record])["token_coverage"]["total_tokens"]


def _captured_event_record(event_id, *, attempts=1, coverage_attempts=1, total=10):
    usage = _usage(4, 6, total, coverage_attempts, coverage_attempts, complete=True)
    usage["provider_attempts"] = attempts
    return {
        "usage": usage,
        "providers": [
            {
                "run_id": event_id,
                "input_tokens": 4,
                "output_tokens": 6,
                "total_tokens": total,
            }
        ],
    }


def test_runtime_duplicate_event_ids_across_records_do_not_count_twice():
    records = [_captured_event_record("same"), _captured_event_record("same")]
    result = _token_usage_summary(records)
    assert result["total_tokens"]["mean"] is None
    assert result["token_coverage"]["total_tokens"]["identity_incomplete"] is True


def test_missing_event_id_and_inconsistent_attempts_never_complete():
    record = _captured_event_record("")
    result = _token_usage_summary([record])
    assert result["total_tokens"]["mean"] is None
    record = _captured_event_record("evt", attempts=4)
    result = _token_usage_summary([record])
    assert result["total_tokens"]["mean"] is None


def test_different_event_ids_with_equal_values_remain_distinct():
    records = [_captured_event_record("a"), _captured_event_record("b")]
    result = _token_usage_summary(records)
    assert result["total_tokens"]["count"] == 2
    assert result["total_tokens"]["mean"] == 10
    assert result["token_coverage"]["total_tokens"]["attempted"] == 2


def test_judge_duplicate_or_missing_request_ids_never_complete():
    base = {
        "dimension": "graph_usefulness",
        "judge_provider": "fixture",
        "judge_model": "fixture",
        "rubric_version": "v1",
        "status": "success",
        "provider_call_attempted": True,
        "usage": _usage(1, 2, 3, 1, 1, complete=True) | {"provider_attempts": 1},
    }
    duplicate = _token_usage_summary(
        [
            base | {"observed_request_id": "same"},
            base | {"observed_request_id": "same"},
        ],
        judge=True,
    )
    assert duplicate["total_tokens"]["mean"] is None
    missing = _token_usage_summary([base], judge=True)
    assert missing["total_tokens"]["mean"] is None


def test_cross_record_duplicate_recovers_unique_event_subtotal_once():
    record1 = _captured_event_record("shared")
    record2 = _captured_event_record("shared")
    record1["providers"].append(
        {"run_id": "unique-a", "input_tokens": 2, "output_tokens": 3, "total_tokens": 5}
    )
    record2["providers"].append(
        {"run_id": "unique-b", "input_tokens": 3, "output_tokens": 4, "total_tokens": 7}
    )
    for record in (record1, record2):
        record["usage"]["provider_attempts"] = 2
        for entry in record["usage"]["token_coverage"].values():
            entry.update(attempted=2, observed=2)
    result = _token_usage_summary([record1, record2])
    coverage = result["token_coverage"]["total_tokens"]
    assert result["total_tokens"]["mean"] is None
    assert coverage["partial_observed_subtotal"] == 22  # shared 10 once + 5 + 7
    assert coverage["observed_attempts"] == 3
    assert coverage["attempted"] is None


def test_cross_record_conflicting_duplicate_excludes_only_conflicted_event():
    record1 = _captured_event_record("shared")
    record2 = _captured_event_record("shared")
    record2["providers"][0]["total_tokens"] = 11
    record1["providers"].append(
        {"run_id": "unique-a", "input_tokens": 2, "output_tokens": 3, "total_tokens": 5}
    )
    record2["providers"].append(
        {"run_id": "unique-b", "input_tokens": 3, "output_tokens": 4, "total_tokens": 7}
    )
    for record in (record1, record2):
        record["usage"]["provider_attempts"] = 2
        for entry in record["usage"]["token_coverage"].values():
            entry.update(attempted=2, observed=2)
    result = _token_usage_summary([record1, record2])
    coverage = result["token_coverage"]["total_tokens"]
    assert result["total_tokens"]["mean"] is None
    assert coverage["partial_observed_subtotal"] == 12
    assert coverage["observed_attempts"] == 2
    assert coverage["attempted"] is None


def test_judge_equal_duplicate_request_counts_once_and_reports_known_lower_bound():
    base = {
        "dimension": "graph_usefulness",
        "judge_provider": "fixture",
        "judge_model": "fixture",
        "rubric_version": "v1",
        "status": "success",
        "provider_call_attempted": True,
        "usage": _usage(1, 2, 3, 1, 1, complete=True),
        "observed_request_id": "same",
    }
    result = _token_usage_summary([base, dict(base)], judge=True)
    coverage = result["token_coverage"]["total_tokens"]
    assert result["total_tokens"]["mean"] is None
    assert coverage["partial_observed_subtotal"] == 3
    assert coverage["observed_attempts"] == 1
    assert coverage["known_attempted"] == 1
    assert coverage["attempted"] is None


def test_judge_conflicting_duplicate_request_excludes_ambiguous_usage():
    base = {
        "dimension": "graph_usefulness",
        "judge_provider": "fixture",
        "judge_model": "fixture",
        "rubric_version": "v1",
        "status": "success",
        "provider_call_attempted": True,
        "usage": _usage(1, 2, 3, 1, 1, complete=True),
        "observed_request_id": "same",
    }
    other = base | {"usage": _usage(1, 4, 5, 1, 1, complete=True)}
    result = _token_usage_summary([base, other], judge=True)
    coverage = result["token_coverage"]["total_tokens"]
    assert result["total_tokens"]["mean"] is None
    assert coverage["partial_observed_subtotal"] is None
    assert coverage["observed_attempts"] == 0
    assert coverage["known_attempted"] == 1
    assert coverage["attempted"] is None
