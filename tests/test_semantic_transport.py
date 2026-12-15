"""The candidate hosted route is exercised only with in-process HTTP fixtures."""

import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import httpx
import pytest

from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.request_guard import EvaluationGuard
from backend.evaluation.semantic_pilot import MODEL, _steps_request, _structured_wire
from backend.evaluation.semantic_transport import (
    OPENROUTER_URL,
    SealedSemanticTransport,
    SemanticTransferDenied,
    openrouter_body,
)

KEY = "synthetic-local-key"


def _payload():
    return _structured_wire(
        _steps_request(
            "relevance",
            {"question": "Which color?", "answer": "Blue."},
            continuous=True,
        )
    )


def _approval(wire):
    body = openrouter_body(wire)
    return {
        "version": "wp3d-exact-semantic-transfer-v1",
        "source_manifest_sha256": "1" * 64,
        "plan_sha256": "2" * 64,
        "privacy_receipt_sha256": "3" * 64,
        "billing_receipt_sha256": "4" * 64,
        "tokenizer_receipt_sha256": "5" * 64,
        "key_sha256": sha256(KEY.encode()).hexdigest(),
        "expires_at": (datetime.now(UTC) + timedelta(minutes=15)).isoformat(),
        "input_usd_per_token": ".00000015",
        "output_usd_per_token": ".000001875",
        "cost_ceiling_usd": ".20",
        "payloads": {
            sha256(body).hexdigest(): {
                "input_token_upper_bound": 4000,
                "stage": "direct",
            }
        },
    }


def _account(tmp_path):
    return EvaluationGuard(
        tmp_path / "offline-quota.json",
        quota={
            "observed_at": datetime.now(UTC).isoformat(),
            "provider": "openrouter",
            "model": MODEL,
            "remaining_requests": 12,
            "demo_reserve": 0,
            "daily_batch_limit": 12,
        },
        max_attempts=12,
        fixed_provider="deepinfra/fp8",
    )


def _adapter(authorization, guard, transport):
    return SealedSemanticTransport(
        authorization,
        content_sha256(authorization),
        key=KEY,
        guard=guard,
        source_manifest_sha256="1" * 64,
        plan_sha256="2" * 64,
        transport=httpx.MockTransport(transport),
    )


@pytest.mark.parametrize(
    "case,expected",
    [
        ("dated_without_slug", "pinned_request_verified_registry_matched_identity"),
        ("explicit", "explicit"),
        ("unknown_revision", None),
        ("wrong_endpoint", None),
        ("wrong_provider", None),
        ("missing_registry", None),
        ("missing_selected_identity", None),
        ("ambiguous_selection", None),
    ],
)
def test_serving_identity_uses_only_the_reviewed_alias_and_route_evidence(
    tmp_path, case, expected
):
    wire = _payload()
    approval = _approval(wire)
    if case not in {"explicit", "missing_registry"}:
        approval["endpoint_registry_sha256"] = (
            "0196fab43a6230550b1d6c67d62a14effb4e492a8c2b629c4995c45cbc5b4b93"
        )
    alias = "qwen/qwen3.8-27b-20260814"

    def fake(_):
        response = _valid_reply()
        metadata = response["openrouter_metadata"]
        metadata.pop("endpoint")
        selected = {
            "selected": True,
            "provider": "Other" if case == "wrong_provider" else "DeepInfra",
            "model": alias + "0" if case == "unknown_revision" else alias,
        }
        if case == "missing_selected_identity":
            selected.pop("model")
        if case in {"explicit", "wrong_endpoint"}:
            selected["tag"] = (
                "deepinfra/fp8" if case == "explicit" else "deepinfra/bf16"
            )
        metadata["endpoints"] = {
            "available": [selected, selected]
            if case == "ambiguous_selection"
            else [selected],
        }
        return httpx.Response(200, json=response)

    with _account(tmp_path) as guard:
        adapter = _adapter(approval, guard, fake)
        if expected is None:
            with pytest.raises(SemanticTransferDenied, match="stopped"):
                adapter.generate(wire)
        else:
            assert adapter.generate(wire)["score"] == 6.5
        receipt = next(iter(adapter.attempts.values()))
        assert receipt["status"] == ("settled" if expected else "unreconciled")
        assert receipt["serving"]["endpoint_verified_by"] == expected
        assert receipt["serving"]["observed_endpoint_slug"] == {
            "explicit": "deepinfra/fp8",
            "wrong_endpoint": "deepinfra/bf16",
        }.get(case)
        if case not in {"unknown_revision", "missing_selected_identity"}:
            assert receipt["serving"]["selected_endpoints"][0]["model"] == alias


def test_unreviewed_registry_digest_cannot_enable_endpoint_inference(tmp_path):
    approval = _approval(_payload())
    approval["endpoint_registry_sha256"] = "0" * 64
    with _account(tmp_path) as guard:
        with pytest.raises(SemanticTransferDenied, match="approval"):
            _adapter(approval, guard, lambda _: pytest.fail("unapproved dispatch"))
        assert guard.attempts == 0


def _valid_reply():
    return {
        "id": "synthetic-id",
        "model": MODEL,
        "provider": "DeepInfra",
        "openrouter_metadata": {
            "attempt": 1,
            "is_byok": False,
            "endpoint": "deepinfra/fp8",
        },
        "usage": {
            "prompt_tokens": 123,
            "completion_tokens": 8,
            "total_tokens": 131,
            "cost": 0.000001,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": '{"score":6.5,"reason":"Some task detail is omitted."}'
                },
            }
        ],
    }


def test_exact_wire_is_reserved_and_validated_before_local_response(tmp_path):
    wire = _payload()
    seen = []

    def fake(request):
        seen.append(request)
        assert guard.attempts == 1
        assert str(request.url) == OPENROUTER_URL
        assert request.method == "POST"
        payload = json.loads(request.content)
        assert payload["provider"] == {
            "only": ["deepinfra/fp8"],
            "allow_fallbacks": False,
            "require_parameters": True,
            "data_collection": "deny",
            "zdr": True,
        }
        return httpx.Response(200, json=_valid_reply())

    with _account(tmp_path) as guard:
        adapter = _adapter(_approval(wire), guard, fake)
        assert adapter.generate(wire)["score"] == 6.5
        with pytest.raises(SemanticTransferDenied, match="already reserved"):
            adapter.generate(wire)
        assert guard.attempts == len(seen) == 1


@pytest.mark.parametrize("status", [302, 429])
def test_route_denial_stops_later_requests_and_preserves_reservation(tmp_path, status):
    wire = _payload()
    seen = []

    def fake(request):
        seen.append(request)
        return httpx.Response(
            status, headers={"Location": "https://unapproved.invalid"}
        )

    with _account(tmp_path) as guard:
        adapter = _adapter(_approval(wire), guard, fake)
        changed = {
            **wire,
            "messages": [{"role": "user", "content": "Unapproved content"}],
        }
        with pytest.raises(SemanticTransferDenied, match="not authorized"):
            adapter.generate(changed)
        assert guard.attempts == 0
        with pytest.raises(SemanticTransferDenied, match="stopped"):
            adapter.generate(wire)
        assert guard.attempts == len(seen) == 1
        with pytest.raises(SemanticTransferDenied, match="stopped"):
            adapter.generate(wire)
        assert len(seen) == 1


def test_cap_unauthorized_dependent_verifier_before_send(tmp_path):
    wire = _payload()
    grant = _approval(wire)
    slot = next(iter(grant["payloads"].values()))
    slot.update(
        stage="verification",
        extraction_payload_sha256="a" * 64,
        extraction_response_sha256="b" * 64,
    )
    with _account(tmp_path) as guard:
        adapter = _adapter(
            grant, guard, lambda _: pytest.fail("unapproved HTTP dispatch")
        )
        with pytest.raises(SemanticTransferDenied, match="dependency"):
            adapter.generate(wire, stage="verification")
        assert guard.attempts == 0


@pytest.mark.parametrize(
    "failure", ["contradictory_endpoint", "unknown_cost", "oversized_usage"]
)
def test_hosted_receipt_stops_on_unverified_route_or_usage(tmp_path, failure):
    wire = _payload()

    def fake(_):
        result = _valid_reply()
        if failure == "contradictory_endpoint":
            result["openrouter_metadata"]["attempts"] = [{"endpoint_slug": "alternate"}]
        elif failure == "unknown_cost":
            result["usage"].pop("cost")
        else:
            result["usage"]["prompt_tokens"] = 4001
        return httpx.Response(200, json=result)

    with _account(tmp_path) as guard:
        adapter = _adapter(_approval(wire), guard, fake)
        with pytest.raises(SemanticTransferDenied, match="stopped"):
            adapter.generate(wire)
        assert guard.attempts == 1
        assert next(iter(adapter.attempts.values()))["status"] == "unreconciled"
