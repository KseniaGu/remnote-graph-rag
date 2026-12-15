"""Rehearse the saved Trial 2 pilot through an in-process OpenRouter fixture."""

import json
import os
import shutil
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import httpx
import pytest

from backend.evaluation import semantic_hosted
from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.semantic_pilot import main, project_semantic_report, run_pilot
from backend.evaluation.semantic_scoring import HOSTED_JUDGE
from backend.evaluation.semantic_transport import OPENROUTER_URL, SemanticTransferDenied
from tests.test_semantic_transport import KEY, _valid_reply

ROOT = Path(os.environ.get("WP3D_SEMANTIC_FIXTURES", "data/evaluation"))
DRAFT = ROOT / "wp3d-baseline-review/20261210-5g/semantic-pilot-draft"
SOURCE = (
    ROOT
    / "wp3d-baseline-execution/20261210-5g-proposed/trial-02"
    / "execution-evidence/trial-02"
)


@pytest.fixture
def pilot(tmp_path):
    if not (SOURCE / "manifest.json").is_file() or not DRAFT.is_dir():
        pytest.skip("private accepted Trial 2 archive is unavailable")
    return Pilot(tmp_path)


class Pilot:
    def __init__(self, path):
        self.path = path
        path.chmod(0o700)
        self.ledger = path / "account.json"
        self.output = path / "receipt.json"
        self.index = DRAFT / "payload_index.json"
        self.plan = DRAFT / "plan.json"
        index = json.loads(self.index.read_bytes())
        self.payloads = {
            row["payload_sha256"]: row for row in index["initial_requests"]
        }
        self.grant = path / "approval.json"
        now = datetime.now(UTC)
        self.approval = {
            "version": "wp3d-hosted-saved-semantic-v2",
            "execution": "mock",
            "issued_at": now.isoformat(),
            "expires_at": (now + timedelta(minutes=15)).isoformat(),
            "source_manifest_sha256": index["source_manifest_sha256"],
            "plan_sha256": index["plan_sha256"],
            "payload_index_sha256": sha256(self.index.read_bytes()).hexdigest(),
            "destination": OPENROUTER_URL,
            "route": "openrouter-qwen38-deepinfra-fp8",
            "dependent_rule": "wp3d-saved-faithfulness-verifier-v1",
            "dependent_slots": {
                row["turn"]: 24000
                for row in self.payloads.values()
                if row["slot"] == "extraction"
            },
            "ledger_path_sha256": content_sha256(str(self.ledger.resolve())),
            "privacy_receipt_sha256": "1" * 64,
            "billing_receipt_sha256": "2" * 64,
            "tokenizer_receipt_sha256": "3" * 64,
            "wire_preflight_sha256": "4" * 64,
            "key_sha256": sha256(KEY.encode()).hexdigest(),
            "quota": {
                "observed_at": now.isoformat(),
                "provider": "openrouter",
                "model": "qwen/qwen3.8-27b",
                "remaining_requests": 12,
                "demo_reserve": 0,
                "daily_batch_limit": 12,
            },
            "input_usd_per_token": ".00000015",
            "output_usd_per_token": ".000001875",
            "cost_ceiling_usd": ".20",
            "payloads": {
                digest: {"stage": row["slot"], "input_token_upper_bound": 24000}
                for digest, row in self.payloads.items()
            },
        }
        self.seen = []

    def reply(self, request):
        assert str(request.url) == OPENROUTER_URL
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        assert request.headers["X-OpenRouter-Metadata"] == "enabled"
        assert request.headers["X-OpenRouter-Cache"] == "false"
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]["properties"]
        row = self.payloads.get(sha256(request.content).hexdigest())
        stage = row["slot"] if row else "verification"
        self.seen.append(stage)
        assert self.state()["attempts"][-1]["status"] == "unreconciled"
        reason = "Synthetic fixture explanation."
        if "score" in schema:
            answer = {"score": 6.5, "reason": reason}
        elif "claims" in schema:
            payload = json.loads(body["messages"][-1]["content"])
            spans = [ident for ident, _ in payload["answer_spans"] if ident]
            answer = {
                "claims": [{"claim": "Synthetic claim", "answer_span_ids": spans}]
            }
        elif "verdict" in schema:
            answer = {"verdict": "met", "reason": reason}
        elif row:
            ids = schema["judgments"]["items"]["properties"]["essential_id"]["enum"]
            answer = {
                "judgments": [
                    {"essential_id": ident, "verdict": "met", "reason": reason}
                    for ident in ids
                ]
            }
        else:
            payload = json.loads(body["messages"][-1]["content"])
            ident = next(ident for ident, _ in payload["evidence"] if ident)
            answer = {
                "judgments": [
                    {
                        "group_id": group["group_id"],
                        "verdict": "supported",
                        "reason": reason,
                        "evidence_ids": [ident],
                    }
                    for group in payload["groups"]
                ]
            }
        response = _valid_reply()
        response["choices"][0]["message"]["content"] = json.dumps(answer)
        return httpx.Response(200, json=response)

    def state(self):
        return json.loads(self.ledger.read_bytes())["semantic_campaign"]

    def run(self, handler=None, *, source=SOURCE, expected=None):
        self.grant.write_text(json.dumps(self.approval))
        self.grant.chmod(0o600)
        with (self.path / "key").open("w+") as key:
            key.write(KEY + "\n")
            key.seek(0)
            return main(
                [
                    str(source),
                    str(self.plan),
                    str(self.output),
                    "--private-scratch",
                    str(self.path),
                    "--hosted-approval",
                    str(self.grant),
                    "--approval-sha256",
                    expected or content_sha256(self.approval),
                    "--payload-index",
                    str(self.index),
                    "--account-ledger",
                    str(self.ledger),
                    "--key-fd",
                    str(key.fileno()),
                ],
                transport=httpx.MockTransport(handler or self.reply),
            )


def test_complete_mocked_saved_case_pilot(pilot):
    pilot.run()
    report = json.loads(pilot.output.read_bytes())
    assert len(report["rows"]) == 10
    assert {row["dimension"] for row in report["rows"]} == {
        "faithfulness",
        "graph",
        "pedagogy",
        "relevance",
        "continuity",
        "completeness",
    }
    assert pilot.seen.count("direct") == 8
    assert pilot.seen.count("extraction") == pilot.seen.count("verification") == 2
    assert report["hosted_dispatches"] == 0
    assert all(row.get("raw_result") for row in report["rows"])
    assert all(
        row["raw_result"]["score"] == 6.5 and len(row["generation_sequences"]) == 1
        for row in report["rows"]
        if row["dimension"] in {"relevance", "pedagogy", "graph"}
    )
    assert all(
        row["raw_result"]["normalized_score"] == 1
        for row in report["rows"]
        if row["dimension"] == "faithfulness"
    )
    assert pilot.output.stat().st_mode & 0o777 == 0o600
    campaign = pilot.state()
    assert report["campaign_receipt_sha256"] == content_sha256(campaign["attempts"])
    assert all(
        path.stat().st_mode & 0o777 == 0o600
        for path in (
            pilot.ledger,
            pilot.ledger.with_suffix(".lock"),
            pilot.ledger.with_suffix(".claim"),
        )
    )
    projection = project_semantic_report(report)
    assert projection["judge_identity"] != report["route_candidate"]
    rendered = json.dumps(projection)
    assert all(
        secret not in rendered
        for secret in (
            "Synthetic fixture explanation",
            "Synthetic claim",
            "approval_sha256",
            KEY,
        )
    )
    with pytest.raises(ValueError, match="matching campaign receipt"):
        project_semantic_report({**report, "judge_identity": HOSTED_JUDGE})


def _interrupt_before_verifier(pilot, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(semantic_hosted, "_verification_request", interrupt)
        with pytest.raises(KeyboardInterrupt):
            pilot.run()
    assert pilot.seen == ["direct", "direct", "extraction"]
    parent = pilot.state()["attempts"][-1]
    assert parent["http_status"] == 200 and parent["status"] == "settled"
    assert parent["schema"] == "valid" and parent["accepted"]
    return parent


def test_resume_after_accepted_extraction_preserves_budget_and_parent(pilot):
    child = os.fork()
    if child == 0:
        semantic_hosted._verification_request = lambda *args, **kwargs: os._exit(73)
        try:
            pilot.run()
        finally:
            os._exit(74)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 73
    original = pilot.state()
    parent = original["attempts"][-1]
    assert len(original["attempts"]) == 3
    assert parent["schema"] == "valid" and parent["accepted"]
    pilot.run()
    receipts = pilot.state()["attempts"]
    assert pilot.seen[0] == "verification"
    assert len(pilot.seen) == 9 and len(receipts) == 12
    assert receipts[:3] == original["attempts"]
    assert receipts[3]["dependency"] == {
        **parent["accepted"],
        "parent_receipt_sha256": parent["seal"],
    }
    assert receipts[3]["sequence"] == 4
    assert sum(float(row["cost"]) for row in receipts) == pytest.approx(0.000012)
    with pytest.raises(SemanticTransferDenied):
        pilot.run()
    assert len(pilot.seen) == 9


@pytest.mark.parametrize(
    "change", ["raw", "rehashed_raw", "evidence", "foreign", "missing"]
)
def test_changed_or_missing_parent_cannot_resume(pilot, monkeypatch, change):
    _interrupt_before_verifier(pilot, monkeypatch)
    ledger = json.loads(pilot.ledger.read_bytes())
    receipts = ledger["semantic_campaign"]["attempts"]
    parent = receipts[-1]
    if change == "raw":
        parent["raw"] += " "
    elif change == "rehashed_raw":
        parsed = json.loads(parent["raw"])
        parsed["claims"][0]["claim"] += " altered"
        parent["raw"] = json.dumps(parsed)
        parent["response_sha256"] = sha256(parent["raw"].encode()).hexdigest()
        parent["seal"] = semantic_hosted._receipt_seal(parent)
    elif change == "evidence":
        parent["binding"]["registries"]["evidence_sha256"] = "0" * 64
        parent["seal"] = semantic_hosted._receipt_seal(parent)
    elif change == "foreign":
        parent["approval_sha256"] = "0" * 64
        parent["seal"] = semantic_hosted._receipt_seal(parent)
    else:
        receipts.pop()
    pilot.ledger.write_text(json.dumps(ledger))
    with pytest.raises(SemanticTransferDenied):
        pilot.run()
    assert len(pilot.seen) == 3


@pytest.mark.parametrize("change", ["payload", "indices", "missing"])
def test_unapproved_or_unresolved_verifier_never_sends(pilot, monkeypatch, change):
    _interrupt_before_verifier(pilot, monkeypatch)
    measure = semantic_hosted.HostedSemanticCampaign.measure_row

    def change_verifier(self, details, attempts, request):
        if request["method"].endswith("/verification"):
            if change == "missing":
                self.verifier = None
            else:
                request = {**request, "input": {**request["input"]}}
                if change == "payload":
                    request["input"]["evidence"] = []
                else:
                    claims = request["input"]["groups"]
                    request["input"]["groups"] = [
                        {**claims[0], "answer_span_ids": ["foreign"]}
                    ]
        return measure(self, details, attempts, request)

    monkeypatch.setattr(
        semantic_hosted.HostedSemanticCampaign, "measure_row", change_verifier
    )
    with pytest.raises(SemanticTransferDenied, match="authorized dependency"):
        pilot.run()
    assert len(pilot.seen) == 3


@pytest.mark.parametrize(
    "change",
    [
        "source",
        "observations",
        "plan",
        "index",
        "payload",
        "destination",
        "quota",
        "cost",
        "expired",
        "seal",
        "route",
        "live_from_mock",
    ],
)
def test_approval_scope_failures_send_nothing(pilot, change):
    source, expected = SOURCE, None
    if change in {"source", "observations"}:
        source = pilot.path / "source"
        shutil.copytree(SOURCE, source)
        name = "manifest.json" if change == "source" else "task_observations.json"
        with (source / name).open("ab") as file:
            file.write(b" ")
    elif change in {"plan", "index"}:
        attr = getattr(pilot, change)
        changed = pilot.path / attr.name
        changed.write_bytes(attr.read_bytes() + b" ")
        setattr(pilot, change, changed)
    elif change == "payload":
        digest, slot = pilot.approval["payloads"].popitem()
        pilot.approval["payloads"]["0" * len(digest)] = slot
    elif change == "destination":
        pilot.approval["destination"] = (
            "https://elsewhere.invalid/api/v1/chat/completions"
        )
    elif change == "quota":
        pilot.approval["quota"]["remaining_requests"] = 11
    elif change == "cost":
        pilot.approval["cost_ceiling_usd"] = ".01"
    elif change == "expired":
        pilot.approval["expires_at"] = (
            datetime.now(UTC) - timedelta(seconds=1)
        ).isoformat()
    elif change == "seal":
        expected = "0" * 64
    elif change == "route":
        pilot.approval["route"] = "other"
    else:
        pilot.approval["execution"] = "hosted"
    with pytest.raises(ValueError):
        pilot.run(source=source, expected=expected)
    assert not pilot.seen


@pytest.mark.parametrize(
    "failure, reason",
    [
        ("span", "invalid_answer_span_reference"),
        ("duplicate", "duplicate_extracted_claim"),
        ("empty", "no_material_claims_extracted"),
        ("oversized", "rendered_input_exceeds_envelope"),
    ],
)
def test_invalid_or_oversized_extraction_withholds_only_its_verifier(
    pilot, failure, reason
):
    def reply(request):
        response = pilot.reply(request)
        if pilot.seen == ["direct", "direct", "extraction"]:
            doc = response.json()
            message = doc["choices"][0]["message"]
            claims = json.loads(message["content"])["claims"]
            if failure == "span":
                claims[0]["answer_span_ids"] = ["foreign"]
            elif failure == "duplicate":
                claims.append(claims[0])
            elif failure == "oversized":
                claims[0]["claim"] = "An oversized material assertion. " * 120
            else:
                claims.clear()
            message["content"] = json.dumps({"claims": claims})
            return httpx.Response(200, json=doc)
        return response

    pilot.run(reply)
    assert pilot.seen.count("verification") == 1
    assert len(pilot.seen) == 11
    first = pilot.state()["attempts"][2]
    assert first["schema"] == "valid" and first["status"] == "settled"
    assert first["outcome"] == reason
    assert ("accepted" in first) == (failure == "oversized")


@pytest.mark.parametrize(
    "failure",
    [
        "interrupt",
        401,
        402,
        429,
        "cache",
        "unattested",
        "missing_endpoint",
        "missing_attempt",
        "missing_cost",
        "privacy",
    ],
)
def test_uncertain_dispatch_stops_and_cannot_be_repeated(pilot, failure):
    def reply(request):
        response = pilot.reply(request)
        if failure == "interrupt":
            raise KeyboardInterrupt
        if isinstance(failure, int):
            return httpx.Response(failure)
        if failure == "cache":
            response.headers["X-OpenRouter-Cache-Status"] = "HIT"
            return response
        doc = response.json()
        if failure == "unattested":
            doc.pop("openrouter_metadata")
        elif failure == "missing_endpoint":
            doc["openrouter_metadata"].pop("endpoint")
        elif failure == "missing_attempt":
            doc["openrouter_metadata"].pop("attempt")
        elif failure == "missing_cost":
            doc["usage"].pop("cost")
        else:
            doc["openrouter_metadata"]["zdr"] = False
        return httpx.Response(200, json=doc)

    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            pilot.run(reply)
    else:
        pilot.run(reply)
        pilot.output.unlink()
    state = pilot.state()
    assert state["attempts"][0]["status"] == "unreconciled"
    if isinstance(failure, int):
        assert state["attempts"][0]["http_status"] == failure
    if failure == "missing_cost":
        assert state["attempts"][0]["serving"]["generation_id"] == "synthetic-id"
        assert "cost" not in state["attempts"][0]["serving"]["usage"]
    assert float(state["attempts"][0]["reserved_usd"]) > 0
    pilot.run()
    assert pilot.state() == state
    assert pilot.seen == ["direct"]
    report = json.loads(pilot.output.read_bytes())
    assert report["campaign_reservations"] == 1
    assert report["http_responses"] == (0 if failure == "interrupt" else 1)
    assert report["campaign_status"] == "stopped"
    assert report["rows"][0]["reason"] == "semantic_dispatch_unreconciled"
    assert report["rows"][1]["reason"] == "semantic_campaign_stopped"


@pytest.mark.parametrize(
    "contradiction",
    [
        "endpoint",
        "upstream",
        "processing",
        "middleware",
        "server_tools",
        "cache_header",
    ],
)
def test_http_200_attestation_contradiction_stops_and_preserves_receipt(
    pilot, contradiction
):
    observed_attempt = {
        "status": 503 if contradiction == "upstream" else 200,
        "provider": "DeepInfra",
        "model": "qwen/qwen3.8-27b",
        "endpoint_slug": "alternate/fp8"
        if contradiction == "endpoint"
        else "deepinfra/fp8",
    }

    def reply(request):
        body = pilot.reply(request).json()
        body["openrouter_metadata"]["attempts"] = [observed_attempt]
        body["openrouter_metadata"]["zdr"] = True
        body["openrouter_metadata"]["data_collection"] = "deny"
        body["openrouter_metadata"]["debug"] = "unreviewed envelope field"
        if contradiction in {"processing", "middleware"}:
            body["openrouter_metadata"]["pipeline"] = [{"type": "response-cache"}]
        if contradiction in {"processing", "server_tools"}:
            body["usage"]["server_tool_use_details"] = {"web_search_requests": 1}
        headers = (
            {"X-OpenRouter-Cache-Status": "HIT"}
            if contradiction == "cache_header"
            else {}
        )
        return httpx.Response(200, json=body, headers=headers)

    pilot.run(reply)
    assert pilot.seen == ["direct"]
    report = json.loads(pilot.output.read_bytes())
    assert report["campaign_reservations"] == report["http_responses"] == 1
    assert report["campaign_status"] == "stopped"
    assert all("raw_result" not in row for row in report["rows"])
    (receipt,) = pilot.state()["attempts"]
    assert receipt["status"] == "unreconciled" and "cost" not in receipt
    serving = receipt["serving"]
    assert serving["generation_id"] == "synthetic-id"
    assert serving["routing"]["endpoint"] == "deepinfra/fp8"
    assert serving["routing"]["attempt"] == 1
    assert serving["routing"]["zdr"] is True
    assert serving["routing"]["data_collection"] == "deny"
    assert serving["routing_attempts"] == [observed_attempt]
    assert serving["usage"]["cost"] == 0.000001
    assert serving["response_cache_status"] == (
        "HIT" if contradiction == "cache_header" else None
    )
    assert serving["pipeline"] == (
        [{"type": "response-cache"}]
        if contradiction in {"processing", "middleware"}
        else None
    )
    assert serving["server_tool_use_present"] == (
        contradiction in {"processing", "server_tools"}
    )
    if serving["server_tool_use_present"]:
        assert serving["server_tool_usage"] == {"web_search_requests": 1}
    assert "unreviewed envelope field" not in json.dumps(receipt)
    assert "synthetic-id" not in json.dumps(project_semantic_report(report))
    pilot.output.unlink()
    pilot.run()
    assert pilot.seen == ["direct"]
    assert pilot.state()["attempts"] == [receipt]


@pytest.mark.parametrize(
    "output",
    [
        "truncated",
        "length_with_valid_json",
        "empty",
        "no_choice",
        "refusal",
        "unpaired_surrogate",
    ],
)
def test_accountable_unusable_extraction_settles_without_a_verifier_or_resend(
    pilot, output
):
    def reply(request):
        response = pilot.reply(request)
        if pilot.seen != ["direct", "direct", "extraction"]:
            return response
        body = response.json()
        choice = body["choices"][0]
        if output.startswith(("truncated", "length")):
            choice["finish_reason"] = "length"
            if output == "truncated":
                choice["message"]["content"] = '{"claims":['
        elif output == "empty":
            choice["message"]["content"] = None
            body["usage"].update(completion_tokens=0, total_tokens=123)
        elif output == "no_choice":
            body.pop("choices")
        elif output == "unpaired_surrogate":
            choice["message"]["content"] = "\ud800"
        else:
            choice["message"]["refusal"] = "synthetic refusal"
        return httpx.Response(200, content=json.dumps(body).encode())

    pilot.run(reply)
    receipt = pilot.state()["attempts"][2]
    assert receipt["status"] == "settled"
    assert receipt["cost"] == "0.000001"
    assert receipt["schema"] == "invalid" and "accepted" not in receipt
    assert receipt["serving"]["generation_id"] == "synthetic-id"
    assert receipt["response_sha256"] == sha256(receipt["raw"].encode()).hexdigest()
    if output == "truncated":
        assert receipt["raw"] == '{"claims":['
        assert receipt["serving"]["finish_reason"] == "length"
    assert pilot.seen[:5] == [
        "direct",
        "direct",
        "extraction",
        "extraction",
        "verification",
    ]
    assert pilot.seen[5:] == ["direct"] * 6
    report = json.loads(pilot.output.read_bytes())
    assert report["campaign_status"] == "finished"
    assert report["campaign_reservations"] == report["http_responses"] == 11
    assert report["rows"][2]["reason"] == "invalid_response"
    assert "raw_result" not in report["rows"][2]
    pilot.output.unlink()
    pilot.run()
    assert len(pilot.seen) == 11
    assert pilot.state()["attempts"][2] == receipt


def test_absent_optional_echoes_and_cache_header_remain_unavailable(pilot):
    def reply(request):
        body = pilot.reply(request).json()
        body["openrouter_metadata"]["pipeline"] = [{"type": "guardrail"}]
        body["usage"]["prompt_tokens_details"] = {"cached_tokens": 20}
        return httpx.Response(200, json=body)

    pilot.run(reply)
    report = json.loads(pilot.output.read_bytes())
    assert report["campaign_reservations"] == report["http_responses"] == 12
    for receipt in report["attempts"]:
        serving = receipt["serving"]
        assert serving["routing"]["zdr"] is None
        assert serving["routing"]["data_collection"] is None
        assert serving["response_cache_status"] is None
        assert serving["prompt_cache_usage"] == {"cached_tokens": 20}
        assert receipt["status"] == "settled" and receipt["schema"] == "valid"


def test_resume_preserves_settlement_before_output_validation(pilot, monkeypatch):
    def reply(request):
        response = pilot.reply(request)
        if pilot.seen != ["direct", "direct", "extraction"]:
            return response
        body = response.json()
        body["choices"][0]["finish_reason"] = "length"
        return httpx.Response(200, json=body)

    validate = semantic_hosted.HostedSemanticCampaign._validated_output

    def interrupt(raw, schema, receipt, checkpoint):
        if receipt["stage"] == "extraction":
            raise KeyboardInterrupt
        return validate(raw, schema, receipt, checkpoint)

    with monkeypatch.context() as patch:
        patch.setattr(
            semantic_hosted.HostedSemanticCampaign,
            "_validated_output",
            staticmethod(interrupt),
        )
        with pytest.raises(KeyboardInterrupt):
            pilot.run(reply)
    original = pilot.state()["attempts"]
    assert len(original) == 3 and original[2]["status"] == "settled"
    assert original[2]["cost"] == "0.000001"
    assert "schema" not in original[2]
    pilot.run()
    assert pilot.seen[:5] == [
        "direct",
        "direct",
        "extraction",
        "extraction",
        "verification",
    ]
    assert pilot.seen[5:] == ["direct"] * 6
    resumed = pilot.state()["attempts"]
    assert resumed[:2] == original[:2]
    assert resumed[2]["response_sha256"] == original[2]["response_sha256"]
    assert resumed[2]["cost"] == original[2]["cost"]
    assert resumed[2]["schema"] == "invalid" and "accepted" not in resumed[2]


@pytest.mark.parametrize("v2", [False, True])
def test_historical_semantic_receipt_replays(v2):
    source = ROOT / "wp3d-semantic-offline.HyXMdD6o"
    v2_path = ROOT / "wp3d-semantic-v2-offline.rdv8ePDN"
    run = v2_path if v2 else source
    if not (run / "receipt.json").exists():
        pytest.skip("private historical semantic receipts are unavailable")

    def load(path):
        return json.loads(path.read_bytes())

    replay = run_pilot(
        source / "combined",
        load(run / "plan.json"),
        load(run / "fixture-responses.json"),
        use_geval=v2,
        audits=load(run / "fixture-owner-audit.json") if v2 else None,
    )
    expected = load(
        v2_path / ("receipt.json" if v2 else "v1-replay-on-corrected-source.json")
    )
    for field in ("evaluator_source_sha256", "scoring_source_sha256"):
        replay.pop(field, None)
        expected.pop(field, None)
    assert content_sha256(replay) == content_sha256(expected)
