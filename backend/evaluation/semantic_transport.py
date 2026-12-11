"""Conditional Qwen judge transport with exact-byte offline rehearsals."""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from math import isfinite
from time import monotonic

import httpx

from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.private_review import _sensitive
from backend.evaluation.semantic_pilot import (
    ENDPOINT,
    MAX_GENERATIONS,
    MAX_INPUT,
    MAX_OUTPUT,
    MODEL,
    Withheld,
    _fixture_bound,
    _json,
    _parse_reply,
    _render,
    _unique_pairs,
)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ROUTE_HEADERS = {
    "X-OpenRouter-Metadata": "enabled",
    "X-OpenRouter-Cache": "false",
}
MAX_RESPONSE_BYTES = 64 * 1024
ALLOWED_CACHE_STATUS = (None, "BYPASS", "DISABLED")
OBSERVED_MODELS = (MODEL, "qwen/qwen3.8-27b-20260814")
# Exact DeepInfra FP8 registry and strict-ZDR projection from the reviewed preflight.
FP8_REGISTRY_SHA256 = "0196fab43a6230550b1d6c67d62a14effb4e492a8c2b629c4995c45cbc5b4b93"


class SemanticTransferDenied(ValueError):
    """The reviewed semantic transfer boundary did not authorize dispatch."""


def _digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _amount(value):
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise SemanticTransferDenied("verified monetary bound is unavailable") from exc
    if not amount.is_finite() or amount < 0:
        raise SemanticTransferDenied("verified monetary bound is unavailable")
    return amount


def openrouter_body(wire):
    """Render the approved fixed route and shared structured-score wire schema."""
    return _json(
        {
            "model": MODEL,
            "messages": wire["messages"],
            "temperature": 0,
            "seed": 42,
            "max_tokens": MAX_OUTPUT,
            "stream": False,
            "plugins": [],
            "provider": {
                "only": [ENDPOINT],
                "allow_fallbacks": False,
                "require_parameters": True,
                "data_collection": "deny",
                "zdr": True,
            },
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "wp3d_judgment_v2",
                    "strict": True,
                    "schema": wire["schema"],
                },
            },
            "reasoning": {"effort": "none", "exclude": True},
        }
    ).encode()


class _GuardedSemanticTransport:
    """Validate a sealed grant and dispatch only reserved evaluator requests."""

    approval_version = "wp3d-exact-semantic-transfer-v1"
    approval_fields = frozenset()

    def __init__(
        self,
        approval,
        expected_sha256,
        *,
        key,
        guard,
        source_manifest_sha256,
        plan_sha256,
        transport,
    ):
        evidence = (
            "source_manifest_sha256",
            "plan_sha256",
            "privacy_receipt_sha256",
            "billing_receipt_sha256",
            "tokenizer_receipt_sha256",
            "key_sha256",
        )
        fields = {
            "version",
            "expires_at",
            "input_usd_per_token",
            "output_usd_per_token",
            "cost_ceiling_usd",
            "payloads",
            *evidence,
            *self.approval_fields,
        }
        if (
            not isinstance(approval, dict)
            or approval.keys() - {"endpoint_registry_sha256"} != fields
            or (
                "endpoint_registry_sha256" in approval
                and approval["endpoint_registry_sha256"] != FP8_REGISTRY_SHA256
            )
            or not _digest(expected_sha256)
            or content_sha256(approval) != expected_sha256
            or approval["version"] != self.approval_version
            or not all(_digest(approval[field]) for field in evidence)
            or approval["source_manifest_sha256"] != source_manifest_sha256
            or approval["plan_sha256"] != plan_sha256
            or not isinstance(key, str)
            or not key
            or key != key.strip()
            or approval["key_sha256"] != sha256(key.encode()).hexdigest()
            or not guard.active
            or guard.attempts
            or guard.max_attempts > MAX_GENERATIONS
            or guard.fixed_provider != ENDPOINT
            or transport is None
        ):
            raise SemanticTransferDenied(
                "semantic approval, source, key or guard is invalid"
            )
        try:
            deadline = datetime.fromisoformat(approval["expires_at"])
            if not timedelta(0) < deadline - datetime.now(UTC) <= timedelta(minutes=30):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise SemanticTransferDenied("semantic approval window is invalid") from exc
        prices = tuple(
            _amount(approval[field])
            for field in ("input_usd_per_token", "output_usd_per_token")
        )
        ceiling = _amount(approval["cost_ceiling_usd"])
        if not 0 < ceiling <= Decimal(".20"):
            raise SemanticTransferDenied("semantic campaign ceiling is invalid")
        self.slots = self._slots(
            approval["payloads"], prices, ceiling, guard.max_attempts
        )
        self.approval_sha256 = expected_sha256
        self.endpoint_registry_sha256 = approval.get("endpoint_registry_sha256")
        self.ceiling = ceiling
        self.prices = prices
        self.deadline = deadline
        self.started = monotonic()
        self._key = key
        self._transport = transport
        self.guard = guard
        self.stopped = False

    @staticmethod
    def _slots(payloads, prices, ceiling, attempt_ceiling):
        if not isinstance(payloads, dict) or not 1 <= len(payloads) <= attempt_ceiling:
            raise SemanticTransferDenied("sealed payload allocations are invalid")
        slots = {}
        total = Decimal(0)
        for digest, row in payloads.items():
            fields = {"input_token_upper_bound", "stage"}
            if isinstance(row, dict) and row.get("stage") == "verification":
                fields |= {"extraction_payload_sha256", "extraction_response_sha256"}
            if (
                not _digest(digest)
                or not isinstance(row, dict)
                or row.keys() != fields
                or row["stage"] not in {"direct", "extraction", "verification"}
                or type(row["input_token_upper_bound"]) is not int
                or not 1 <= row["input_token_upper_bound"] <= MAX_INPUT
                or any(
                    not _digest(row[key]) for key in fields if key.endswith("_sha256")
                )
            ):
                raise SemanticTransferDenied("sealed payload slot is invalid")
            worst = row["input_token_upper_bound"] * prices[0] + MAX_OUTPUT * prices[1]
            slots[digest] = {**row, "cost_ceiling": worst, "prices": prices}
            total += worst
        if total > ceiling:
            raise SemanticTransferDenied(
                "campaign would exceed the approved cost ceiling"
            )
        return slots

    async def _post(self, body, seconds, record_http):
        async with (
            asyncio.timeout(seconds),
            httpx.AsyncClient(
                transport=self._transport,
                trust_env=False,
                follow_redirects=False,
                timeout=seconds,
            ) as client,
        ):
            async with client.stream(
                "POST",
                OPENROUTER_URL,
                content=body,
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Content-Type": "application/json",
                    **ROUTE_HEADERS,
                },
            ) as response:
                cache_status = response.headers.get("X-OpenRouter-Cache-Status")
                record_http(response.status_code, cache_status)
                if response.status_code != 200:
                    raise SemanticTransferDenied(f"HTTP {response.status_code}")
                received = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(received) + len(chunk) > MAX_RESPONSE_BYTES:
                        raise SemanticTransferDenied("response size exceeded")
                    received.extend(chunk)
            if self._key.encode() in received:
                raise SemanticTransferDenied("hosted response rejected")
            document = httpx.Response(200, content=bytes(received)).json(
                object_pairs_hook=_unique_pairs
            )
            return document, cache_status

    def _observed_value(self, value):
        if value is None or type(value) in (bool, int):
            return value
        if type(value) is float and isfinite(value):
            return value
        if (
            isinstance(value, str)
            and re.fullmatch(r"[A-Za-z0-9_./:| +%,-]{1,160}", value)
            and self._key not in value
            and not _sensitive(value)
        ):
            return value
        return "<invalid or redacted>"

    def _validate_response(self, document, slot, serving, cache_status, verified_pin):
        """Retain bounded wire observations and validate route and billing."""

        def mapping(value):
            return value if isinstance(value, dict) else {}

        def fields(source, *keys):
            return {
                key: self._observed_value(source[key]) for key in keys if key in source
            }

        metadata = mapping(document.get("openrouter_metadata"))
        usage = mapping(document.get("usage"))
        endpoints = metadata.get("endpoints")
        available = mapping(endpoints).get("available")
        selected = (
            [item for item in available if mapping(item).get("selected") is True]
            if isinstance(available, list)
            else []
        )
        recorded_attempts = metadata.get("attempts")
        routing_attempts = (
            [mapping(item) for item in recorded_attempts]
            if isinstance(recorded_attempts, list)
            else []
        )
        pipeline = metadata.get("pipeline")
        server_tools = usage.get("server_tool_use_details")
        server_tool_use = bool(
            any(mapping(server_tools).values()) or usage.get("deferred_tools_details")
        )
        choices = document.get("choices")
        choices = (
            [mapping(item) for item in choices] if isinstance(choices, list) else []
        )
        choice = choices[0] if len(choices) == 1 else {}
        message = mapping(choice.get("message"))
        completion_details = usage.get("completion_tokens_details")
        reason_usage = mapping(completion_details)
        # Match the archived WP3C receipt allowlists. A projection never copies raw
        # middleware, tool payloads, errors, or reasoning content.
        route_fields = (
            "provider",
            "model",
            "tag",
            "endpoint_slug",
            "status",
            "service_tier",
        )
        serving.update(
            generation_id=self._observed_value(document.get("id")),
            model=self._observed_value(document.get("model")),
            provider=self._observed_value(document.get("provider")),
            routing={
                "zdr": self._observed_value(metadata.get("zdr")),
                "data_collection": self._observed_value(
                    metadata.get("data_collection")
                ),
                **fields(
                    metadata, "endpoint", "endpoint_slug", "attempt", "is_byok", "model"
                ),
            },
            selected_endpoints=[fields(item, *route_fields) for item in selected],
            routing_attempt_count=len(routing_attempts),
            routing_attempts=(
                [fields(item, *route_fields) for item in routing_attempts]
                if isinstance(recorded_attempts, list)
                else self._observed_value(recorded_attempts)
            ),
            pipeline=(
                [fields(mapping(step), "type") for step in pipeline]
                if isinstance(pipeline, list)
                else self._observed_value(pipeline)
            ),
            usage=fields(
                usage,
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "cost",
                "is_byok",
            ),
            reasoning_usage=fields(reason_usage, "reasoning_tokens"),
            prompt_cache_usage=fields(
                mapping(usage.get("prompt_tokens_details")),
                "cached_tokens",
                "cache_write_tokens",
            ),
            server_tool_use_present=server_tool_use,
            server_tool_usage=fields(mapping(server_tools), "web_search_requests"),
            finish_reason=self._observed_value(choice.get("finish_reason")),
            native_finish_reason=self._observed_value(
                choice.get("native_finish_reason")
            ),
        )
        observed = {metadata.get("endpoint"), metadata.get("endpoint_slug")}
        for item in (*selected, *routing_attempts):
            observed.update((item.get("tag"), item.get("endpoint_slug")))
        observed.discard(None)
        allowed_providers = ("DeepInfra", ENDPOINT)
        inferred = (
            not observed
            and verified_pin
            and any(
                item.get("provider") in allowed_providers
                and item.get("model") in OBSERVED_MODELS
                for item in (*selected, *routing_attempts)
            )
        )
        serving.update(
            observed_endpoint_slug=(
                self._observed_value(next(iter(observed)))
                if len(observed) == 1
                else None
            ),
            endpoint_verified_by=None,
        )
        if (
            document.get("model") not in OBSERVED_MODELS
            or document.get("provider") not in allowed_providers
            or (observed != {ENDPOINT} and not inferred)
            or cache_status not in ALLOWED_CACHE_STATUS
            or metadata.get("zdr", True) is not True
            or metadata.get("data_collection", "deny") != "deny"
            or metadata.get("model", MODEL) not in OBSERVED_MODELS
            or type(metadata.get("attempt")) is not int
            or metadata["attempt"] != 1
            or metadata.get("is_byok") is not False
            or (endpoints is not None and not isinstance(endpoints, dict))
            or (available is not None and not isinstance(available, list))
            or len(selected) > 1
            or any(
                item.get("provider") not in (None, *allowed_providers)
                or item.get("model") not in (None, *OBSERVED_MODELS)
                for item in selected
            )
            or (
                recorded_attempts is not None
                and (
                    len(routing_attempts) != 1
                    or any(
                        item.get("provider") not in allowed_providers
                        or item.get("model") not in OBSERVED_MODELS
                        or type(item.get("status")) is not int
                        or item["status"] != 200
                        for item in routing_attempts
                    )
                )
            )
            or (
                pipeline is not None
                and (
                    not isinstance(pipeline, list)
                    or any(
                        mapping(step).get("type") != "guardrail" for step in pipeline
                    )
                )
            )
            or server_tool_use
            or (server_tools is not None and not isinstance(server_tools, dict))
            or document.get("error")
            or any(
                row.get("error")
                or any(
                    mapping(row.get("message")).get(field)
                    for field in (
                        "reasoning",
                        "reasoning_details",
                        "thinking",
                        "tool_calls",
                        "function_call",
                    )
                )
                for row in choices
            )
            or (
                "completion_tokens_details" in usage
                and not isinstance(completion_details, dict)
            )
            or reason_usage.get("reasoning_tokens", 0) != 0
        ):
            raise SemanticTransferDenied("contradictory or missing serving evidence")
        serving["endpoint_verified_by"] = (
            "pinned_request_verified_registry_matched_identity"
            if inferred
            else "explicit"
        )
        if inferred:
            serving["endpoint_registry_sha256"] = self.endpoint_registry_sha256
        raw = message.get("content")
        tokens_in, tokens_out = (
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )
        cost = _amount(usage.get("cost"))
        input_rate, output_rate = slot["prices"]
        if (
            type(tokens_in) is not int
            or not 1 <= tokens_in <= slot["input_token_upper_bound"]
            or type(tokens_out) is not int
            or not 0 <= tokens_out <= MAX_OUTPUT
            or (tokens_out == 0 and bool(raw))
            or type(usage.get("total_tokens")) is not int
            or usage["total_tokens"] != tokens_in + tokens_out
            or usage.get("is_byok", False) is not False
            or cost
            > min(
                slot["cost_ceiling"], tokens_in * input_rate + tokens_out * output_rate
            )
        ):
            raise SemanticTransferDenied("contradictory or missing accounting evidence")
        return choice, message, str(cost)

    def _remaining(self):
        remaining = min(
            120,
            1800 - (monotonic() - self.started),
            (self.deadline - datetime.now(UTC)).total_seconds(),
        )
        if remaining <= 0:
            self.stopped = True
            raise SemanticTransferDenied(
                "semantic transport is stopped at its deadline"
            )
        return remaining

    def _dispatch(self, body, schema, slot, receipt, seconds, checkpoint=lambda: None):
        """Settle a reserved send before applying the evaluator's output schema."""

        def record_http(status, cache_status):
            receipt["http_status"] = status
            receipt["serving"] = {
                "response_cache_status": self._observed_value(cache_status)
            }
            checkpoint()

        try:
            verified_pin = False
            if self.endpoint_registry_sha256:
                # Check the actual dispatched bytes, including direct sealed callers.
                request = httpx.Response(200, content=body).json(
                    object_pairs_hook=_unique_pairs
                )
                provider = request["provider"]
                verified_pin = (
                    request["model"] == MODEL
                    and provider.get("only") == [ENDPOINT]
                    and provider.get("allow_fallbacks") is False
                    and provider.get("require_parameters") is True
                    and provider.get("zdr") is True
                    and provider.get("data_collection") == "deny"
                )
            response, cache_status = asyncio.run(self._post(body, seconds, record_http))
            choice, message, cost = self._validate_response(
                response, slot, receipt["serving"], cache_status, verified_pin
            )
            content = message.get("content")
            raw = content if isinstance(content, str) else ""
            if self._key in raw:
                raise SemanticTransferDenied("hosted response rejected")
        except (
            TimeoutError,
            httpx.HTTPError,
            AttributeError,
            KeyError,
            RecursionError,
            TypeError,
            ValueError,
        ) as exc:
            self.stopped = True
            checkpoint()
            raise SemanticTransferDenied(
                "semantic transport is stopped after unverified dispatch"
            ) from exc
        try:
            response_digest = sha256(raw.encode()).hexdigest()
        except UnicodeEncodeError:
            # An unpaired surrogate is invalid output even if the gateway billed it.
            raw = ""
            response_digest = sha256(b"").hexdigest()
        receipt.update(
            raw=raw,
            cost=cost,
            status="settled",
            response_sha256=response_digest,
            output_eligible=bool(raw.strip())
            and choice.get("finish_reason") == "stop"
            and choice.get("native_finish_reason") != "length"
            and not message.get("refusal"),
        )
        checkpoint()
        return self._validated_output(raw, schema, receipt, checkpoint)

    @staticmethod
    def _validated_output(raw, schema, receipt, checkpoint):
        parsed = None
        try:
            if receipt.get("output_eligible") is False:
                raise Withheld("invalid_response")
            parsed = _parse_reply(raw, schema)
        finally:
            receipt["schema"] = "valid" if parsed is not None else "invalid"
            checkpoint()
        return parsed


class SealedSemanticTransport(_GuardedSemanticTransport):
    """The original exact-byte adapter, including separately sealed dependencies."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attempts = {}

    def measure(self, request):
        """Apply the scheduled renderer and schema on the guarded custom-model path."""
        stage = request["method"].partition("/")[2] or "direct"
        return _render(
            request, lambda wire: self.generate(wire, stage=stage), use_geval=True
        )

    def generate(self, wire, *, stage="direct"):
        if self.stopped:
            raise SemanticTransferDenied("semantic transport is stopped")
        _fixture_bound(wire)
        body = openrouter_body(wire)
        digest = sha256(body).hexdigest()
        slot = self.slots.get(digest)
        if slot is None or slot["stage"] != stage:
            raise SemanticTransferDenied("exact semantic payload not authorized")
        if digest in self.attempts:
            raise SemanticTransferDenied("semantic payload already reserved")
        if stage == "verification":
            extraction = self.attempts.get(slot["extraction_payload_sha256"], {})
            if (
                extraction.get("stage") != "extraction"
                or extraction.get("schema") != "valid"
                or extraction.get("response_sha256")
                != slot["extraction_response_sha256"]
            ):
                raise SemanticTransferDenied(
                    "dependent verifier lacks its sealed extraction dependency"
                )
        remaining = self._remaining()
        self.guard.reserve("judge", provider="openrouter", model=MODEL)
        receipt = {
            "sequence": self.guard.attempts,
            "stage": stage,
            "status": "unreconciled",
        }
        self.attempts[digest] = receipt
        return self._dispatch(body, wire["schema"], slot, receipt, remaining)
