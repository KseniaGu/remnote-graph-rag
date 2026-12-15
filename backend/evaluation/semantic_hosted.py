"""Authorize and resume the single saved Trial 2 semantic campaign."""

import json
import os
import stat
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256

import httpx

from backend.evaluation.evaluation_reporting import (
    content_sha256,
    require_private_evaluation_output,
)
from backend.evaluation.request_guard import (
    EvaluationGuard,
    EvaluationGuardExceeded,
    EvaluationGuardUnavailable,
)
from backend.evaluation.semantic_pilot import (
    ENDPOINT,
    MAX_GENERATIONS,
    MAX_INPUT,
    MAX_OUTPUT,
    MODEL,
    ROUTE,
    Withheld,
    _faithfulness_registries,
    _fixture_bound,
    _grade,
    _method,
    _parse_reply,
    _plan_rows,
    _prepare_case,
    _render,
    _unique_pairs,
    _validate_extraction,
    _verification_request,
    run_pilot,
)
from backend.evaluation.semantic_scoring import HOSTED_JUDGE, VERSION
from backend.evaluation.semantic_transport import (
    OPENROUTER_URL,
    SemanticTransferDenied,
    _amount,
    _digest,
    _GuardedSemanticTransport,
    openrouter_body,
)

MANIFEST_SHA256 = "ec909e47cb2f5ef77a26f724e66e9cb1e6aedc423f9005bc6c912881215f5256"
PLAN_SHA256 = "55c0a24b3d1812d0adca8c92e86f88a01c747ca66b288dee90719c1bc94cc4b0"
INDEX_SHA256 = "f02662575976da4aae56523843a8f1ed00a980fe3482db2d9c0ebe3c408e14f0"
DEPENDENT_RULE = "wp3d-saved-faithfulness-verifier-v1"
DEPENDENT_TURNS = {"local-explanation.t1", "topic-switch.t1"}


def _checked_json(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise SemanticTransferDenied("saved semantic input changed")
    return json.loads(raw, object_pairs_hook=_unique_pairs)


def _private(path):
    attributes = path.lstat()
    if (
        not stat.S_ISREG(attributes.st_mode)
        or attributes.st_uid != os.getuid()
        or attributes.st_mode & 0o077
        or attributes.st_nlink != 1
    ):
        raise SemanticTransferDenied("semantic files must be owner-only regular files")


def _receipt_seal(receipt):
    return content_sha256(
        {key: value for key, value in receipt.items() if key != "seal"}
    )


def _initial_requests(folder, plan, index):
    """Resolve all saved evidence and reproduce all ten drafts before any send."""
    cases, requests = {}, {}
    for row, draft in zip(_plan_rows(plan), index["initial_requests"], strict=True):
        turn, dimension = row["turn"], row["dimension"]
        details = {"method": _method(dimension, True)}
        payload = _prepare_case(folder, row, details, MANIFEST_SHA256, continuous=True)

        def capture(request, *, row=row, details=details, draft=draft):
            turn, dimension = row["turn"], row["dimension"]
            stage = "extraction" if dimension == "faithfulness" else "direct"
            if (turn, dimension, row["locator"], details["branch"], stage) != tuple(
                draft[field]
                for field in (
                    "turn",
                    "dimension",
                    "case_locator",
                    "branch",
                    "slot",
                )
            ) or any(
                details.get(key) != value for key, value in draft["details"].items()
            ):
                raise SemanticTransferDenied(
                    "saved case or evidence differs from its draft"
                )

            def rendered(wire):
                body = openrouter_body(wire)
                digest = sha256(body).hexdigest()
                bound = _fixture_bound(wire)
                if (
                    digest != draft["payload_sha256"]
                    or digest in requests
                    or bound != draft["wire_byte_proxy"]
                    or len(body) != draft["body_bytes"]
                ):
                    raise SemanticTransferDenied(
                        "saved request differs from its exact draft"
                    )
                requests[digest] = (turn, dimension, stage, bound)
                raise Withheld("initial_request_rendered")

            _fixture_bound(request)
            return _render(request, rendered, use_geval=True)

        try:
            _grade(dimension, payload, capture, details, continuous=True)
        except Withheld as exc:
            if str(exc) != "initial_request_rendered":
                raise
        cases[turn, dimension] = (details, payload)
    if len(cases) != 10 or len(requests) != 10:
        raise SemanticTransferDenied(
            "saved semantic campaign must contain ten initial requests"
        )
    return cases, requests


class HostedSemanticCampaign(_GuardedSemanticTransport):
    """Use one locked quota ledger for immutable slot reservations and stage receipts."""

    approval_version = "wp3d-hosted-saved-semantic-v2"
    approval_fields = frozenset(
        {
            "execution",
            "issued_at",
            "payload_index_sha256",
            "destination",
            "route",
            "dependent_rule",
            "dependent_slots",
            "ledger_path_sha256",
            "wire_preflight_sha256",
            "quota",
        }
    )

    def __init__(
        self, approval, expected, *, key, guard, plan, index, folder, transport
    ):
        self.mock = isinstance(transport, httpx.MockTransport)
        super().__init__(
            approval,
            expected,
            key=key,
            guard=guard,
            source_manifest_sha256=MANIFEST_SHA256,
            plan_sha256=PLAN_SHA256,
            transport=transport,
        )
        if (
            approval["execution"] != ("mock" if self.mock else "hosted")
            or approval["payload_index_sha256"] != INDEX_SHA256
            or approval["destination"] != OPENROUTER_URL
            or approval["route"] != ROUTE
            or approval["dependent_rule"] != DEPENDENT_RULE
            or not _digest(approval["wire_preflight_sha256"])
            or approval["ledger_path_sha256"] != content_sha256(str(guard.path))
        ):
            raise SemanticTransferDenied(
                "semantic destination, dependency or account scope is invalid"
            )
        try:
            issued = datetime.fromisoformat(approval["issued_at"])
            if issued > datetime.now(
                UTC
            ) or not issued < self.deadline <= issued + timedelta(minutes=30):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise SemanticTransferDenied("invalid semantic campaign lifetime") from exc
        self.cases, self.initial = _initial_requests(folder, plan, index)
        if self.slots.keys() != self.initial.keys() or any(
            self.slots[digest]["stage"] != stage
            or bound > self.slots[digest]["input_token_upper_bound"]
            for digest, (_, _, stage, bound) in self.initial.items()
        ):
            raise SemanticTransferDenied(
                "approval differs from the ten exact initial requests"
            )
        bounds = approval["dependent_slots"]
        if (
            not isinstance(bounds, dict)
            or bounds.keys() != DEPENDENT_TURNS
            or any(
                type(bound) is not int or not 1 <= bound <= MAX_INPUT
                for bound in bounds.values()
            )
        ):
            raise SemanticTransferDenied(
                "approval differs from the two dependent slots"
            )
        self.dependent = {
            turn: {
                "stage": "verification",
                "input_token_upper_bound": bound,
                "prices": self.prices,
                "cost_ceiling": bound * self.prices[0] + MAX_OUTPUT * self.prices[1],
            }
            for turn, bound in bounds.items()
        }
        if (
            sum(
                slot["cost_ceiling"]
                for slot in (*self.slots.values(), *self.dependent.values())
            )
            > self.ceiling
        ):
            raise SemanticTransferDenied(
                "campaign would exceed the approved cost ceiling"
            )
        self._open_campaign()
        self.verifier = None
        self.parent = None

    def _open_campaign(self):
        guard = self.guard
        day = guard.state["days"][guard.day]
        if day["ceiling"] < MAX_GENERATIONS:
            raise SemanticTransferDenied("insufficient semantic account headroom")
        claim = guard.path.with_suffix(".claim")
        state = guard.state.get("semantic_campaign")
        identity = {"approval_sha256": self.approval_sha256, "quota_day": guard.day}
        if state is None and not day["reservations"]:
            # A crash between claiming and writing the ledger irrevocably consumes the grant.
            fd = os.open(
                claim, os.O_NOFOLLOW | os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(self.approval_sha256 + "\n")
                file.flush()
                os.fsync(file.fileno())
            guard.state["semantic_campaign"] = state = {**identity, "attempts": []}
            guard._persist()
        _private(claim)
        if (
            not isinstance(state, dict)
            or any(state.get(field) != value for field, value in identity.items())
            or claim.read_text() != self.approval_sha256 + "\n"
            or not isinstance(state.get("attempts"), list)
            or len(state["attempts"]) != len(day["reservations"])
            or len(state["attempts"]) > MAX_GENERATIONS
        ):
            raise SemanticTransferDenied(
                "semantic account does not match the original claim"
            )
        self.receipts = state["attempts"]
        slots = set()
        for sequence, receipt in enumerate(self.receipts, 1):
            slot = (receipt.get("turn"), receipt.get("dimension"), receipt.get("stage"))
            if (
                receipt.get("sequence") != sequence
                or receipt.get("seal") != _receipt_seal(receipt)
                or slot in slots
                or receipt.get("status") not in {"settled", "unreconciled"}
                or (
                    receipt["status"] == "unreconciled"
                    and sequence != len(self.receipts)
                )
            ):
                raise SemanticTransferDenied(
                    "invalid or duplicate semantic reservation"
                )
            slots.add(slot)
        guard.attempts = len(self.receipts)

    def _binding(self, details):
        return {
            field: details[field]
            for field in (
                "turn",
                "dimension",
                "locator",
                "observation_sha256",
                "case_policy_sha256",
                "branch",
                "registries",
                "verified_context",
            )
            if field in details
        }

    def _checkpoint(self, receipt):
        receipt["seal"] = _receipt_seal(receipt)
        self.guard._persist()

    def record_outcome(self, details, receipts):
        if not receipts or receipts[-1]["status"] != "settled":
            return
        receipt = receipts[-1]
        outcome = details.get("reason", "scored")
        if "outcome" in receipt and receipt["outcome"] != outcome:
            raise SemanticTransferDenied("saved semantic outcome changed")
        if "outcome" not in receipt:
            receipt["outcome"] = outcome
            self._checkpoint(receipt)

    def accept_extraction(self, details, claims):
        """Seal structurally accepted claims before rendering any verifier wire."""
        receipt = self.parent
        if (
            receipt is None
            or receipt["binding"] != self._binding(details)
            or receipt["status"] != "settled"
            or receipt.get("schema") != "valid"
            or receipt["stage"] != "extraction"
            or receipt["seal"] != _receipt_seal(receipt)
            or details["turn"] not in self.dependent
        ):
            raise SemanticTransferDenied("dependent verifier lacks its accepted parent")
        _, (payload, evidence) = self.cases[details["turn"], "faithfulness"]
        answer_registry, evidence_spans, registries = _faithfulness_registries(
            payload["answer"],
            evidence,
        )
        raw = receipt["raw"]
        original = json.loads(raw, object_pairs_hook=_unique_pairs)["claims"]
        _validate_extraction(original, answer_registry)
        if (
            original != claims
            or registries != receipt["binding"]["registries"]
            or sha256(raw.encode()).hexdigest() != receipt["response_sha256"]
        ):
            raise SemanticTransferDenied("extraction or approved registry changed")
        accepted = {
            "claims_sha256": content_sha256(claims),
            "binding_sha256": content_sha256(receipt["binding"]),
            "extraction_payload_sha256": receipt["payload_sha256"],
            "extraction_response_sha256": receipt["response_sha256"],
        }
        if "accepted" in receipt:
            if receipt["accepted"] != accepted:
                raise SemanticTransferDenied("accepted extraction changed")
        else:
            receipt["accepted"] = accepted
            self._checkpoint(receipt)
        request = _verification_request(
            payload, original, evidence_spans, continuous=True
        )
        self.verifier = (
            content_sha256(request),
            {**accepted, "parent_receipt_sha256": receipt["seal"]},
        )
        return request

    def measure_row(self, details, attempts, request):
        stage = request["method"].partition("/")[2] or "direct"
        request_digest = content_sha256(request)
        dependency = None
        if stage == "verification":
            verifier, self.verifier = self.verifier, None
            if (
                not verifier
                or verifier[0] != request_digest
                or details["turn"] not in self.dependent
                or self.parent is None
                or self.parent["binding"] != self._binding(details)
                or self.parent["seal"] != verifier[1]["parent_receipt_sha256"]
            ):
                raise SemanticTransferDenied(
                    "verifier differs from its authorized dependency"
                )
            dependency = verifier[1]
        try:
            _fixture_bound(request)
            return _render(
                request,
                lambda wire: self._measure_wire(
                    details,
                    attempts,
                    request_digest,
                    wire,
                    stage,
                    dependency,
                ),
                use_geval=True,
            )
        except Withheld as exc:
            if str(exc) == "sensitive_evaluator_payload":
                self.stopped = True
            raise

    def _measure_wire(self, details, attempts, request_digest, wire, stage, dependency):
        bound = _fixture_bound(wire)
        body = openrouter_body(wire)
        digest = sha256(body).hexdigest()
        turn, dimension = details["turn"], details["dimension"]
        if dependency is not None:
            slot = self.dependent[turn]
        else:
            if self.initial.get(digest) != (turn, dimension, stage, bound):
                raise SemanticTransferDenied("exact semantic payload not authorized")
            slot = self.slots[digest]
        if bound > slot["input_token_upper_bound"]:
            raise Withheld("rendered_input_exceeds_envelope")
        record = {
            "approval_sha256": self.approval_sha256,
            "sequence": len(attempts) + 1,
            "turn": turn,
            "dimension": dimension,
            "stage": stage,
            "binding": self._binding(details),
            "body": body.decode(),
            "payload_sha256": digest,
            "request_sha256": request_digest,
            "input_token_upper_bound": slot["input_token_upper_bound"],
            "dependency": dependency,
            "reserved_usd": str(slot["cost_ceiling"]),
        }
        if len(attempts) < len(self.receipts):
            receipt = self.receipts[len(attempts)]
            if any(receipt.get(field) != value for field, value in record.items()):
                raise SemanticTransferDenied(
                    "reserved semantic input or dependency changed"
                )
            attempts.append(receipt)
            if receipt["status"] != "settled":
                self.stopped = True
                raise Withheld("semantic_dispatch_unreconciled")
            return self._reuse(receipt, wire["schema"])
        if any(
            (saved["turn"], saved["dimension"], saved["stage"])
            == (turn, dimension, stage)
            for saved in self.receipts
        ):
            raise SemanticTransferDenied("semantic slot already consumed")
        if self.stopped:
            raise Withheld("semantic_campaign_stopped")
        return self._reserve_send(body, wire["schema"], slot, record, attempts)

    def _reuse(self, receipt, schema):
        if sha256(receipt["raw"].encode()).hexdigest() != receipt["response_sha256"]:
            raise SemanticTransferDenied("saved evaluator response changed")
        if (
            "accepted" in receipt
            and receipt["accepted"]["extraction_response_sha256"]
            != receipt["response_sha256"]
        ):
            raise SemanticTransferDenied("accepted extraction response changed")
        if _amount(receipt["cost"]) > _amount(receipt["reserved_usd"]):
            raise SemanticTransferDenied("saved evaluator settlement changed")
        if receipt["stage"] == "extraction":
            self.parent = receipt
        if "schema" not in receipt:
            return self._validated_output(
                receipt["raw"],
                schema,
                receipt,
                lambda: self._checkpoint(receipt),
            )
        if receipt["schema"] != "valid":
            raise Withheld("invalid_response")
        return _parse_reply(receipt["raw"], schema)

    def _reserve_send(self, body, schema, slot, receipt, attempts):
        try:
            seconds = min(self._remaining(), self.guard.fresh_seconds())
            spent = sum(
                (
                    _amount(row.get("cost", row["reserved_usd"]))
                    for row in self.receipts
                ),
                Decimal(0),
            )
            if seconds <= 0 or spent + slot["cost_ceiling"] > self.ceiling:
                raise SemanticTransferDenied(
                    "insufficient semantic time or cost headroom"
                )
            receipt["status"] = "unreconciled"
            receipt["seal"] = _receipt_seal(receipt)
            self.receipts.append(receipt)
            try:
                # The guard commits both debits in its existing atomic ledger write.
                self.guard.reserve("judge", provider="openrouter", model=MODEL)
            except (EvaluationGuardExceeded, EvaluationGuardUnavailable):
                self.receipts.pop()
                raise
        except (
            EvaluationGuardExceeded,
            EvaluationGuardUnavailable,
            SemanticTransferDenied,
        ) as exc:
            self.stopped = True
            raise Withheld("semantic_campaign_stopped") from exc
        attempts.append(receipt)
        if receipt["stage"] == "extraction":
            self.parent = receipt
        try:
            seconds = min(seconds, self._remaining(), self.guard.fresh_seconds())
            if seconds <= 0:
                raise SemanticTransferDenied("semantic dispatch deadline reached")
            return self._dispatch(
                body,
                schema,
                slot,
                receipt,
                seconds,
                lambda: self._checkpoint(receipt),
            )
        except (EvaluationGuardUnavailable, SemanticTransferDenied) as exc:
            self.stopped = True
            raise Withheld("semantic_dispatch_unreconciled") from exc


def run_hosted(args, output, *, audits, transport):
    """Validate the issued approval and exclusively use its bound private account."""
    if transport is not None and type(transport) is not httpx.MockTransport:
        raise SemanticTransferDenied(
            "only in-process fixture transport can be injected"
        )
    _private(args.hosted_approval)
    approval = json.loads(
        args.hosted_approval.read_bytes(), object_pairs_hook=_unique_pairs
    )
    if (
        not isinstance(approval, dict)
        or content_sha256(approval) != args.approval_sha256
    ):
        raise SemanticTransferDenied("semantic approval seal differs")
    plan = _checked_json(args.plan, PLAN_SHA256)
    index = _checked_json(args.payload_index, INDEX_SHA256)
    if plan["version"] != VERSION or plan["source_manifest_sha256"] != MANIFEST_SHA256:
        raise SemanticTransferDenied(
            "semantic plan does not select the original Trial 2 manifest"
        )
    _checked_json(args.source_run / "manifest.json", MANIFEST_SHA256)
    ledger = require_private_evaluation_output(
        args.account_ledger, args.private_scratch
    )
    parent = ledger.parent.stat()
    output_parent = output.parent.stat()
    if (
        args.account_ledger.is_symlink()
        or ledger.suffix != ".json"
        or parent.st_uid != os.getuid()
        or parent.st_mode & 0o077
        or output_parent.st_uid != os.getuid()
        or output_parent.st_mode & 0o077
        or ledger.is_relative_to(args.source_run.resolve())
        or output in (ledger, ledger.with_suffix(".lock"), ledger.with_suffix(".claim"))
        or approval.get("ledger_path_sha256") != content_sha256(str(ledger))
        or output.exists()
    ):
        raise SemanticTransferDenied("semantic account or output path is invalid")
    for path in (ledger, ledger.with_suffix(".lock"), ledger.with_suffix(".claim")):
        if path.exists() or path.is_symlink():
            _private(path)
    quota = approval.get("quota")
    if not isinstance(quota, dict) or quota.get("model") != MODEL:
        raise SemanticTransferDenied("semantic quota does not name the fixed model")
    with os.fdopen(os.dup(args.key_fd), "r", encoding="utf-8") as file:
        key = file.read(4097).removesuffix("\n")
    if (
        not key
        or len(key) > 4096
        or not key.isascii()
        or any(char.isspace() for char in key)
    ):
        raise SemanticTransferDenied("invalid semantic evaluation key descriptor")
    # Precreate an owner-only lock before the guard opens it.
    os.close(os.open(ledger.with_suffix(".lock"), os.O_NOFOLLOW | os.O_CREAT, 0o600))
    with EvaluationGuard(
        ledger,
        quota=quota,
        max_attempts=MAX_GENERATIONS,
        fixed_provider=ENDPOINT,
        quota_scope=args.approval_sha256,
    ) as guard:
        runner = HostedSemanticCampaign(
            approval,
            args.approval_sha256,
            key=key,
            guard=guard,
            plan=plan,
            index=index,
            folder=args.source_run,
            transport=transport or httpx.AsyncHTTPTransport(retries=0),
        )
        report = run_pilot(
            args.source_run, plan, audits=audits, use_geval=True, _hosted=runner
        )
        if len(report["attempts"]) != len(runner.receipts):
            raise SemanticTransferDenied("semantic resume left unused reservations")
        report.pop("offline_reservations")
        report.update(
            protocol="mock_hosted_rehearsal"
            if runner.mock
            else "guarded_hosted_saved_response",
            judge_identity=report["judge_identity"] if runner.mock else HOSTED_JUDGE,
            hosted_dispatches=0 if runner.mock else len(runner.receipts),
            mock_dispatches=len(runner.receipts) if runner.mock else 0,
            campaign_reservations=len(runner.receipts),
            http_responses=sum("http_status" in receipt for receipt in runner.receipts),
            approval_sha256=args.approval_sha256,
            plan_file_sha256=PLAN_SHA256,
            payload_index_sha256=INDEX_SHA256,
            campaign_status="stopped" if runner.stopped else "finished",
            campaign_receipt_sha256=content_sha256(runner.receipts),
        )
        return report
