"""Guard the qualified mixed-provider application composition."""

import json
import logging
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path

import httpx
from langchain_core.utils.function_calling import convert_to_openai_tool

from backend.configs.enums import LLMProviderType, ModelRoleType
from backend.configs.models import (
    GROQ_BASE_URL,
    GROQ_CONTROL_PARAMS,
    GROQ_MODEL,
    GroqControlSettings,
)
from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.request_guard import (
    EvaluationGuard,
    EvaluationGuardExceeded,
    EvaluationGuardUnavailable,
    _is_digest,
    _persist_ledger,
)
from backend.utils.chat_limits import get_current_chat_turn
from backend.utils.evaluation_transfer import current_transfer_policy
from backend.workflows.agents.schemas import RoutingDecision
from backend.workflows.agents.tools import (
    get_subgraphs_to_visualize,
    search_knowledge_base,
)

NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl:free"
NVIDIA_PROVIDER = "nvidia"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_URL = f"{GROQ_BASE_URL}/chat/completions"
# Reserve against the entire documented context window, including provider templates.
INPUT_TOKEN_BOUND = 131_072
MAX_BODY_BYTES = 32_768
PANEL_ANALYST_MAX_BODY_BYTES = 65_536
MAX_RESPONSE_BYTES = 131_072
REQUEST_SECONDS = 120
PANEL_TRIALS = (1, 2, 3)
PANEL_PAID_ATTEMPTS = 60
PANEL_FREE_ATTEMPTS = 35
PANEL_PAID_MAX_USD = Decimal("4.15")
_ROUTE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": RoutingDecision.__name__,
        "strict": True,
        "schema": RoutingDecision.model_json_schema(),
    },
}
_LOCAL_TOOLS = [
    convert_to_openai_tool(search_knowledge_base(retriever=object())),
    convert_to_openai_tool(
        get_subgraphs_to_visualize(visualizer_pipeline=object(), structured=True)
    ),
]


def _usd(input_tokens, completion_tokens):
    # Uncached, screened tariff per million tokens.
    return (
        input_tokens * Decimal(".17") + completion_tokens * Decimal(".36")
    ) / 1_000_000


PANEL_TRIAL_MAX_USD = PANEL_PAID_ATTEMPTS * _usd(INPUT_TOKEN_BOUND, 2048)


def _digest(value):
    return sha256(value.encode()).hexdigest()


def _unique_pairs(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate JSON field")
    return values


def _deny_sync(_request):
    raise EvaluationGuardUnavailable(
        "joint application qualification requires async submits"
    )


class GroqApplicationGuard(EvaluationGuard):
    """Use the locked NVIDIA quota ledger and one private paid ledger per trial."""

    def __init__(
        self,
        path,
        *,
        quota,
        max_attempts,
        paid_path,
        paid_attempts,
        paid_ceiling,
        expires_at,
        approved_turns,
        transfer_policy_sha256,
        groq_key_sha256,
        openrouter_key_sha256,
        transport=None,
        panel_grant_sha256=None,
        panel_trial=None,
        **kwargs,
    ):
        super().__init__(
            path,
            quota=quota,
            max_attempts=max_attempts,
            fixed_provider=NVIDIA_PROVIDER,
            **kwargs,
        )
        self.paid_path = Path(paid_path).resolve()
        self.paid_attempts = paid_attempts
        self.paid_ceiling = paid_ceiling
        self.expires_at = expires_at
        self.approved_turns = {
            turn: (
                None
                if hashes is None
                else frozenset([hashes] if isinstance(hashes, str) else hashes)
            )
            for turn, hashes in approved_turns.items()
        }
        self.panel_grant_sha256 = panel_grant_sha256
        self.panel_trial = panel_trial
        self.policy_sha256 = transfer_policy_sha256
        self.key_hashes = {"groq": groq_key_sha256, "openrouter": openrouter_key_sha256}
        if (
            self.paid_path == self.path
            or self.allow_tavily
            or self.quota.get("model") != NVIDIA_MODEL
            or type(paid_attempts) is not int
            or paid_attempts < 1
            or not isinstance(paid_ceiling, Decimal)
            or not paid_ceiling.is_finite()
            or not 0
            < paid_ceiling
            <= (PANEL_TRIAL_MAX_USD if panel_trial is not None else Decimal(".10"))
            or (panel_grant_sha256 is not None and not _is_digest(panel_grant_sha256))
            or (panel_trial is None and not isinstance(transport, httpx.MockTransport))
            or (
                transport is not None and not isinstance(transport, httpx.MockTransport)
            )
            or (
                panel_trial is not None
                and (
                    type(panel_trial) is not int
                    or panel_trial not in PANEL_TRIALS
                    or not panel_grant_sha256
                    or paid_ceiling != PANEL_TRIAL_MAX_USD
                    or paid_attempts != PANEL_PAID_ATTEMPTS
                    or max_attempts != PANEL_FREE_ATTEMPTS
                    or len(self.approved_turns) != 15
                    or PANEL_TRIAL_MAX_USD * len(PANEL_TRIALS) > PANEL_PAID_MAX_USD
                )
            )
            or not self.approved_turns
            or (panel_trial is None and not all(self.approved_turns.values()))
            or not all(
                _is_digest(value)
                for value in (
                    *self.key_hashes.values(),
                    self.policy_sha256,
                    *(
                        value
                        for approved in self.approved_turns.values()
                        for value in approved or ()
                    ),
                )
            )
            or groq_key_sha256 == openrouter_key_sha256
        ):
            raise EvaluationGuardUnavailable(
                "invalid joint application qualification grant"
            )
        self.transport = transport
        self._selected = {}
        self._turns = {}
        self._attempt = ContextVar("wp4_application_attempt", default=None)
        self.receipts = []
        self._openrouter_requests = {}
        self._seen_ids = set()
        self._spent = Decimal(0)
        self._stopped = False
        self._stop_reason = None

    @property
    def total_attempts(self) -> int:
        return self.attempts + len(self.receipts)

    def provenance(self):
        return {
            **super().provenance(),
            "provider_attempts": self.total_attempts,
            "openrouter_attempts": self.attempts,
            "groq_attempts": len(self.receipts),
            "openrouter_request_sha256": [
                digest
                for attempts in self._openrouter_requests.values()
                for digest in attempts
            ],
            **(
                {
                    "panel_grant_sha256": self.panel_grant_sha256,
                    "openrouter_attempts_authorized": self.max_attempts,
                    "groq_attempts_authorized": self.paid_attempts,
                    "groq_paid_ceiling_usd": str(self.paid_ceiling),
                    "groq_settled_usd": str(self._spent),
                    "groq_unsettled_reservation_usd": str(
                        sum(
                            Decimal(row["max_usd"])
                            for row in self.receipts
                            if row["status"] == "reserved"
                        )
                    ),
                }
                if self.panel_grant_sha256
                else {}
            ),
        }

    def panel_turn_attempts(self, submit):
        identity = (submit.task_id, submit.turn_id)
        return self._openrouter_requests.get(identity, []), [
            row for row in self.receipts if (row["task"], row["turn"]) == identity
        ]

    def __enter__(self):
        # A fresh, private directory claims the paid grant for one pass, including after a crash.
        try:
            self.paid_path.mkdir(mode=0o700)
        except OSError:
            self._deny("paid qualification ledger already claimed or unavailable")
        return super().__enter__()

    def _deny(self, reason):
        # Callers supply fixed local reasons, never SDK exception text.
        if self._stop_reason is None:
            self._stop_reason = reason
        self._stopped = True
        raise EvaluationGuardUnavailable(self._stop_reason)

    def verify_active(self):
        if self._stopped or not self.active:
            self._deny("joint application qualification is stopped")
        if (
            not timedelta(0)
            < self.expires_at - datetime.now(UTC)
            <= timedelta(minutes=30)
        ):
            self._deny("joint application qualification grant is outside its window")

    def authorize_submit(self, submit, context):
        self.verify_active()
        identity = (submit.task_id, submit.turn_id)
        allowed = self.approved_turns.get(identity, ())
        if allowed is not None and _digest(submit.input.user_message) not in allowed:
            self._deny("submit differs from the approved qualification workload")
        if identity in self._turns:
            self._deny("approved qualification submit was already used")
        if getattr(current_transfer_policy(), "sha256", None) != self.policy_sha256:
            self._deny("joint application transfer policy differs from the grant")
        self._turns[identity] = context

    def _route(self, settings, role):
        provider = str(settings.provider)
        if settings.role.name != role:
            self._deny("qualification role differs from the bound settings")
        if settings.role in GROQ_CONTROL_PARAMS:
            if (
                not isinstance(settings, GroqControlSettings)
                or provider != LLMProviderType.groq
                or settings.model_name != GROQ_MODEL
                or settings.base_url != GROQ_BASE_URL
                or (settings.top_p, settings.max_tokens)
                != GROQ_CONTROL_PARAMS[settings.role]
                or settings.reasoning_effort != "low"
                or settings.temperature != 0
                or settings.request_timeout != REQUEST_SECONDS
                or settings.prompt_version
                != (
                    {"graph_index": "v2", "routing": "v6"}
                    if settings.role == ModelRoleType.orchestrator
                    else "v7"
                )
            ):
                self._deny("Groq control settings differ from the qualified binding")
            return provider, GROQ_MODEL, GROQ_URL
        if (
            role not in {"analyst", "mentor", "researcher"}
            or provider != LLMProviderType.openrouter
            or settings.model_name != NVIDIA_MODEL
            or settings.base_url
            or self.fixed_provider != NVIDIA_PROVIDER
            or (
                role == "analyst"
                and (
                    settings.prompt_version != "v6"
                    or settings.reasoning != {"effort": "low"}
                )
            )
        ):
            self._deny("OpenRouter settings differ from the pinned application lane")
        return provider, NVIDIA_MODEL, OPENROUTER_URL

    def qualification_clients(self, settings, key):
        self.verify_active()
        role = settings.role.name
        route = self._route(settings, role)
        if not key or _digest(key) != self.key_hashes[route[0]]:
            self._deny("qualification credential does not match the lane descriptor")
        self._selected[id(settings)] = settings
        sync = httpx.Client(
            transport=self.transport,
            trust_env=False,
            follow_redirects=False,
            event_hooks={"request": [_deny_sync]},
        )

        async def before(request):
            self._before_request(request, settings, route)

        async def after(response):
            if (
                self.panel_grant_sha256
                and route[0] == "openrouter"
                and (300 <= response.status_code < 500)
            ):
                await response.aclose()
                self._deny("the pinned NVIDIA lane rejected the request")
            if route[0] == "groq":
                try:
                    await self._settle_groq(response, settings.max_tokens, key)
                except BaseException:
                    self._stopped = True
                    with suppress(Exception):
                        await response.aclose()
                    raise

        client = httpx.AsyncClient(
            transport=self.transport or httpx.AsyncHTTPTransport(retries=0),
            cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=())),
            trust_env=False,
            follow_redirects=False,
            event_hooks={"request": [before], "response": [after]},
        )
        self.register_clients(sync, client)
        return sync, client

    def reserve_application(self, context, provider, role, settings, messages):
        self.verify_active()
        if (
            settings is None
            or self._selected.get(id(settings)) is not settings
            or not {ModelRoleType.orchestrator, ModelRoleType.retriever}
            <= {setting.role for setting in self._selected.values()}
        ):
            self._deny(
                "reservation requires the prepared joint application composition"
            )
        route = self._route(settings, role)
        identity = next(
            (name for name, turn in self._turns.items() if turn is context), None
        )
        if (
            identity is None
            or provider != route[0]
            or context is not get_current_chat_turn()
        ):
            self._deny("reservation differs from the approved turn, role or provider")
        attempt = {
            "identity": identity,
            "turn": context,
            "settings": settings,
            "route": route,
            "messages": [
                {"role": "user" if role == "human" else role, "content": text}
                for role, text in messages
            ],
        }
        if provider == "openrouter":
            if self.fresh_seconds() < REQUEST_SECONDS:
                self._deny("insufficient OpenRouter quota freshness for the request")
            if not self.panel_grant_sha256:
                self.reserve("llm", provider=provider, model=route[1])
        elif len(self.receipts) >= self.paid_attempts:
            self._stopped = True
            raise EvaluationGuardExceeded("Groq attempt allowance exhausted")
        return self._dispatch(attempt)

    @contextmanager
    def _dispatch(self, attempt):
        token = self._attempt.set(attempt)
        try:
            yield
            if not attempt.get("sent"):
                self._deny("no verified application dispatch")
        except (EvaluationGuardUnavailable, EvaluationGuardExceeded):
            raise
        except Exception:
            if self._stop_reason is not None:
                raise EvaluationGuardUnavailable(self._stop_reason) from None
            if self._stopped or attempt.get("receipt", {}).get("status") == "reserved":
                self._deny(
                    "joint application dispatch stopped with a rejected or unsettled request"
                )
            raise
        finally:
            self._attempt.reset(token)
            if attempt.get("receipt", {}).get("status") == "reserved":
                self._stopped = True

    def _before_request(self, request, settings, route):
        self.verify_active()
        attempt = self._attempt.get()
        provider, model, url = route
        auth = request.headers.get("authorization", "")
        policy = current_transfer_policy()
        max_body_bytes = (
            PANEL_ANALYST_MAX_BODY_BYTES
            if self.panel_trial is not None
            and self.panel_grant_sha256
            and settings.role == ModelRoleType.analyst
            and route == ("openrouter", NVIDIA_MODEL, OPENROUTER_URL)
            else MAX_BODY_BYTES
        )
        checks = (
            ("settings_identity", lambda: attempt["settings"] is settings),
            ("route_binding", lambda: attempt["route"] == route),
            (
                "turn_context_identity",
                lambda: attempt["turn"] is get_current_chat_turn(),
            ),
            ("first_send", lambda: not attempt.get("sent")),
            ("method", lambda: request.method == "POST"),
            ("url", lambda: str(request.url) == url),
            ("host", lambda: request.headers.get("host") == request.url.host),
            ("auth_scheme", lambda: auth.startswith("Bearer ")),
            ("auth_identity", lambda: _digest(auth[7:]) == self.key_hashes[provider]),
            (
                "content_type",
                lambda: (
                    request.headers.get("content-type", "").split(";")[0]
                    == "application/json"
                ),
            ),
            ("no_cookie", lambda: "cookie" not in request.headers),
            ("no_org", lambda: "openai-organization" not in request.headers),
            ("no_project", lambda: "openai-project" not in request.headers),
            (
                "policy_binding",
                lambda: getattr(policy, "sha256", None) == self.policy_sha256,
            ),
            ("body_size", lambda: 1 <= len(request.content) <= max_body_bytes),
            (
                "deadline",
                lambda: (
                    not self.panel_grant_sha256
                    or (self.expires_at - self._clock()).total_seconds()
                    >= REQUEST_SECONDS
                ),
            ),
        )
        failed = (
            "attempt_bound"
            if attempt is None
            else next((name for name, check in checks if not check()), None)
        )
        if failed is not None:
            logging.getLogger(__name__).warning(
                "Guarded request rejected: predicate=%s role=%s turn=%s",
                failed,
                settings.role.name,
                attempt["identity"][1] if attempt else "unbound",
            )
            self._deny(
                "rendered request differs from the authorized application dispatch"
            )
        try:
            body = json.loads(request.content, object_pairs_hook=_unique_pairs)
        except (ValueError, RecursionError):
            self._deny("rendered request is invalid")
        if (
            not isinstance(body, dict)
            or body.get("model") != model
            or body.get("messages") != attempt["messages"]
            or auth[7:].encode() in request.content
            or policy.contains(body)
        ):
            self._deny("rendered request violates the approved model or source policy")
        if provider == "openrouter":
            pin = body.get("provider")
            if (
                not isinstance(pin, dict)
                or pin.get("only") != [NVIDIA_PROVIDER]
                or pin.get("allow_fallbacks") is not False
                or set(pin) - {"only", "allow_fallbacks", "require_parameters"}
                or {"plugins", "route", "models"} & body.keys()
                or (
                    settings.role == ModelRoleType.analyst
                    and (
                        body.get("reasoning") != {"effort": "low"}
                        or body.get("stream") is not True
                        or body.get("max_tokens") != 8192
                    )
                )
            ):
                self._deny("OpenRouter request differs from its fixed NVIDIA route")
            if self.panel_grant_sha256:
                if (
                    body.get("temperature") != settings.temperature
                    or body.get("top_p") != settings.top_p
                    or body.get("max_tokens") != settings.max_tokens
                    or body.get("reasoning") != settings.reasoning
                ):
                    self._deny("NVIDIA outgoing parameters differ from the frozen role")
                self.reserve("llm", provider=provider, model=model)
            self._openrouter_requests.setdefault(attempt["identity"], []).append(
                sha256(request.content).hexdigest()
            )
        else:
            if self.expires_at - datetime.now(UTC) < timedelta(seconds=REQUEST_SECONDS):
                self._deny("insufficient Groq grant time for the request")
            expected = {
                "model": model,
                "messages": attempt["messages"],
                "stream": False,
                "temperature": 0.0,
                "top_p": settings.top_p,
                "reasoning_effort": "low",
                "max_completion_tokens": settings.max_tokens,
            }
            if settings.role == ModelRoleType.orchestrator:
                expected["response_format"] = _ROUTE_SCHEMA
            else:
                expected.update(tools=_LOCAL_TOOLS, tool_choice="auto")
            if body != expected or body.get("stream") is not False:
                self._deny("Groq payload differs from the native control contract")
            self._reserve_groq(attempt, settings, request.content)
        attempt["sent"] = True

    def _reserve_groq(self, attempt, settings, body):
        ceiling = _usd(INPUT_TOKEN_BOUND, settings.max_tokens)
        outstanding = sum(
            Decimal(row["max_usd"])
            for row in self.receipts
            if row["status"] == "reserved"
        )
        if (
            len(self.receipts) >= self.paid_attempts
            or self._spent + outstanding + ceiling > self.paid_ceiling
        ):
            self._stopped = True
            raise EvaluationGuardExceeded("Groq paid allowance exhausted")
        task, turn = attempt["identity"]
        row = {
            "sequence": len(self.receipts) + 1,
            "status": "reserved",
            "task": task,
            "turn": turn,
            "role": settings.role.name,
            "provider": "groq",
            "model": GROQ_MODEL,
            "destination": GROQ_URL,
            "transfer_policy_sha256": self.policy_sha256,
            "body_sha256": sha256(body).hexdigest(),
            "input_token_bound": INPUT_TOKEN_BOUND,
            "completion_token_cap": settings.max_tokens,
            "max_usd": str(ceiling),
        }
        self._write_receipt(row)
        attempt["receipt"] = row
        self.receipts.append(row)

    def _write_receipt(self, row):
        try:
            slot = f"{row['sequence']:03}.{row['status']}.json"
            _persist_ledger(self.paid_path / slot, row)
        except OSError:
            self._deny("paid qualification receipt could not be persisted")

    async def _settle_groq(self, response, max_tokens, key):
        row = self._attempt.get()["receipt"]
        if response.status_code != 200:
            self._deny("Groq dispatch lacks verified accounting")
        received = await response.aread()
        if (
            len(received) > MAX_RESPONSE_BYTES
            or key.encode() in received
            or "application/json"
            not in response.headers.get("content-type", "").lower()
        ):
            self._deny("Groq response failed size or credential isolation checks")
        try:
            payload = json.loads(received, object_pairs_hook=_unique_pairs)
            response_id = payload["id"]
            usage = payload["usage"]
            tokens_in, tokens_out = usage["prompt_tokens"], usage["completion_tokens"]
            total = usage["total_tokens"]
            reasoning = (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"
            )
            if (
                payload["model"] != GROQ_MODEL
                or payload.get("provider", "groq") != "groq"
                or payload.get("object") != "chat.completion"
                or payload.get("error")
                or not isinstance(response_id, str)
                or not response_id
                or response_id in self._seen_ids
                or type(tokens_in) is not int
                or not 1 <= tokens_in <= INPUT_TOKEN_BOUND
                or type(tokens_out) is not int
                or not 0 <= tokens_out <= max_tokens
                or type(total) is not int
                or total != tokens_in + tokens_out
                or (
                    reasoning is not None
                    and (type(reasoning) is not int or not 0 <= reasoning <= tokens_out)
                )
                or usage.get("server_tool_use_details")
                or usage.get("deferred_tools_details")
            ):
                raise ValueError
            amount = _usd(tokens_in, tokens_out)
            cost_source = "uncached_tariff_estimate"
            if "cost" in usage:
                cost = Decimal(str(usage["cost"]))
                if not cost.is_finite() or not 0 <= cost <= amount:
                    raise ValueError
                amount, cost_source = cost, "provider_reported"
        except (
            ArithmeticError,
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            RecursionError,
        ):
            self._deny("Groq response lacks verified identity or accounting")
        settled = {
            **row,
            "status": "settled",
            "response_id_sha256": _digest(response_id),
            **(
                {
                    "serving": {
                        "role": row["role"],
                        "configured_sha256": content_sha256(
                            ["groq", GROQ_MODEL, GROQ_URL]
                        ),
                        "observed_sha256": content_sha256(
                            ["groq", GROQ_MODEL, payload.get("system_fingerprint")]
                        ),
                        "requested_model": GROQ_MODEL,
                        "requested_upstream": "groq",
                        "observed_model": GROQ_MODEL,
                        "observed_upstream": "groq",
                        "http_status": response.status_code,
                        "response_id_sha256": _digest(response_id),
                    }
                }
                if self.panel_grant_sha256
                else {}
            ),
            "input_tokens": tokens_in,
            "completion_tokens": tokens_out,
            "reasoning_tokens": reasoning,
            "settled_usd": str(amount),
            "cost_source": cost_source,
        }
        self._write_receipt(settled)
        row.update(settled)
        self._seen_ids.add(response_id)
        self._spent += amount
