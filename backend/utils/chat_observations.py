"""Bounded serving signals shared by delivery and provider instrumentation."""

import asyncio
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from time import monotonic
from uuid import uuid4

from backend.configs.constants import RETRIEVER_FAILURE_REASONS
from backend.configs.enums import LLMProviderType
from backend.utils.chat_limits import ChatTurnContext, observed_token_count
from backend.utils.chat_metrics import metrics
from backend.utils.chat_tracing import AGENTS, TOOLS
from backend.utils.helpers import logger

_EXPECTED_REJECTIONS = {
    "visitor_cooldown",
    "visitor_daily_limit",
    "visitor_active_turn",
    "global_chat_busy",
    "message_too_long",
}
_SAFE_REASONS = (
    _EXPECTED_REJECTIONS
    | RETRIEVER_FAILURE_REASONS
    | {
        "success",
        "clarification_required",
        "cancelled",
        "workflow_timeout",
        "workflow_interrupted",
        "workflow_incomplete",
        "workflow_error",
        "recursion_limit",
        "quota_storage_unavailable",
        "workflow_budget",
        "ollama_daily_limit",
        "tavily_limit",
        "chat_limit",
        "chat_error",
        "workflow_initialization_unavailable",
        "ai_service_unavailable",
        "ai_service_capacity",
        "ai_service_configuration",
        "ai_request_rejected",
        "ai_response_invalid",
        "knowledge_base_unavailable",
        "web_search_unavailable",
        "web_search_capacity",
    }
)
_EXCLUDED = {"rejected", "no_results", "out_of_scope", "cancelled", "limitation"}
_SUCCESS = {"answer", "graph"}
_OUTCOMES = (
    _EXCLUDED | _SUCCESS | {"empty", "error", "interrupted", "incomplete", "timeout"}
)
_PROVIDER_NAMES = {provider.value for provider in LLMProviderType} | {"tavily"}
_submit_capture = ContextVar("evaluation_submit_capture", default=None)


@contextmanager
def capture_submit_observations():
    """Collect bounded observations in an explicitly scoped local evaluation."""
    rows = []
    token = _submit_capture.set(rows)
    try:
        yield rows
    finally:
        _submit_capture.reset(token)


def safe_reason(reason: str) -> str:
    return reason if reason in _SAFE_REASONS else "other"


@dataclass
class SubmitObservation:
    """Accounts once for a nonempty submission, including pre-admission exits."""

    started_at: float
    context: ChatTurnContext | None = None
    submitted: bool = False
    done: bool = False
    has_first_output: bool = False
    has_answer: bool = False
    has_graph: bool = False
    measurement: dict | None = dataclass_field(init=False, default=None)

    def __post_init__(self):
        rows = _submit_capture.get()
        if rows is not None:
            self.measurement = {
                "boundary": "reflex_application",
                "unit": "seconds",
                "offsets": dict.fromkeys(
                    (
                        "history_load_start",
                        "history_load_end",
                        "summary_load_start",
                        "summary_load_end",
                        "admission_start",
                        "admission_end",
                        "workflow_start",
                        "first_useful_output",
                        "terminal_delivery",
                        "persistence_start",
                        "persistence_end",
                    )
                ),
                "tool_invocations": [],
            }
            rows.append(self.measurement)

    def mark(self, name: str, now: float | None = None, *, clock=monotonic) -> None:
        if self.measurement is not None:
            self.measurement["offsets"][name] = (
                clock() if now is None else now
            ) - self.started_at

    @property
    def origin(self) -> str:
        if self.context is None:
            return "none"
        return "cache" if self.context.cache_hit else "workflow"

    def useful(self, now: float, *, answer: bool = False, graph: bool = False) -> None:
        self.has_answer |= answer
        self.has_graph |= graph
        if not self.has_first_output:
            self.has_first_output = True
            self.mark("first_useful_output", now)
            metrics.record(
                "chat_first_useful_duration", now - self.started_at, origin=self.origin
            )

    def finish(self, outcome: str, reason: str, now: float) -> None:
        if not self.submitted or self.done:
            return
        self.done = True
        if reason == "workflow_timeout":
            outcome = "timeout"
        elif self.context is None and reason in _EXPECTED_REJECTIONS:
            outcome = "rejected"
        elif outcome in _SUCCESS:
            outcome = (
                "answer" if self.has_answer else "graph" if self.has_graph else "empty"
            )
        elif outcome not in _OUTCOMES:
            outcome = "error"
        if outcome in _SUCCESS:
            eligibility = "eligible_success"
        elif outcome == "limitation" and reason in RETRIEVER_FAILURE_REASONS:
            eligibility = "service_failure"
        else:
            eligibility = "excluded" if outcome in _EXCLUDED else "service_failure"
        origin = self.origin
        if self.measurement is not None:
            self.mark("terminal_delivery", now)
            context = self.context
            attempts = context.llm_provider_attempts if context else 0
            self.measurement.update(
                outcome=outcome,
                origin=origin,
                reason=safe_reason(reason),
                turn_id=context.turn_id if context else None,
                provider_attempts=attempts,
                search_attempts=context.tavily_attempts if context else 0,
                token_observations={
                    key: {
                        "attempts": context.observed_token_attempts[key]
                        if context
                        else 0,
                        "subtotal": context.observed_tokens[key]
                        if context and context.observed_token_attempts[key]
                        else None,
                    }
                    for key in ("input", "output", "total")
                },
            )
        metrics.add(
            "chat_turns", origin=origin, outcome=outcome, eligibility=eligibility
        )
        elapsed = now - self.started_at
        metrics.record("chat_delivery_duration", elapsed, origin=origin)
        _report_usage(self.context)
        logger.info(
            "chat_turn_terminal",
            turn_id=self.context.turn_id if self.context else str(uuid4()),
            outcome=outcome,
            origin=origin,
            eligibility=eligibility,
            reason=safe_reason(reason),
            duration_seconds=round(elapsed, 3),
        )


@dataclass(frozen=True)
class ProviderAttempt:
    """Instruments the application dispatch after the existing reservation succeeds."""

    context: ChatTurnContext | None
    kind: str
    provider: str
    role: str

    @property
    def labels(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "provider": self.provider if self.provider in _PROVIDER_NAMES else "other",
            "role": self.role if self.role in AGENTS else "other",
        }

    def rejected(self) -> None:
        if self.context and self.context.observe_serving:
            metrics.add("chat_reservations_rejected", **self.labels)

    @contextmanager
    def dispatch(self, number: int):
        if not self.context or not self.context.observe_serving:
            yield
            return
        result = "failed"
        try:
            yield
            result = "success"
        except asyncio.CancelledError:
            result = "cancelled"
            raise
        finally:
            metrics.add(
                "chat_provider_attempts",
                **self.labels,
                result=result,
                attempt="initial" if number == 1 else "retry",
            )

    def observe_model_response(self, response: object) -> None:
        context = self.context
        if not context or not context.observe_serving:
            return
        metadata = getattr(response, "response_metadata", None)
        metadata = metadata if isinstance(metadata, Mapping) else {}
        if any(
            isinstance(reason, str) and reason.casefold() in {"length", "max_tokens"}
            for reason in (
                metadata.get(key)
                for key in ("finish_reason", "done_reason", "stop_reason")
            )
        ):
            labels = self.labels
            metrics.add(
                "chat_length_stops", provider=labels["provider"], role=labels["role"]
            )
        # ChatOpenRouter can manufacture a full usage object with default zeros.
        # The evaluated wire capture remains scoped to evaluation.
        if self.provider == "openrouter":
            return
        if self.provider in {"vllm", "openai"}:
            # ChatOpenAI fills missing normalized fields. Chat Completions also
            # exposes the provider's usage mapping when it survives adaptation.
            usage = metadata.get("token_usage")
            usage = usage if isinstance(usage, Mapping) else {}
            counts = {
                "input": observed_token_count(usage.get("prompt_tokens")),
                "output": observed_token_count(usage.get("completion_tokens")),
                "total": observed_token_count(usage.get("total_tokens")),
            }
        else:
            usage = getattr(response, "usage_metadata", None)
            usage = usage if isinstance(usage, Mapping) else {}
            counts = {
                "input": observed_token_count(
                    usage.get("input_tokens", metadata.get("prompt_eval_count"))
                ),
                "output": observed_token_count(
                    usage.get("output_tokens", metadata.get("eval_count"))
                ),
                "total": observed_token_count(usage.get("total_tokens")),
            }
            if self.provider == "gemini":
                # Gemini's adapter replaces absent fields with zero and adds
                # reasoning tokens to output even when candidate usage is missing.
                counts = {field: value or None for field, value in counts.items()}
                details = usage.get("output_token_details") or {}
                reasoning = (
                    details.get("reasoning") if isinstance(details, Mapping) else None
                )
                if counts["output"] == reasoning:
                    counts["output"] = None
            elif (
                counts["total"] is None
                and counts["input"] is not None
                and counts["output"] is not None
            ):
                counts["total"] = counts["input"] + counts["output"]
        for field, value in counts.items():
            if value is not None:
                context.observed_token_attempts[field] += 1
                context.observed_tokens[field] += value


def _report_usage(context: ChatTurnContext | None) -> None:
    attempts = context.llm_provider_attempts if context else 0
    for field in ("input", "output", "total"):
        observed = context.observed_token_attempts[field] if context else 0
        if attempts == 0:
            coverage = "not_applicable"
        elif observed == attempts:
            coverage = "observed"
            metrics.add("chat_tokens", context.observed_tokens[field], field=field)
        else:
            coverage = "partial" if observed else "unknown"
        metrics.add("chat_token_coverage", field=field, coverage=coverage)


def record_stage(
    context: ChatTurnContext, kind: str, name: str, outcome: str, seconds: float
) -> None:
    stages = AGENTS if kind == "agent" else TOOLS
    stage = name if name in stages else "other"
    metrics.record(
        "chat_stage_duration",
        max(0.0, seconds),
        kind=kind,
        stage=stage,
        outcome=outcome,
    )
    logger.info(
        "chat_stage_closed",
        turn_id=context.turn_id,
        kind=kind,
        stage=stage,
        outcome=outcome,
        duration_seconds=round(max(0.0, seconds), 3),
    )


def capture_tool_invocation(
    context: ChatTurnContext, stage: str, outcome: str, started: float, ended: float
) -> None:
    rows = _submit_capture.get()
    if rows is not None:
        for row in reversed(rows):
            if row.get("turn_id") == context.turn_id:
                zero = row.get("workflow_started_at")
                if zero is None:
                    break
                row["tool_invocations"].append(
                    {
                        "name": stage,
                        "outcome": outcome,
                        "start_offset": started - zero,
                        "end_offset": ended - zero,
                    }
                )
                break


@contextmanager
def observe_admission(clock=monotonic, observation: SubmitObservation | None = None):
    started = clock()
    if observation is not None:
        observation.mark("admission_start", started)
    result = "failed"
    try:
        yield
        result = "admitted"
    except asyncio.CancelledError:
        result = "cancelled"
        raise
    except Exception as exc:
        if getattr(exc, "reason", None) in _EXPECTED_REJECTIONS:
            result = "rejected"
        raise
    finally:
        ended = clock()
        if observation is not None:
            observation.mark("admission_end", ended)
        metrics.record("chat_admission_duration", ended - started, result=result)
