"""Controlled headless invocation of the production learner graph for evaluation."""

from __future__ import annotations

import json
import os
import re
import time
import traceback
import uuid
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, suppress
from functools import partial
from pathlib import Path
from typing import Any

from backend.configs.constants import RECURSION_LIMIT
from backend.configs.search import KnowledgeGraphSearchSettings
from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.runtime_evaluation import (
    EvidenceObservation,
    FailureObservation,
    GraphObservation,
    ProviderObservation,
    RuntimeRecord,
    RuntimeScenario,
    ToolObservation,
    _action_signatures,
    _aggregate_event_usage,
    _bounded_evidence_from_tool_output,
    _graph_labels_from_artifacts,
    _merge_bounded_evidence,
    _provider_response_fields,
    _redact_mapping,
    _tool_evaluation_output,
)
from backend.utils.chat_errors import AIServiceCapacity, UserFacingChatError
from backend.utils.chat_limits import (
    ChatTurnContext,
    EvaluationBudgetExceeded,
    EvaluationBudgetUnavailable,
    bind_chat_turn,
    current_evaluation_budget,
    provider_status_code,
)
from backend.utils.chat_tracing import without_automatic_tracing
from backend.workflows.learner_reflex import ReflexLearnerWorkflow


def get_workflow() -> ReflexLearnerWorkflow:
    """Creates a session-local wrapper so cached production clients cannot bypass guards."""
    budget = current_evaluation_budget()
    if budget is None:
        raise EvaluationBudgetUnavailable(
            "headless service evaluation requires the guarded runner"
        )
    if not hasattr(budget, "runtime_workflow"):
        budget.runtime_workflow = ReflexLearnerWorkflow()
    return budget.runtime_workflow


def _disable_tavily_transport_retries(wrapper: ReflexLearnerWorkflow) -> None:
    from functools import partial

    from urllib3.util import Retry

    session = wrapper._workflow.search_engine.session
    for adapter in session.adapters.values():
        adapter.max_retries = Retry.from_int(0)
    session.post = partial(session.post, allow_redirects=False)


def _openrouter_serving_route(body, roles):
    route = body.get("provider")
    only = route.get("only") if isinstance(route, dict) else None
    if (
        len(roles) == 1
        and isinstance(only, list)
        and len(only) == 1
        and isinstance(only[0], str)
        and only[0]
        and route.get("allow_fallbacks") is False
        and not body.get("models")
        and not body.get("route")
    ):
        return {
            "role": next(iter(roles)),
            "requested_model": body.get("model"),
            "requested_provider": only[0],
            "require_parameters": route.get("require_parameters"),
        }
    return None


_SSE_FRAME_END = re.compile(rb"(?>\r\n|\r|(?<!\r)\n){2}")
_MAX_SERVING_FRAME_BYTES = 64 * 1024
_SERVING_FIELDS = {
    "model": "observed_model",
    "provider": "observed_provider",
    "system_fingerprint": "system_fingerprint",
}


class ProviderServingMismatch(UserFacingChatError, EvaluationBudgetUnavailable):
    """A verifiable serving contradiction ended a guarded evaluation submit."""

    reason = "provider_serving_mismatch"
    user_message = "The evaluation stopped because the serving identity changed."


class EvaluationTransferBlocked(UserFacingChatError, EvaluationBudgetUnavailable):
    """Stop a guarded evaluation before an excluded value leaves the process."""

    reason = "evaluation_transfer_blocked"
    user_message = "The evaluation transfer policy blocked an outgoing request."


class ProviderStreamCapacity(AIServiceCapacity):
    """The upstream sent an explicit capacity error inside an HTTP 200 stream."""

    status_code = 429


def _configured_route_digest(route):
    return content_sha256(
        [
            "openrouter",
            route["requested_model"],
            route["requested_provider"].casefold(),
            route["require_parameters"],
        ]
    )


def _wire_serving_fields(payload):
    return {
        key: value
        for field, key in _SERVING_FIELDS.items()
        if isinstance(value := payload.get(field), str) and value.strip()
    }


def _observe_openrouter_stream(
    response, route, serving_by_id, attempt=None, verify=None, *, stop_on_capacity=False
):
    """Inspect bounded SSE frames while the SDK consumes its existing byte stream."""
    # The SDK drops explicit upstream provider metadata during SSE decoding.
    original_bytes = response.aiter_bytes
    response_id = None
    proof = {}
    observed = dict.fromkeys(_SERVING_FIELDS.values())
    proof_valid = True
    discarding = False

    def invalidate():
        nonlocal proof_valid
        proof_valid = False
        # A response can lose identity proof while later frames still carry
        # a positive contradiction before the next dispatch.
        return verify is not None or stop_on_capacity

    def finish():
        if proof_valid and route and serving_by_id.get(response_id) is proof:
            proof.update(route, **observed)
            if attempt is not None:
                attempt["response_id"] = response_id

    def observe_frame(frame):
        nonlocal response_id
        data = b"\n".join(
            line[5:].removeprefix(b" ")
            for line in frame.removeprefix(b"\xef\xbb\xbf").splitlines()
            if line.startswith(b"data:")
        )
        if not data:
            return True
        if data == b"[DONE]":
            finish()
            return False
        try:
            payload = json.loads(data)
        except (ValueError, RecursionError):
            return invalidate()
        if isinstance(payload, dict):
            if verify is not None:
                verify(attempt, _wire_serving_fields(payload))
            error = payload.get("error")
            if (
                stop_on_capacity
                and isinstance(error, dict)
                and error.get("code") == 429
            ):
                if attempt is not None:
                    attempt["stream_error_code"] = 429
                raise ProviderStreamCapacity()
        if not proof_valid:
            return True
        candidate = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(candidate, str) or not candidate:
            return invalidate()
        if response_id is None:
            response_id = candidate
            serving_by_id[candidate] = proof if candidate not in serving_by_id else None
        elif candidate != response_id:
            serving_by_id[candidate] = None
            return invalidate()
        for field, key in _SERVING_FIELDS.items():
            value = payload.get(field)
            if value is None:
                continue
            if not isinstance(value, str):
                return invalidate()
            if not value.strip():
                continue
            if observed[key] not in (None, value):
                return invalidate()
            observed[key] = value
        return True

    def scan_frames(data):
        nonlocal discarding
        start = 0
        for boundary in _SSE_FRAME_END.finditer(data):
            # A trailing CR may be the first byte of a split CRLF.
            if boundary.end() == len(data) and data.endswith(b"\r"):
                break
            end = boundary.start()
            if discarding or end - start > _MAX_SERVING_FRAME_BYTES:
                if not invalidate():
                    return None
                discarding = False
            elif not observe_frame(data[start:end]):
                return None
            start = boundary.end()
        if len(data) - start <= _MAX_SERVING_FRAME_BYTES:
            return data[start:]
        if not invalidate():
            return None
        discarding = True
        # Retain only a possible suffix of a frame delimiter.
        return data[-3:]

    async def observed_bytes(chunk_size=None):
        pending = b""
        try:
            async for chunk in original_bytes(chunk_size=chunk_size):
                if pending is not None:
                    pending = scan_frames(pending + chunk)
                yield chunk
            if pending is not None and not discarding and observe_frame(pending):
                finish()
        except (ProviderServingMismatch, ProviderStreamCapacity):
            with suppress(Exception):
                await response.aclose()
            raise

    response.aiter_bytes = observed_bytes


@contextmanager
def _capture_openrouter_wire_usage(
    wrapper: ReflexLearnerWorkflow,
    *,
    serving_by_id=None,
    attempt_observations=None,
    approved_serving=None,
    fixed_route=False,
    transfer_policy=None,
):
    """Capture JSON usage and, when requested, serving proof on evaluation clients."""
    seen = set()
    captured: dict[str, dict[str, Any] | None] = {}

    request_rows = {}
    stopped = False
    transfer_blocked = False

    def verify(attempt, observed):
        nonlocal stopped
        route = attempt["route"] if attempt else None
        if not route or not 200 <= attempt["http_status"] < 300:
            return
        model, provider = (
            route["requested_model"],
            route["requested_provider"].casefold(),
        )
        prior = attempt.get("observed", {})
        if (
            prior.get("system_fingerprint") is not None
            and observed.get("system_fingerprint") is not None
            and prior["system_fingerprint"] != observed["system_fingerprint"]
        ):
            attempt["deployment_observation_conflict"] = True
        observed = prior | observed
        attempt["observed"] = observed
        observed_model = observed.get("observed_model")
        observed_provider = observed.get("observed_provider")
        fingerprint = observed.get("system_fingerprint")
        approved_sha = approved_serving.get(route["role"], {}).get("observed_sha256")
        expected_deployment = approved_sha is not None and (
            fixed_route or approved_sha != content_sha256([provider, model, None])
        )
        if (
            (observed_model is not None and observed_model != model)
            or (
                observed_provider is not None
                and observed_provider.casefold() != provider
            )
            or (
                fingerprint is not None
                and expected_deployment
                and content_sha256([provider, model, fingerprint]) != approved_sha
            )
        ):
            attempt["serving_contradiction"] = {
                key: value[:256]
                for key, value in observed.items()
                if isinstance(value, str) and value
            }
            stopped = True
            raise ProviderServingMismatch()

    async def before_request(request, roles):
        nonlocal transfer_blocked
        if transfer_blocked:
            raise EvaluationTransferBlocked()
        if stopped:
            raise ProviderServingMismatch()
        if any(row.get("stream_error_code") == 429 for row in attempt_observations):
            raise ProviderStreamCapacity()
        row = {"route": None, "http_status": None}
        attempt_observations.append(row)
        try:
            body = json.loads(request.content)
            if isinstance(body, dict):
                row["route"] = _openrouter_serving_route(body, roles)
        except (TypeError, ValueError, AttributeError):
            pass
        route = row["route"]
        if approved_serving is not None and (
            not route
            or request.method != "POST"
            or str(request.url) != "https://openrouter.ai/api/v1/chat/completions"
            or set(body["provider"]) - {"only", "allow_fallbacks", "require_parameters"}
            or {"models", "route", "plugins"} & body.keys()
            or _configured_route_digest(route)
            != approved_serving.get(route["role"], {}).get("configured_sha256")
        ):
            row.update(route=None, configuration_rejected=True)
            raise ProviderServingMismatch()
        if transfer_policy is not None and transfer_policy.contains(body):
            transfer_blocked = True
            raise EvaluationTransferBlocked()
        request_rows[id(request)] = row

    async def after_response(response: Any, roles: set[str]) -> None:
        attempt = (
            request_rows.pop(id(response.request), None)
            if attempt_observations is not None
            else None
        )
        if attempt is not None:
            attempt["http_status"] = response.status_code
        content_type = response.headers.get("content-type", "").lower()
        is_json = "application/json" in content_type
        observe_sse = serving_by_id is not None and "text/event-stream" in content_type
        if not is_json and not observe_sse:
            return
        try:
            request_body = json.loads(response.request.content)
            if not isinstance(request_body, dict):
                return
            if request_body.get("stream") is True and (
                observe_sse or approved_serving is None
            ):
                if observe_sse:
                    route = _openrouter_serving_route(request_body, roles)
                    _observe_openrouter_stream(
                        response,
                        route,
                        serving_by_id,
                        attempt,
                        verify if approved_serving is not None else None,
                        stop_on_capacity=approved_serving is not None,
                    )
                return
            if not is_json:
                return
            await response.aread()
            payload = response.json()
            if approved_serving is not None and isinstance(payload, dict):
                verify(attempt, _wire_serving_fields(payload))
            if not isinstance(payload, dict) or not isinstance(payload.get("id"), str):
                return
            request_id = payload["id"]
            if not request_id:
                return
            if attempt is not None:
                attempt["response_id"] = request_id
            usage = payload.get("usage")
            value = {
                key: usage[key]
                for key in (
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "input_tokens",
                    "output_tokens",
                )
                if isinstance(usage, dict) and key in usage
            }
            # Duplicate response IDs cannot be matched safely, even with equal data.
            captured[request_id] = value if request_id not in captured else None
            if serving_by_id is not None:
                serving_by_id[request_id] = (
                    None
                    if request_id in serving_by_id
                    else _openrouter_serving_route(request_body, roles)
                )
                if serving := serving_by_id[request_id]:
                    serving.update(
                        (key, payload.get(field))
                        for field, key in _SERVING_FIELDS.items()
                    )
        except ProviderServingMismatch:
            with suppress(Exception):
                await response.aclose()
            raise
        except Exception:
            # Diagnostics must never change request behavior or expose payloads.
            return

    client_roles = {}

    def remove_hook(entries, hook):
        if hook in entries:
            entries.remove(hook)

    def visit(value: Any, role: str) -> None:
        if value is None or (id(value), role) in seen:
            return
        seen.add((id(value), role))
        sdk = getattr(value, "client", None)
        client = getattr(getattr(sdk, "sdk_configuration", None), "async_client", None)
        if client is not None and hasattr(client, "event_hooks"):
            entries = client.event_hooks["response"]
            if id(entries) not in client_roles:
                client_roles[id(entries)] = set()
                hook = partial(after_response, roles=client_roles[id(entries)])
                cleanup.callback(remove_hook, entries, hook)
                entries.append(hook)
                if attempt_observations is not None:
                    request_entries = client.event_hooks["request"]
                    request_hook = partial(
                        before_request, roles=client_roles[id(entries)]
                    )
                    cleanup.callback(remove_hook, request_entries, request_hook)
                    request_entries.append(request_hook)
            client_roles[id(entries)].add(role)
        for attr in ("bound", "steps", "steps__"):
            child = getattr(value, attr, None)
            if isinstance(child, dict):
                for item in child.values():
                    visit(item, role)
            elif isinstance(child, (list, tuple)):
                for item in child:
                    visit(item, role)
            elif child is not None:
                visit(child, role)

    with ExitStack() as cleanup:
        workflow = getattr(wrapper, "_workflow", None)
        for role in (
            "orchestrator",
            "retriever",
            "researcher_with_tools",
            "researcher_structured",
            "analyst",
            "mentor",
            "visualizer",
        ):
            visit(getattr(workflow, role, None), role)
        yield captured


def serving_attempt_rows(
    attempts, serving_by_id, reservations, *, approved_serving=None, fixed_route=False
):
    """Project private transport observations, retaining gaps in reserved attempts."""
    rows = []
    for attempt in attempts:
        route = attempt["route"] or {}
        requested = route.get("requested_model")
        provider = route.get("requested_provider")
        contradiction = attempt.get("serving_contradiction")
        serving = contradiction or serving_by_id.get(attempt.get("response_id")) or {}
        if fixed_route and not contradiction:
            serving = attempt.get("observed", serving)
        actual = serving.get("observed_provider")
        model = serving.get("observed_model")
        fingerprint = serving.get("system_fingerprint")
        fingerprint = fingerprint if isinstance(fingerprint, str) else None
        verified = (
            not contradiction
            and isinstance(provider, str)
            and isinstance(actual, str)
            and provider.casefold() == actual.casefold()
            and isinstance(model, str)
            and model == requested
            and isinstance(attempt["http_status"], int)
            and 200 <= attempt["http_status"] < 300
            and (fixed_route or serving.get("role") == route.get("role"))
        )
        observed_sha256 = (
            content_sha256([actual.casefold(), model, fingerprint])
            if verified
            else None
        )
        approved = (approved_serving or {}).get(route.get("role"), {})
        if (
            not fixed_route
            and approved
            and (
                fingerprint is None
                or approved.get("observed_sha256")
                == content_sha256([provider.casefold(), requested, None])
            )
        ):
            observed_sha256 = None
        observation = {
            "role": route.get("role"),
            "configured_sha256": _configured_route_digest(route) if route else None,
            "observed_sha256": observed_sha256,
            "http_status": attempt["http_status"],
            "requested_model": requested,
            "requested_upstream": provider,
            "observed_model": model,
            "observed_upstream": actual,
            "system_fingerprint": fingerprint,
        }
        if contradiction:
            observation["availability"] = "serving_contradiction"
        elif attempt.get("configuration_rejected"):
            observation["availability"] = "serving_configuration_unverified"
        if "stream_error_code" in attempt:
            observation["stream_error_code"] = attempt["stream_error_code"]
        if fixed_route:
            observation["require_parameters"] = route.get("require_parameters")
            if attempt.get("deployment_observation_conflict"):
                observation["availability"] = "serving_contradiction"
        rows.append(observation)
    rows.extend(
        {
            "role": None,
            "configured_sha256": None,
            "observed_sha256": None,
            "availability": "reservation_without_observed_dispatch",
        }
        for _ in range(max(0, reservations - len(rows)))
    )
    return rows


def _raise_capacity_stop(exc: BaseException) -> None:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if provider_status_code(current) == 429:
            raise EvaluationBudgetUnavailable(
                "provider HTTP 429 stopped the batch; refresh quota before resuming"
            ) from None
        current = current.__cause__ or current.__context__


def _evaluation_retryable(exc: BaseException) -> bool:
    """Permit only concrete transport errors or explicit 5xx responses."""
    import httpx

    status = provider_status_code(exc)
    if status is not None:
        return 500 <= status <= 599
    return isinstance(
        exc, (TimeoutError, ConnectionError, httpx.TimeoutException, httpx.NetworkError)
    )


@contextmanager
def _evaluation_retry_guard():
    # The production retry token and limits remain in force. Narrow only the
    # classifier used by this isolated evaluation runner, then restore it.
    import backend.workflows.learner as learner

    original = learner.is_transient_provider_error

    def classify(exc: BaseException) -> bool:
        return (
            _evaluation_retryable(exc) if current_evaluation_budget() else original(exc)
        )

    learner.is_transient_provider_error = classify
    try:
        yield
    finally:
        learner.is_transient_provider_error = original


async def run_controlled_live_scenario(
    scenario: RuntimeScenario,
    *,
    repetition: int = 1,
    recursion_limit: int = RECURSION_LIMIT,
    diagnostics_path: Path | None = None,
) -> RuntimeRecord:
    """Invokes the same compiled graph used by Reflex with explicit turn context.

    The caller is responsible for the command-level live-call confirmation and
    Tavily guard. This function never loads, rebuilds, or mutates retrieval data.
    """
    wrapper = get_workflow()
    wrapper._ensure_initialized()
    if current_evaluation_budget() is not None:
        _disable_tavily_transport_retries(wrapper)
    graph = wrapper._graph
    if graph is None:
        raise RuntimeError("learner workflow did not initialize")

    run_id = str(uuid.uuid4())
    checkpoint_ns = (
        f"runtime-eval:{scenario.id}:v{scenario.version}:r{repetition}:{run_id}"
    )
    thread_id = str(uuid.uuid4())
    messages = wrapper._convert_messages(scenario.input.message_history)
    from langchain_core.messages import HumanMessage

    messages.append(HumanMessage(content=scenario.input.user_message))
    initial_state = {
        "messages": messages,
        "session_summary": scenario.input.session_summary,
        "request_scope": "unclassified",
        "routing_validated": False,
        "retrieval_status": "not_run",
        "retriever_empty": False,
        "sources_exhausted": False,
    }
    config = {
        "recursion_limit": recursion_limit,
        "configurable": {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns},
        "metadata": {
            "evaluation_suite": "runtime_graph_rag",
            "evaluation_case_id": scenario.id,
            "evaluation_case_version": scenario.version,
            "evaluation_repetition": repetition,
            "evaluation_run_id": run_id,
        },
        "tags": ["runtime-evaluation", scenario.id],
    }
    turn_context = ChatTurnContext(
        visitor_id=f"runtime-eval-{run_id}",
        session_id=checkpoint_ns,
        turn_id=run_id,
    )

    with (
        without_automatic_tracing(),
        bind_chat_turn(turn_context),
        _evaluation_retry_guard(),
        _capture_openrouter_wire_usage(wrapper) as wire_usage_by_id,
    ):
        return await record_live_events(
            graph.astream_events(initial_state, config=config, version="v2"),
            scenario,
            wrapper,
            turn_context,
            run_id=run_id,
            thread_id=thread_id,
            checkpoint_ns=checkpoint_ns,
            input_message_count=len(messages),
            repetition=repetition,
            wire_usage_by_id=wire_usage_by_id,
            diagnostics_path=diagnostics_path,
            settings=KnowledgeGraphSearchSettings(),
            started=time.monotonic(),
        )


async def record_live_events(
    events,
    scenario: RuntimeScenario,
    wrapper: ReflexLearnerWorkflow,
    turn_context: ChatTurnContext,
    *,
    run_id: str,
    thread_id: str,
    checkpoint_ns: str,
    input_message_count: int,
    repetition: int,
    wire_usage_by_id: dict,
    settings: KnowledgeGraphSearchSettings,
    started: float,
    diagnostics_path: Path | None = None,
    event_clock=time.monotonic,
    serving_by_id: dict | None = None,
    capture_web_result: Callable[
        [str, ToolObservation, Any], EvidenceObservation | None
    ]
    | None = None,
) -> RuntimeRecord:
    """Convert a single graph event stream into the native runtime record."""
    agent_sequence: list[str] = []
    route_decisions: list[str] = []
    retrieval_statuses: list[str] = []
    tools_by_run_id: dict[str, ToolObservation] = {}
    raw_graph_output: Any = None
    providers: list[ProviderObservation] = []
    serving_observations = {}
    observed_serving_ids: set[str] = set()
    observed_wire_ids: set[str] = set()
    failures: list[FailureObservation] = []
    final_state: dict[str, Any] = {}
    trace_status = "success"
    invocations = {}
    try:
        async for event in events:
            observed_at = event_clock()
            event_type = str(event.get("event") or "")
            name = str(event.get("name") or "")
            event_run_id = str(event.get("run_id") or "")
            metadata = (
                event.get("metadata") if isinstance(event.get("metadata"), dict) else {}
            )
            node = str(metadata.get("langgraph_node") or "")
            data = event.get("data") if isinstance(event.get("data"), dict) else {}

            if diagnostics_path is not None:
                _write_live_diagnostic(diagnostics_path, event, turn_context)

            if (
                event_type == "on_chain_start"
                and name == node
                and node
                in {
                    "orchestrator",
                    "retriever",
                    "researcher",
                    "analyst",
                    "mentor",
                    "visualizer",
                }
            ):
                invocations.setdefault(
                    event_run_id,
                    {
                        "kind": "agent",
                        "name": node,
                        "start_offset": observed_at - started,
                        "end_offset": None,
                        "outcome": "incomplete",
                    },
                )
                if not agent_sequence or agent_sequence[-1] != node:
                    agent_sequence.append(node)
            elif event_type in {"on_chain_end", "on_chain_error"} and name == node:
                invocation = invocations.get(event_run_id)
                if invocation and invocation["kind"] == "agent":
                    invocation.update(
                        end_offset=observed_at - started,
                        outcome="completed"
                        if event_type == "on_chain_end"
                        else "failed",
                    )
                output = data.get("output")
                if isinstance(output, dict):
                    if node == "orchestrator" and output.get("next_step"):
                        route_decisions.append(str(output["next_step"]))
                    if node == "retriever" and output.get("retrieval_status"):
                        retrieval_statuses.append(str(output["retrieval_status"]))
            elif event_type == "on_tool_start":
                invocations.setdefault(
                    event_run_id,
                    {
                        "kind": "tool",
                        "name": name,
                        "start_offset": observed_at - started,
                        "end_offset": None,
                        "outcome": "incomplete",
                    },
                )
                arguments = (
                    _redact_mapping(data["input"])
                    if isinstance(data.get("input"), dict)
                    else {}
                )
                tools_by_run_id[event_run_id] = ToolObservation(
                    run_id=event_run_id,
                    name=name,
                    node=node,
                    arguments=arguments,
                    status="running",
                )
            elif event_type in {"on_tool_end", "on_tool_error"}:
                invocation = invocations.get(event_run_id)
                if invocation and invocation["kind"] == "tool":
                    invocation.update(
                        end_offset=observed_at - started,
                        outcome="completed"
                        if event_type == "on_tool_end"
                        else "failed",
                    )
                observation = tools_by_run_id.get(event_run_id)
                same_web_call = (
                    capture_web_result is not None
                    and event_type == "on_tool_end"
                    and name == "deep_web_research"
                    and bool(event_run_id)
                    and observation is not None
                    and observation.status == "running"
                    and observation.name == name
                    and observation.node == node == "researcher"
                )
                if observation is None:
                    observation = ToolObservation(
                        run_id=event_run_id,
                        name=name,
                        node=node,
                    )
                    tools_by_run_id[event_run_id] = observation
                observation.status = (
                    "success" if event_type == "on_tool_end" else "error"
                )
                output = _tool_evaluation_output(name, data.get("output"))
                captured = (
                    capture_web_result(scenario.id, observation, output)
                    if same_web_call
                    else None
                )
                if captured is not None:
                    observation.evidence_ids = [captured.evidence_id]
                    observation.bounded_evidence = [captured]
                else:
                    observation.evidence_ids = sorted(_find_evidence_ids(output))
                    observation.bounded_evidence = (
                        []
                        if same_web_call and output is None
                        else _bounded_evidence_from_tool_output(
                            output, tool_name=name, arguments=observation.arguments
                        )
                    )
                if name == "get_subgraphs_to_visualize" and event_type == "on_tool_end":
                    raw_graph_output = output
                if event_type == "on_tool_error":
                    tool_error = data.get("error")
                    if isinstance(
                        tool_error,
                        (EvaluationBudgetExceeded, EvaluationBudgetUnavailable),
                    ):
                        raise tool_error
                    if isinstance(tool_error, BaseException):
                        _raise_capacity_stop(tool_error)
                    failures.append(
                        FailureObservation(
                            code="tool_error", node=node, run_id=event_run_id
                        )
                    )
            elif event_type == "on_chat_model_end":
                output = data.get("output")
                metadata_value = getattr(output, "response_metadata", {})
                response_metadata = (
                    metadata_value if isinstance(metadata_value, dict) else {}
                )
                usage_metadata = getattr(output, "usage_metadata", {}) or {}
                response_id = response_metadata.get("id")
                wire_usage = (
                    wire_usage_by_id.get(response_id)
                    if isinstance(response_id, str)
                    else None
                )
                if isinstance(wire_usage, dict):
                    observed_wire_ids.add(response_id)
                    response_metadata = {
                        **response_metadata,
                        "token_usage": wire_usage,
                    }
                configured_adapter = metadata.get("ls_provider")
                observed_adapter = response_metadata.get("model_provider")
                normalized_untrusted = (
                    name == "ChatOpenRouter"
                    or "openrouter" in (configured_adapter, observed_adapter)
                    or not (configured_adapter or name == "ChatOllama")
                )
                content = getattr(output, "content", "")
                tool_calls = getattr(output, "tool_calls", []) or []
                provider = ProviderObservation(
                    # Multiple callbacks for one response share the wire identity.
                    run_id=(
                        f"wire-response:{response_id}"
                        if isinstance(wire_usage, dict)
                        else event_run_id
                    ),
                    node=node,
                    configured_provider=str(metadata.get("ls_provider") or ""),
                    configured_model=str(metadata.get("ls_model_name") or ""),
                    status="success",
                    **_provider_response_fields(
                        response_metadata,
                        usage_metadata,
                        normalized_untrusted=normalized_untrusted,
                        wire_captured=isinstance(wire_usage, dict),
                    ),
                    content_present=bool(str(content or "").strip()),
                    tool_call_count=len(tool_calls),
                    configured_output_token_limit=_int_or_none(
                        metadata.get("ls_max_tokens")
                        or metadata.get("max_tokens")
                        or metadata.get("num_predict")
                    ),
                )
                providers.append(provider)
                if serving_by_id is not None and isinstance(response_id, str):
                    observed = serving_by_id.get(response_id)
                    if observed and (
                        observed["role"] == node
                        or (
                            node == "researcher"
                            and observed["role"]
                            in {"researcher_with_tools", "researcher_structured"}
                            and name == observed["role"]
                        )
                    ):
                        provider.role = observed["role"]
                        # The SDK may omit the upstream provider from its normalized message.
                        if not provider.provider and isinstance(
                            observed["observed_provider"], str
                        ):
                            provider.provider = observed["observed_provider"]
                        if response_id not in observed_serving_ids:
                            serving_observations[provider.run_id] = observed
                            observed_serving_ids.add(response_id)
                if provider.stop_reason == "length":
                    failures.append(
                        FailureObservation(
                            code=(
                                "model_output_truncated"
                                if not provider.content_present
                                and not provider.tool_call_count
                                else "model_output_length_limit"
                            ),
                            node=node,
                            run_id=event_run_id,
                        )
                    )
            elif event_type == "on_chain_end" and name == "LangGraph":
                output = data.get("output")
                if isinstance(output, dict):
                    final_state = output
    except (EvaluationBudgetExceeded, EvaluationBudgetUnavailable) as exc:
        if diagnostics_path is not None:
            _write_live_exception(diagnostics_path, exc, turn_context)
        raise
    except Exception as exc:
        if diagnostics_path is not None:
            _write_live_exception(diagnostics_path, exc, turn_context)
        _raise_capacity_stop(exc)
        if diagnostics_path is not None:
            raise RuntimeError(
                f"controlled live execution stopped: {_diagnostic_text(exc)}"
            ) from exc
        trace_status = "error"
        code = _live_error_code(exc)
        failures.append(FailureObservation(code=code, node="workflow"))

    graph_terminal = event_clock() - started
    # A JSON response may be rejected by SDK validation before a model-end
    # callback exists. Preserve its uniquely identified wire fields separately.
    for response_id, wire_usage in wire_usage_by_id.items():
        if response_id not in observed_wire_ids and isinstance(wire_usage, dict):
            providers.append(
                ProviderObservation(
                    run_id=f"wire-response:{response_id}",
                    status="response_observed",
                    **_provider_response_fields(
                        {"token_usage": wire_usage}, {}, wire_captured=True
                    ),
                )
            )

    tools = list(tools_by_run_id.values())
    graph_observation = _live_graph_observation(
        raw_graph_output, final_state.get("visual_artifacts")
    )

    final_response = _live_final_response(final_state, input_message_count)
    response_origin = "graph_message" if final_response else "unavailable"
    if (
        not final_response
        and trace_status == "success"
        and not graph_observation.artifact_count
    ):
        final_response = wrapper._get_fallback_message(final_state)
        response_origin = "application_fallback_reconstruction"
    if graph_observation.artifact_count:
        output_modality = "graph"
    elif final_response:
        output_modality = "text"
    elif trace_status == "error":
        output_modality = "error"
    else:
        output_modality = "none"

    retrieval_outcome = _live_retrieval_outcome(retrieval_statuses, providers, tools)
    if retrieval_outcome == "invalid_model_output":
        failures.append(
            FailureObservation(code="invalid_retriever_output", node="retriever")
        )
    elif retrieval_outcome == "no_tool_call":
        failures.append(
            FailureObservation(code="retriever_no_tool_call", node="retriever")
        )
    sources_exhausted = bool(final_state.get("sources_exhausted", False))
    if sources_exhausted:
        failures.append(FailureObservation(code="sources_exhausted"))

    usage = _aggregate_event_usage(
        providers, attempted=turn_context.llm_provider_attempts
    )
    usage.latency_seconds = graph_terminal
    usage.logical_llm_calls = turn_context.logical_llm_calls
    usage.provider_attempts = turn_context.llm_provider_attempts
    usage.retries = turn_context.retries_used
    usage.tavily_searches = turn_context.tavily_attempts
    usage.turn_telemetry = {
        "input_tokens": turn_context.input_tokens,
        "output_tokens": turn_context.output_tokens,
        "total_tokens": turn_context.total_tokens,
        "availability": "unknown",
    }
    evidence_ids = sorted(
        {evidence_id for tool in tools for evidence_id in tool.evidence_ids}
        | set(graph_observation.node_ids)
    )
    bounded_evidence = _merge_bounded_evidence(
        item for tool in tools for item in tool.bounded_evidence
    )
    evidence_tools_observed = any(
        tool.name
        in {"search_knowledge_base", "deep_web_research", "get_subgraphs_to_visualize"}
        for tool in tools
    )
    worker_sequence = [name for name in agent_sequence if name != "orchestrator"]
    serving = _fixed_serving_provenance(
        providers, serving_observations, turn_context.llm_provider_attempts
    )
    return RuntimeRecord(
        scenario_id=scenario.id,
        scenario_version=scenario.version,
        run_id=run_id,
        repetition=repetition,
        source_mode="controlled_live",
        trace_status=trace_status,
        input=scenario.input,
        agent_sequence=agent_sequence,
        worker_sequence=worker_sequence,
        route_decisions=route_decisions,
        tools=tools,
        providers=providers,
        retrieval_statuses=retrieval_statuses,
        retrieval_outcome=retrieval_outcome,
        request_scope=str(final_state.get("request_scope") or "unclassified"),
        sources_exhausted=sources_exhausted,
        final_response=final_response,
        output_modality=output_modality,
        graph=graph_observation,
        evidence_ids=evidence_ids,
        bounded_evidence=bounded_evidence,
        evidence_capture_status=(
            "captured"
            if bounded_evidence
            else ("unavailable" if evidence_tools_observed else "not_applicable")
        ),
        action_signatures=_action_signatures(worker_sequence, tools),
        failures=failures,
        terminated=(
            trace_status == "success"
            and (
                final_state.get("next_step") == "__end__"
                or route_decisions[-1:] == ["__end__"]
            )
        ),
        usage=usage,
        provenance={
            **({"serving": serving} if serving else {}),
            "response_origin": response_origin,
            "source_configuration_status": "verified",
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "evaluation_run_id": run_id,
            "analyst_retrieval_mode": settings.analyst_retrieval_mode,
            "visualizer_retrieval_mode": settings.visualizer_retrieval_mode,
            "graph_measurement": {
                "boundary": "controlled_workflow",
                "unit": "seconds",
                "terminal_offset": graph_terminal,
                "invocations": list(invocations.values()),
                "first_useful_output": None,
                "first_useful_output_reason": "presentation_not_exercised",
            },
        },
    )


def _fixed_serving_provenance(providers, observations, attempts):
    """Accept one verified route and serving identity per role and accounted send."""
    if (
        not attempts
        or len(observations) != attempts
        or len({event.run_id for event in providers}) != attempts
    ):
        return None
    configured, served = {}, {}
    for event in providers:
        wire = observations.get(event.run_id)
        if not wire:
            return None
        requested = wire["requested_model"]
        provider = wire["requested_provider"]
        actual = wire["observed_provider"]
        if (
            not requested
            or requested == "openrouter/free"
            or provider.casefold() == "openrouter"
            or requested != event.configured_model
            or event.configured_provider != "openrouter"
            or requested != wire["observed_model"]
            or requested != event.model
            or not isinstance(actual, str)
            or actual.casefold() != provider.casefold()
            or not event.provider
            or actual.casefold() != event.provider.casefold()
        ):
            return None
        route = [
            event.configured_provider,
            requested,
            provider.casefold(),
            wire["require_parameters"],
        ]
        fingerprint = wire["system_fingerprint"]
        identity = [
            actual.casefold(),
            event.model,
            fingerprint if isinstance(fingerprint, str) else None,
        ]
        if (
            configured.setdefault(event.role, route) != route
            or served.setdefault(event.role, identity) != identity
        ):
            return None
    return {
        "configured_sha256": content_sha256(configured),
        "observed_sha256": content_sha256(served),
        "fallback_disabled": True,
    }


def _diagnostic_text(value: Any) -> str:
    text = str(value)
    for key, secret in os.environ.items():
        if (
            secret
            and len(secret) >= 8
            and any(
                token in key.lower() for token in ("key", "token", "secret", "password")
            )
        ):
            text = text.replace(secret, "[REDACTED]")
    return re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[REDACTED]", text)[:1024]


def _bounded_diagnostic(value: Any, depth: int = 0) -> Any:
    if isinstance(value, dict) and depth < 6:
        return {
            _diagnostic_text(key)[:128]: _bounded_diagnostic(item, depth + 1)
            for key, item in list(_redact_mapping(value).items())[:16]
        }
    if isinstance(value, (list, tuple)) and depth < 6:
        return [_bounded_diagnostic(item, depth + 1) for item in value[:8]]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _diagnostic_text(value)


def _append_diagnostic(
    path: Path, item: dict[str, Any], context: ChatTurnContext
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    budget = current_evaluation_budget()
    item["attempts"] = context.llm_provider_attempts
    item["retries"] = context.retries_used
    item["guard"] = budget.provenance() if budget else {}
    bounded = _bounded_diagnostic(item)
    encoded = json.dumps(bounded, ensure_ascii=False)
    if len(encoded) >= 16000:
        # Preserve useful prefixes and guard evidence even for pathological payloads.
        retained = {
            key: bounded[key]
            for key in (
                "event",
                "name",
                "node",
                "run_id",
                "configured_provider",
                "configured_model",
                "content",
                "routing_output",
                "response_metadata",
                "attempts",
                "retries",
                "reservation_ids",
                "job_ids",
            )
            if key in bounded
        }
        if bounded.get("exception_chain"):
            retained["exception_chain"] = [
                {
                    key: entry[key]
                    for key in ("type", "message", "status")
                    if key in entry
                }
                for entry in bounded["exception_chain"][:5]
            ]
        retained["truncated"] = True
        encoded = json.dumps(retained, ensure_ascii=False)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(encoded + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_live_diagnostic(
    path: Path, event: dict[str, Any], context: ChatTurnContext
) -> None:
    event_type = str(event.get("event") or "")
    if event_type not in {
        "on_chain_start",
        "on_chain_end",
        "on_chain_error",
        "on_chat_model_end",
        "on_chat_model_error",
        "on_tool_start",
        "on_tool_end",
        "on_tool_error",
    }:
        return
    metadata = event.get("metadata") if isinstance(event.get("metadata"), dict) else {}
    node = str(metadata.get("langgraph_node") or "")
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    item = {
        "event": event_type,
        "name": _diagnostic_text(event.get("name") or ""),
        "node": node,
        "run_id": str(event.get("run_id") or ""),
        "configured_provider": str(metadata.get("ls_provider") or ""),
        "configured_model": str(metadata.get("ls_model_name") or ""),
    }
    output = data.get("output")
    if event_type == "on_chat_model_end":
        item["content"] = (
            _diagnostic_text(getattr(output, "content", ""))
            if node == "orchestrator"
            else "[not captured]"
        )
        item["tool_calls"] = _redact_mapping(
            {"calls": getattr(output, "tool_calls", []) or []}
        )["calls"]
        item["response_metadata"] = _redact_mapping(
            getattr(output, "response_metadata", {}) or {}
        )
    elif event_type == "on_chain_end" and node == "orchestrator":
        item["routing_output"] = _diagnostic_text(output)
    elif event_type == "on_tool_start":
        item["arguments"] = (
            _redact_mapping(data.get("input"))
            if isinstance(data.get("input"), dict)
            else {}
        )
    elif event_type.endswith("error"):
        error = data.get("error")
        item["error_type"] = type(error).__name__
        if isinstance(error, BaseException):
            item["error_message"] = _diagnostic_text(error)
            item["http_status"] = provider_status_code(error)
    _append_diagnostic(path, item, context)


def _write_live_exception(
    path: Path, exc: BaseException, context: ChatTurnContext
) -> None:
    chain = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(chain) < 5:
        seen.add(id(current))
        chain.append(
            {
                "type": type(current).__name__,
                "message": _diagnostic_text(current),
                "status": provider_status_code(current),
                "stack": [
                    {
                        "file": frame.filename,
                        "line": frame.lineno,
                        "function": frame.name,
                    }
                    for frame in traceback.extract_tb(current.__traceback__)[-8:]
                ],
            }
        )
        current = current.__cause__ or current.__context__
    _append_diagnostic(path, {"event": "exception", "exception_chain": chain}, context)


def _live_graph_observation(raw_output: Any, artifacts: Any) -> GraphObservation:
    raw_output = _tool_evaluation_output("get_subgraphs_to_visualize", raw_output)
    artifact_count = len(artifacts) if isinstance(artifacts, list) else 0
    artifact_labels, artifact_edges = _graph_labels_from_artifacts(artifacts)
    if not isinstance(raw_output, (list, tuple)) or len(raw_output) < 2:
        return GraphObservation(
            artifact_count=artifact_count,
            node_labels=artifact_labels,
            labeled_edges=artifact_edges,
            capture_status=(
                "captured"
                if artifact_labels and artifact_edges
                else ("unavailable" if artifact_count else "not_applicable")
            ),
        )
    raw_nodes, raw_edges = raw_output[0], raw_output[1]
    node_ids: list[str] = []
    node_labels: dict[str, str] = {}
    if isinstance(raw_nodes, list):
        for node in raw_nodes[:25]:
            if isinstance(node, dict):
                node_id = str(node.get("id") or node.get("node_id") or "")
                label = str(node.get("label") or node.get("name") or "")
            else:
                node_id, label = str(node), ""
            if node_id:
                node_ids.append(node_id)
                if label:
                    node_labels[node_id] = label[:200]
    edges: list[tuple[str, str, str]] = []
    if isinstance(raw_edges, list):
        for edge in raw_edges[:35]:
            if isinstance(edge, dict):
                subject = str(edge.get("source") or edge.get("subject") or "")
                predicate = str(edge.get("predicate") or edge.get("label") or "")
                object_ = str(edge.get("target") or edge.get("object") or "")
            elif isinstance(edge, (list, tuple)) and len(edge) == 3:
                subject, predicate, object_ = map(str, edge)
            else:
                continue
            if subject and predicate and object_:
                edges.append((subject, predicate, object_))
    if len(raw_output) > 3 and isinstance(raw_output[3], list):
        for detail in raw_output[3][:25]:
            if isinstance(detail, dict):
                node_id = str(detail.get("id") or "")
                label = str(detail.get("label") or detail.get("name") or "")
                if node_id and label:
                    node_labels[node_id] = label[:200]
    node_ids = list(dict.fromkeys(node_ids))[:25]
    node_set = set(node_ids)
    dangling = sum(
        left not in node_set or right not in node_set for left, _, right in edges
    )
    labeled_edges = [
        (node_labels[left], predicate, node_labels[right])
        for left, predicate, right in edges
        if left in node_labels and right in node_labels
    ][:35]
    if not node_labels:
        node_labels = artifact_labels
    if not labeled_edges:
        labeled_edges = artifact_edges

    capture_status = (
        "captured"
        if node_labels and labeled_edges
        else (
            "unavailable" if node_ids or edges or artifact_count else "not_applicable"
        )
    )
    return GraphObservation(
        artifact_count=artifact_count,
        node_ids=node_ids,
        edges=edges,
        dangling_edge_count=dangling,
        node_labels=node_labels,
        labeled_edges=labeled_edges,
        capture_status=capture_status,
    )


def _live_final_response(final_state: dict[str, Any], input_message_count: int) -> str:
    messages = final_state.get("messages")
    if not isinstance(messages, list):
        return ""
    current_turn_start = input_message_count
    for index in range(len(messages) - 1, -1, -1):
        if getattr(messages[index], "type", None) == "human":
            current_turn_start = index + 1
            break
    for message in reversed(messages[current_turn_start:]):
        additional = getattr(message, "additional_kwargs", {}) or {}
        if additional.get("agent") in {"[ANALYST]", "[MENTOR]"}:
            return str(getattr(message, "content", "") or "")
    return ""


def _live_retrieval_outcome(
    statuses: list[str],
    providers: list[ProviderObservation],
    tools: list[ToolObservation],
) -> str:
    if not statuses:
        return "not_run"
    status = statuses[-1]
    if status == "adequate":
        return "adequate"
    if any(
        provider.node == "retriever"
        and provider.stop_reason == "length"
        and not provider.content_present
        and not provider.tool_call_count
        for provider in providers
    ):
        return "invalid_model_output"
    if status == "no_results" and any(
        tool.name in {"search_knowledge_base", "get_subgraphs_to_visualize"}
        for tool in tools
    ):
        return "true_empty"
    return "no_tool_call" if status == "no_results" else status


def _find_evidence_ids(value: Any) -> set[str]:
    from backend.evaluation.runtime_evaluation import _find_evidence_ids as find_ids

    return find_ids(value)


def _live_error_code(exc: BaseException) -> str:
    if isinstance(exc, (EvaluationBudgetExceeded, EvaluationBudgetUnavailable)):
        return exc.reason
    text = f"{type(exc).__name__}: {exc}".casefold()
    if "responseinvalid" in text or "outputparser" in text or "validation" in text:
        return "structured_output_parse_error"
    if "timeout" in text:
        return "timeout"
    if "recursion" in text:
        return "recursion_limit"
    if any(
        term in text
        for term in ("redis", "pinecone", "neo4j", "memgraph", "mongodb", "storage")
    ):
        return "storage_error"
    if "tavily" in text or "tool" in text:
        return "tool_error"
    if any(term in text for term in ("ollama", "openai", "anthropic", "provider")):
        return "provider_error"
    return "workflow_error"


def _int_or_none(value: Any) -> int | None:
    try:
        return max(0, int(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def _int_or_zero(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0
