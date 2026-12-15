"""Run a selected learner episode through the Reflex application in process."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from backend.configs.search import KnowledgeGraphSearchSettings
from backend.evaluation.evaluation_reporting import (
    FIXED_ROUTE_EVIDENCE_POLICY,
    content_sha256,
    storage_snapshot_identity,
)
from backend.evaluation.learner_tasks import Observation, Submission
from backend.evaluation.private_review import (
    ApplicationReview,
    effective_role_configuration,
)
from backend.evaluation.request_guard import EvaluationGuard
from backend.evaluation.runtime_evaluation import (
    EVIDENCE_ITEM_LIMIT,
    EvidenceObservation,
    FailureObservation,
    RuntimeExpectations,
    RuntimeScenario,
)
from backend.evaluation.runtime_live import (
    ProviderServingMismatch,
    _capture_openrouter_wire_usage,
    _evaluation_retry_guard,
    _raise_capacity_stop,
    record_live_events,
    serving_attempt_rows,
)
from backend.evaluation.task_benchmark import GeneratedTaskSetup, run_task_benchmark
from backend.utils.chat_limits import (
    ChatLimitService,
    EvaluationBudgetExceeded,
    EvaluationBudgetUnavailable,
    current_evaluation_budget,
)
from backend.utils.chat_observations import capture_submit_observations
from backend.utils.chat_tracing import without_automatic_tracing
from backend.utils.evaluation_transfer import (
    bind_transfer_policy,
    redact,
    transfer_policy_active,
)
from backend.utils.session_memory import summarize_older_messages
from backend.workflows.agents.retrieval_diagnostics import (
    capture_retrieval_review,
    prepare_retrieval_diagnostics,
)
from backend.workflows.learner_reflex import ReflexLearnerWorkflow

_NATIVE_EVENTS = {
    "on_chain_start",
    "on_chain_end",
    "on_chain_error",
    "on_tool_start",
    "on_tool_end",
    "on_tool_error",
    "on_chat_model_end",
}


class _EpisodeMemory:
    """Keeps the app's session history and extractive summary local to one episode."""

    snapshot = None

    def replace_snapshot(self, snapshot):
        if transfer_policy_active():
            snapshot = snapshot.model_copy(
                update={
                    "messages": [
                        message.model_copy(update={"content": redact(message.content)})
                        for message in snapshot.messages
                    ],
                    "artifacts": [
                        artifact.model_copy(
                            update={
                                "nodes": [
                                    node.model_copy(
                                        update={
                                            "label": redact(node.label),
                                            "description": redact(node.description),
                                        }
                                    )
                                    for node in artifact.nodes
                                ],
                            }
                        )
                        for artifact in snapshot.artifacts
                    ],
                }
            )
        self.snapshot = snapshot

    def get(self, session_id, *, require_available=False):
        if self.snapshot and self.snapshot.session_id == session_id:
            return self.snapshot
        return None

    def get_prompt_summary(self, session_id, prompt):
        snapshot = self.get(session_id)
        return summarize_older_messages(snapshot.messages, prompt) if snapshot else ""


class _WorkflowObservation:
    """Observe the original graph events without consuming or reconstructing delivery."""

    def __init__(self, submit: Submission, private_review=None):
        self.submit = submit
        self.context = None
        self.error = None
        self.started = None
        self.events = []
        self.admitted = {}
        self.private_review = private_review

    def start(
        self, *, user_message, message_history, session_summary, thread_id, turn_context
    ):
        expected = self.submit.input
        if (
            turn_context is None
            or turn_context.session_id != self.submit.session_id
            or user_message != expected.user_message
            or message_history != expected.message_history
            or session_summary != expected.session_summary
        ):
            raise EvaluationBudgetUnavailable(
                "application input differs from the selected benchmark submit"
            )
        authorize_submit = getattr(
            current_evaluation_budget(), "authorize_submit", None
        )
        if authorize_submit is not None:
            authorize_submit(self.submit, turn_context)
        self.context = turn_context
        self.thread_id = thread_id
        self.started = monotonic()

    def observe(self, event):
        event_type = event.get("event")
        if event_type in _NATIVE_EVENTS:
            self.events.append((monotonic(), event))
        if self.private_review is not None:
            self.private_review.observe(event)

    def retain_admission(self, turn_id, messages):
        self.admitted = {
            message.response_id: message.evidence.model_dump(mode="json")
            if message.evidence
            else None
            for message in messages
            if message.turn_id == turn_id and message.response_id
        }

    def retain_response_binding(self, response_id, message_id, invocation, content):
        if self.private_review is not None:
            try:
                self.private_review.retain_response_binding(
                    response_id, message_id, invocation, content
                )
            except Exception:
                self.private_review.data.setdefault("response_bindings", {})[
                    response_id
                ] = {
                    "availability": "capture_failed",
                }

    async def runtime(self, wrapper, retrieval_settings, wire, serving, measurement):
        if self.started is None or self.context is None:
            raise EvaluationBudgetUnavailable(
                "application workflow did not admit a verifiable submit"
            )
        timestamp = self.started
        terminal = self.events[-1][0] if self.events else self.started

        async def events():
            nonlocal timestamp
            for moment, event in self.events:
                timestamp = moment
                yield event
            timestamp = terminal

        scenario = RuntimeScenario(
            id=self.submit.turn_id,
            version=1,
            input=self.submit.input,
            review_status="reviewed",
            description="Selected versioned learner task",
            expectations=RuntimeExpectations(),
        )
        record = await record_live_events(
            events(),
            scenario,
            wrapper,
            self.context,
            run_id=self.thread_id,
            thread_id=self.thread_id,
            checkpoint_ns=self.submit.session_id,
            input_message_count=len(self.submit.input.message_history) + 1,
            repetition=1,
            wire_usage_by_id=wire,
            settings=retrieval_settings,
            started=self.started,
            event_clock=lambda: timestamp,
            serving_by_id=serving,
            capture_web_result=getattr(wrapper, "_capture_web_result", None),
        )
        record.usage.latency_seconds = measurement["offsets"]["terminal_delivery"]
        record.provenance.update(
            timing_boundary="reflex_application",
            application_measurement=measurement,
            session_storage="episode_memory",
            quick_action_cache="bypassed",
        )
        return record


@dataclass(frozen=True)
class _SubmitServices:
    workflow: ReflexLearnerWorkflow
    limits: ChatLimitService
    memory: _EpisodeMemory
    get_document: Callable
    observer: _WorkflowObservation


def prepare_guarded_reflex_workflow(
    limits,
    *,
    models_settings,
    path_settings,
    storage_settings,
    indexer,
    web_fixture=None,
    web_fixture_sha256: str | None = None,
) -> ReflexLearnerWorkflow:
    """Build the normal learner nodes and guarded clients around reviewed local tools."""
    from langgraph.checkpoint.memory import MemorySaver

    from backend.evaluation.task_web_fixture import (
        PUBLIC_WEB_FIXTURE_SHA256,
        capture_public_web_result,
        public_reference_web_fixture,
    )
    from backend.workflows.learner import LearnerWorkflow

    if web_fixture is None and web_fixture_sha256 is None:
        web_fixture = public_reference_web_fixture
        web_fixture_sha256 = PUBLIC_WEB_FIXTURE_SHA256
    guard = current_evaluation_budget()
    if (
        not isinstance(guard, EvaluationGuard)
        or not guard.active
        or guard.allow_tavily
        or limits.settings.shared_quotas_enabled
        or getattr(web_fixture, "name", None) != "deep_web_research"
        or indexer.kg_search_settings.analyst_reranker_mode == "ollama_llm_rerank"
        or not isinstance(web_fixture_sha256, str)
        or len(web_fixture_sha256) != 64
        or any(char not in "0123456789abcdef" for char in web_fixture_sha256)
        or indexer.path_settings.local_storage_dir != path_settings.local_storage_dir
    ):
        raise EvaluationBudgetUnavailable(
            "prepared application requires a zero-search guard and compatible fixture tools"
        )
    learner = LearnerWorkflow(
        models_settings,
        path_settings,
        storage_settings,
        None,
        indexer.kg_search_settings,
        chat_limit_service=limits,
        prepared_indexer=indexer,
        web_search_tool=web_fixture,
    )
    wrapper = ReflexLearnerWorkflow()
    wrapper._workflow = learner
    wrapper._graph = learner.workflow.compile(checkpointer=MemorySaver())
    wrapper._evaluation_guard = guard
    wrapper._web_fixture_sha256 = web_fixture_sha256
    if (
        web_fixture is public_reference_web_fixture
        and web_fixture_sha256 == PUBLIC_WEB_FIXTURE_SHA256
    ):
        wrapper._capture_web_result = capture_public_web_result
    return wrapper


def prepared_application_controls(wrapper, *, split_settings=False) -> dict:
    """Compute controls from the loaded workflow and the selected local snapshot."""
    learner = wrapper._workflow
    prompts, models, tools = effective_role_configuration(learner)
    if not prompts or not models or not tools:
        raise EvaluationBudgetUnavailable(
            "effective application configuration is unavailable"
        )
    parameters = {
        role: {
            key: value
            for key, value in fields.items()
            if key not in {"model_name", "provider", "prompt_version"}
        }
        for role, fields in models.items()
    }
    snapshot = storage_snapshot_identity(
        learner.knowledge_graph_indexer.path_settings.local_storage_dir
    )
    if snapshot is None:
        raise EvaluationBudgetUnavailable(
            "prepared application storage manifests are unavailable"
        )
    search = learner.knowledge_graph_indexer.kg_search_settings
    retrieval = search.model_dump(mode="json")
    admission = learner.chat_limits_settings.model_dump(
        mode="json", exclude={"state_collection_name", "usage_collection_name"}
    )
    model_admission = {
        "model_parameters": parameters,
        "admission_and_limits": admission,
    }
    controls = {
        "storage_snapshot": snapshot,
        "verified_storage_manifest_sha256": sorted(
            item.rpartition("@sha256:")[2] for item in snapshot.split("; ")
        ),
        "prompts": content_sha256(prompts),
        "settings": content_sha256(model_admission | {"retrieval": retrieval}),
        "tools": content_sha256([wrapper._web_fixture_sha256, tools]),
    }
    if split_settings:
        controls.update(
            model_admission=content_sha256(model_admission),
            retrieval_configuration={
                "sha256": content_sha256(retrieval),
                "analyst_variant": search.analyst_retrieval_mode,
                "visualizer_variant": search.visualizer_retrieval_mode,
                "reranker": "inactive"
                if search.analyst_retrieval_mode == "legacy_vector_context"
                else search.analyst_reranker_mode,
            },
        )
    return controls


def run_reflex_task_benchmark(
    output: Path,
    *,
    setup: GeneratedTaskSetup,
    prepare_workflow: Callable[[ChatLimitService], ReflexLearnerWorkflow],
    limits: ChatLimitService,
    retrieval_settings: KnowledgeGraphSearchSettings,
    get_document: Callable,
    authorized: bool = False,
    private_scratch: Path | None = None,
    suite=None,
    before_submit: Callable[[Submission], None] | None = None,
    transfer_policy=None,
) -> dict:
    """Use one guarded workflow, real submits, and isolated in-process session memory.

    The caller supplies an approved workflow factory using the guarded model
    factory and reviewed prepared storage. Construction is deferred until the
    first checkpointed submit. This boundary does not start a service.
    """
    guard = current_evaluation_budget()
    if (
        not authorized
        or not isinstance(guard, EvaluationGuard)
        or not guard.active
        or guard.allow_tavily
        or limits.settings.shared_quotas_enabled
        or setup.timing_boundary != "reflex_application"
        or setup.cache_state not in {"cold", "warm"}
        or not callable(get_document)
    ):
        raise EvaluationBudgetUnavailable(
            "Reflex collection requires an authorized local application boundary and an active zero-search guard"
        )
    from app.state import AppState

    wrapper = state = memory = None
    session_id = None
    document_lookup = get_document
    diagnostic_turn_ids = setup.diagnostic_turn_ids
    baseline_capture = setup.baseline_controls is not None
    approved_serving = (
        setup.baseline_controls.get("role_serving", {}) if baseline_capture else None
    )
    fixed_route = baseline_capture and (
        setup.baseline_controls.get("serving_evidence_policy")
        == FIXED_ROUTE_EVIDENCE_POLICY
    )

    qualification_policy = getattr(guard, "policy_sha256", None)
    panel = getattr(guard, "panel_grant_sha256", None)
    if panel:
        if (
            setup.synthetic_application
            or not fixed_route
            or setup.baseline_controls.get("panel_grant_sha256") != panel
            or setup.comparison_fixture != (guard.transport is not None)
        ):
            raise EvaluationBudgetUnavailable(
                "mixed application capture requires the exact panel grant and lane controls"
            )
    elif qualification_policy is not None and (
        not setup.synthetic_application or baseline_capture
    ):
        raise EvaluationBudgetUnavailable(
            "joint Groq qualification requires an offline application fixture"
        )
    if qualification_policy is not None and not panel:
        # Use the existing pinned-route response observer for the OpenRouter lane.
        pinned = content_sha256(
            ["openrouter", guard.quota["model"], guard.fixed_provider, None]
        )
        approved_serving = {
            role: {"configured_sha256": pinned}
            for role in (
                "analyst",
                "mentor",
                "researcher_with_tools",
                "researcher_structured",
            )
        }
        fixed_route = True
    expected_policy = qualification_policy or (setup.baseline_controls or {}).get(
        "transfer_policy_sha256"
    )
    if expected_policy != (
        transfer_policy.sha256 if transfer_policy is not None else None
    ) or (transfer_policy is not None and not (fixed_route or qualification_policy)):
        raise EvaluationBudgetUnavailable("prepared evaluation transfer policy differs")

    async def submit(expected: Submission) -> Observation:
        nonlocal wrapper, state, memory, session_id, document_lookup
        if wrapper is None:
            with prepare_retrieval_diagnostics(bool(diagnostic_turn_ids)):
                wrapper = prepare_workflow(limits)
            if wrapper._graph is None:
                raise EvaluationBudgetUnavailable(
                    "evaluation requires an explicitly prepared workflow"
                )
            if not setup.synthetic_application and (
                getattr(wrapper, "_evaluation_guard", None) is not guard
                or wrapper._workflow.chat_limit_service is not limits
                or wrapper._workflow.knowledge_graph_indexer.kg_search_settings
                != retrieval_settings
            ):
                raise EvaluationBudgetUnavailable(
                    "generated collection requires clients and retrieval settings prepared under its own active guard"
                )
            if not setup.synthetic_application:
                actual_controls = prepared_application_controls(
                    wrapper, split_settings=baseline_capture
                )
                if baseline_capture and any(
                    actual_controls.pop(key) != setup.baseline_controls.get(key)
                    for key in ("model_admission", "retrieval_configuration")
                ):
                    raise EvaluationBudgetUnavailable(
                        "baseline retrieval or admission settings differ"
                    )
                if setup.storage_backend != "local" or any(
                    getattr(setup, field) != value
                    for field, value in actual_controls.items()
                ):
                    raise EvaluationBudgetUnavailable(
                        "the prepared application differs from its declared controls"
                    )
                store = (
                    wrapper._workflow.knowledge_graph_indexer.storage_context.docstore
                )

                def document_lookup(chunk_id):
                    return store.get_document(chunk_id, raise_error=False)

        if expected.session_id != session_id:
            session_id = expected.session_id
            state = AppState(_reflex_internal_init=True)
            state.session_id = state.visitor_id = session_id
            memory = _EpisodeMemory()

        private_review = (
            ApplicationReview()
            if expected.turn_id in setup.approved_review_turn_ids
            else None
        )
        if private_review is not None:
            private_review.configure(wrapper._workflow)
        prior_delivery = memory.snapshot if baseline_capture else None
        capture_diagnostics = expected.turn_id in diagnostic_turn_ids
        observer = _WorkflowObservation(expected, private_review)
        services = _SubmitServices(wrapper, limits, memory, document_lookup, observer)
        serving = {}
        wire_attempts = (
            [] if baseline_capture or qualification_policy is not None else None
        )
        with (
            without_automatic_tracing(),
            capture_retrieval_review(
                private_review.observe_retrieval if capture_diagnostics else None
            ),
            capture_submit_observations() as observations,
            _capture_openrouter_wire_usage(
                wrapper,
                serving_by_id=serving,
                attempt_observations=wire_attempts,
                approved_serving=approved_serving,
                fixed_route=fixed_route,
                transfer_policy=transfer_policy,
            ) as wire,
        ):
            await state._process_message(
                expected.input.user_message, submit_services=services
            )
        if isinstance(
            observer.error, (EvaluationBudgetExceeded, EvaluationBudgetUnavailable)
        ) and (
            qualification_policy is not None
            or not isinstance(observer.error, ProviderServingMismatch)
        ):
            raise observer.error
        if qualification_policy is not None and (panel or observer.error is None):
            guard.verify_active()
        if len(observations) != 1 or observations[0].get("outcome") is None:
            raise EvaluationBudgetUnavailable(
                "application terminal observation is unavailable"
            )
        measurement = observations[0]
        record = await observer.runtime(
            wrapper, retrieval_settings, wire, serving, measurement
        )
        if baseline_capture:
            nvidia_hashes, paid = (
                guard.panel_turn_attempts(expected) if panel else ([], [])
            )
            free_count = len(nvidia_hashes) if panel else record.usage.provider_attempts
            attempts = serving_attempt_rows(
                wire_attempts,
                serving,
                free_count,
                approved_serving=approved_serving,
                fixed_route=fixed_route,
            )
            if panel:
                for row, request, request_hash in zip(
                    attempts, wire_attempts, nvidia_hashes, strict=False
                ):
                    response_id = request.get("response_id")
                    row.update(
                        lane="openrouter",
                        body_sha256=request_hash,
                        response_id_sha256=content_sha256(response_id)
                        if response_id
                        else None,
                    )
                attempts.extend(row["serving"] | {"lane": "groq"} for row in paid)
                record.provenance["groq_paid_receipts"] = paid
            record.provenance["serving_attempts"] = attempts
            if (
                len(wire_attempts) != free_count
                or len(attempts) != record.usage.provider_attempts
            ):
                record.failures.append(
                    FailureObservation(
                        code="provider_accounting_mismatch", node="workflow"
                    )
                )
            if any(
                attempt.get("availability") == "serving_contradiction"
                or (
                    panel
                    and attempt["http_status"] == 200
                    and (
                        attempt.get("response_id_sha256") is None
                        or attempt.get("observed_sha256") is None
                    )
                )
                or attempt["configured_sha256"] is None
                or attempt["configured_sha256"]
                != approved_serving.get(attempt["role"], {}).get("configured_sha256")
                for attempt in attempts
            ):
                record.failures.append(
                    FailureObservation(
                        code="provider_serving_mismatch", node="workflow"
                    )
                )
            record.provenance["retrieval_capture_mode"] = (
                "detailed" if capture_diagnostics else "ordinary"
            )
        actual = expected.model_copy(
            update={
                "presentation_turn_id": observer.context.turn_id,
                "thread_id": observer.thread_id,
            }
        )
        identity = (actual.session_id, actual.presentation_turn_id)
        if (
            memory.snapshot is None
            or (memory.snapshot.session_id, memory.snapshot.executions[-1].turn_id)
            != identity
        ):
            raise EvaluationBudgetUnavailable(
                "application delivery did not persist the adjudicated submit"
            )
        current = [
            message
            for message in memory.snapshot.messages
            if (message.session_id, message.turn_id) == identity
        ]
        if (
            not current
            or current[0].role != "user"
            or current[0].content != expected.input.user_message
        ):
            raise EvaluationBudgetUnavailable(
                "application delivery is not bound to the selected input"
            )
        responses = current[1:]
        artifacts = [
            artifact
            for artifact in memory.snapshot.artifacts
            if (artifact.session_id, artifact.turn_id) == identity
        ]
        outcome = measurement["outcome"]
        failed = outcome in {
            "error",
            "empty",
            "incomplete",
            "interrupted",
            "timeout",
            "cancelled",
        }
        record.trace_status = "error" if failed else "success"
        record.output_modality = (
            "error"
            if failed
            else "graph"
            if artifacts
            else "text"
            if responses
            else "none"
        )
        record.final_response = responses[-1].content if responses else ""
        record.terminated = not failed
        record.provenance["response_origin"] = "finalized_application_presentation"
        admitted = (
            observer.admitted.get(responses[-1].response_id) if responses else None
        )
        if admitted is not None and responses and not artifacts:
            sources = admitted["sources"]
            if (
                sources
                and len(sources) <= EVIDENCE_ITEM_LIMIT
                and all(source["source_id"] and source["excerpt"] for source in sources)
                and len({source["source_id"] for source in sources}) == len(sources)
            ):
                record.bounded_evidence = [
                    EvidenceObservation(
                        evidence_id=source["source_id"],
                        kind="local_chunk"
                        if source["kind"] == "note"
                        else "web_result",
                        title=source["title"] or "",
                        excerpt=source["excerpt"],
                    )
                    for source in sources
                ]
                record.evidence_ids = [
                    source.evidence_id for source in record.bounded_evidence
                ]
                record.evidence_capture_status = "captured"
                record.provenance["bounded_evidence_matches_delivery"] = True
        if failed:
            reason = measurement["reason"]
            if observer.error:
                try:
                    _raise_capacity_stop(observer.error)
                except EvaluationBudgetUnavailable:
                    reason = "http_429"
            record.failures.append(FailureObservation(code=reason, node="workflow"))

        review = None
        if private_review is not None:
            review = private_review.data

            def finalized(value):
                return private_review.field(value, finalized=baseline_capture)

            review.update(
                submission=finalized(actual.model_dump(mode="json")),
                admitted_evidence=finalized(observer.admitted),
                rendered_responses=finalized(
                    [item.model_dump(mode="json") for item in responses]
                ),
                rendered_artifacts=finalized(
                    [item.model_dump(mode="json") for item in artifacts]
                ),
            )
            if baseline_capture:
                review["prior_delivered_history"] = finalized(
                    {
                        "messages": [
                            item.model_dump(mode="json")
                            for item in prior_delivery.messages
                        ]
                        if prior_delivery
                        else [],
                        "artifacts": [
                            item.model_dump(mode="json")
                            for item in prior_delivery.artifacts
                        ]
                        if prior_delivery
                        else [],
                    }
                )
            private_review.finish_retrieval(
                enabled=capture_diagnostics,
                snapshot=setup.storage_snapshot,
                separate_budget=baseline_capture,
            )
        return Observation(
            submission=actual,
            population="fault_injection"
            if setup.synthetic_application
            else "generated_response",
            runtime=record,
            delivery_capture="captured",
            response=responses[-1] if responses else None,
            artifact=artifacts[-1] if artifacts else None,
            earlier_responses=responses[:-1],
            earlier_artifacts=artifacts[:-1],
            admitted_response_evidence=admitted,
            private_review=review,
        )

    with (
        bind_transfer_policy(transfer_policy),
        asyncio.Runner() as runner,
        _evaluation_retry_guard(),
    ):

        def execute(_suite, _turn, submit_input):
            if before_submit is not None:
                before_submit(submit_input)
            return runner.run(submit(submit_input))

        try:
            return run_task_benchmark(
                output,
                suite=suite,
                generated_setup=setup,
                private_scratch=private_scratch,
                execute=execute,
            )
        finally:
            runner.run(guard._close_clients())
