"""Run a selected learner episode through the Reflex application in process."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from backend.configs.search import KnowledgeGraphSearchSettings
from backend.evaluation.evaluation_reporting import (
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
    _capture_openrouter_wire_usage,
    _evaluation_retry_guard,
    _raise_capacity_stop,
    record_live_events,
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
    web_fixture,
    web_fixture_sha256: str,
) -> ReflexLearnerWorkflow:
    """Build the normal learner nodes and guarded clients around reviewed local tools."""
    from langgraph.checkpoint.memory import MemorySaver

    from backend.workflows.learner import LearnerWorkflow

    guard = current_evaluation_budget()
    if (
        not isinstance(guard, EvaluationGuard)
        or not guard.active
        or guard.allow_tavily
        or limits.settings.shared_quotas_enabled
        or getattr(web_fixture, "name", None) != "deep_web_research"
        or indexer.kg_search_settings.analyst_reranker_mode == "ollama_llm_rerank"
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
    return wrapper


def prepared_application_controls(wrapper) -> dict:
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
    return {
        "storage_snapshot": snapshot,
        "verified_storage_manifest_sha256": sorted(
            item.rpartition("@sha256:")[2] for item in snapshot.split("; ")
        ),
        "prompts": content_sha256(prompts),
        "settings": content_sha256(
            {
                "model_parameters": parameters,
                "retrieval": learner.knowledge_graph_indexer.kg_search_settings.model_dump(
                    mode="json"
                ),
                "admission_and_limits": learner.chat_limits_settings.model_dump(
                    mode="json",
                    exclude={"state_collection_name", "usage_collection_name"},
                ),
            }
        ),
        "tools": content_sha256([wrapper._web_fixture_sha256, tools]),
    }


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
                actual_controls = prepared_application_controls(wrapper)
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
        capture_diagnostics = expected.turn_id in diagnostic_turn_ids
        observer = _WorkflowObservation(expected, private_review)
        services = _SubmitServices(wrapper, limits, memory, document_lookup, observer)
        serving = {}
        with (
            without_automatic_tracing(),
            capture_retrieval_review(
                private_review.observe_retrieval if capture_diagnostics else None
            ),
            capture_submit_observations() as observations,
            _capture_openrouter_wire_usage(wrapper, serving_by_id=serving) as wire,
        ):
            await state._process_message(
                expected.input.user_message, submit_services=services
            )
        if isinstance(
            observer.error, (EvaluationBudgetExceeded, EvaluationBudgetUnavailable)
        ):
            raise observer.error
        if len(observations) != 1 or observations[0].get("outcome") is None:
            raise EvaluationBudgetUnavailable(
                "application terminal observation is unavailable"
            )
        measurement = observations[0]
        record = await observer.runtime(
            wrapper, retrieval_settings, wire, serving, measurement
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
            review.update(
                submission=private_review.field(actual.model_dump(mode="json")),
                admitted_evidence=private_review.field(observer.admitted),
                rendered_responses=private_review.field(
                    [item.model_dump(mode="json") for item in responses]
                ),
                rendered_artifacts=private_review.field(
                    [item.model_dump(mode="json") for item in artifacts]
                ),
            )
            private_review.finish_retrieval(
                enabled=capture_diagnostics, snapshot=setup.storage_snapshot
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

    with asyncio.Runner() as runner, _evaluation_retry_guard():
        try:
            return run_task_benchmark(
                output,
                suite=suite,
                generated_setup=setup,
                private_scratch=private_scratch,
                execute=lambda _suite, _turn, submit_input: runner.run(
                    submit(submit_input)
                ),
            )
        finally:
            runner.run(guard._close_clients())
