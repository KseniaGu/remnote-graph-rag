import asyncio
import threading
import uuid
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing
from dataclasses import dataclass
from functools import wraps
from time import monotonic

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.errors import GraphInterrupt, GraphRecursionError
from pydantic import ValidationError

from backend.configs.constants import (
    RECURSION_LIMIT,
    RETRIEVER_FAILURE_REASONS,
    VISUALIZATION_EMPTY_CONTEXT,
)
from backend.configs.enums import WorkflowEventType
from backend.configs.messages import (
    ERROR_RECURSION_LIMIT,
    ERROR_WORKFLOW_FAILED,
    FALLBACK_ALL_SOURCES_EXHAUSTED,
    FALLBACK_CLARIFICATION_REQUIRED,
    FALLBACK_DEFAULT,
    FALLBACK_GROUNDED_MAP_LOOKUP_FAILED,
    FALLBACK_GROUNDED_MAP_UNAVAILABLE,
    FALLBACK_LOCAL_LOOKUP_FAILED,
    FALLBACK_LOCAL_ONLY_MISS,
    FALLBACK_NO_RESULTS,
    FALLBACK_OUT_OF_SCOPE,
    FALLBACK_VISUALIZATION_FAILED,
)
from backend.configs.models import get_model_settings
from backend.configs.paths import PathSettings
from backend.configs.search import KnowledgeGraphSearchSettings, TavilySettings
from backend.configs.storage import StorageSettings
from backend.knowledge_graph.storage import open_document_store
from backend.utils.chat_errors import (
    UserFacingChatError,
    WorkflowInitializationUnavailable,
)
from backend.utils.chat_limits import (
    ChatTurnContext,
    reset_current_chat_turn,
    set_current_chat_turn,
)
from backend.utils.chat_observations import (
    capture_tool_invocation,
    record_stage,
    safe_reason,
)
from backend.utils.chat_tracing import (
    AGENTS,
    TOOLS,
    TraceCapture,
    without_automatic_tracing,
)
from backend.utils.evaluation_transfer import redact
from backend.utils.helpers import logger
from backend.workflows.agents.retrieval_evidence import resolve_note_chunks
from backend.workflows.learner import LearnerWorkflow
from backend.workflows.presentation import (
    ExecutionStage,
    ResponseEvidence,
    StageOutcome,
    TurnOutcome,
)

STREAMING_NODES = {"analyst", "mentor"}


@dataclass
class WorkflowEvent:
    """Event emitted during workflow execution."""

    type: WorkflowEventType
    data: dict


@dataclass
class _StreamedResponse:
    response_id: str
    message_id: str | None = None


def _private_stream(method):
    @wraps(method)
    async def stream(*args, **kwargs):
        with without_automatic_tracing():
            async with aclosing(method(*args, **kwargs)) as events:
                async for event in events:
                    yield event

    return stream


def _stage_event(kind: WorkflowEventType, stage: ExecutionStage) -> WorkflowEvent:
    return WorkflowEvent(kind, {"agent": stage.agent, "stage": stage})


def _turn_outcome(state: dict, *, answer: bool, graph: bool) -> TurnOutcome:
    if answer:
        return "answer"
    if graph:
        return "graph"
    if state.get("request_scope") == "out_of_scope":
        return "out_of_scope"
    if state.get("retrieval_limitation") == "local_only_miss":
        return "no_results"
    if state.get("retrieval_limitation"):
        return "limitation"
    context = str(state.get("context", ""))
    if (
        state.get("sources_exhausted")
        or state.get("retrieval_status") == "no_results"
        or VISUALIZATION_EMPTY_CONTEXT in context
        or '"no_results": true' in context
    ):
        return "no_results"
    if "Visualization failed" in context:
        return "error"
    return "empty"


class ReflexLearnerWorkflow:
    """Reflex-compatible wrapper for LearnerWorkflow with streaming support."""

    _init_lock = threading.Lock()

    def __init__(self):
        """Initializes the lightweight wrapper; heavy workflow setup is lazy."""
        self._workflow = None
        self._graph = None
        self._document_store = None
        self._document_store_lock = threading.Lock()

    def _get_document_store(self):
        with self._document_store_lock:
            if self._document_store is None:
                self._document_store = open_document_store(
                    StorageSettings().document_storage
                )
            return self._document_store

    def _ensure_initialized(self):
        """Ensures the workflow is initialized, thread-safe."""
        if self._graph is not None:
            return

        with ReflexLearnerWorkflow._init_lock:
            if self._graph is not None:
                return
            try:
                tavily_settings = TavilySettings()
                models_settings = get_model_settings()
                path_settings = PathSettings()
                kg_search_settings = KnowledgeGraphSearchSettings()
                storage_settings = StorageSettings()
                self._workflow = LearnerWorkflow(
                    models_settings,
                    path_settings,
                    storage_settings,
                    tavily_settings,
                    kg_search_settings,
                    document_store_loader=self._get_document_store,
                )
                self._graph = self._workflow.run()
                logger.info("ReflexLearnerWorkflow initialized successfully")

            except Exception as exc:
                logger.error("Workflow initialization failed")
                raise WorkflowInitializationUnavailable() from exc

    @staticmethod
    def _get_fallback_message(final_state: dict) -> str:
        """Returns a user-facing fallback selected from explicit workflow state."""
        if final_state.get("request_scope") == "out_of_scope":
            return FALLBACK_OUT_OF_SCOPE
        limitation = final_state.get("retrieval_limitation")
        if limitation == "clarification_required":
            return FALLBACK_CLARIFICATION_REQUIRED
        if limitation == "lookup_failed":
            return FALLBACK_LOCAL_LOOKUP_FAILED
        if limitation == "local_only_miss":
            return FALLBACK_LOCAL_ONLY_MISS
        if limitation == "graph_unavailable":
            if final_state.get("retrieval_status") in RETRIEVER_FAILURE_REASONS:
                return FALLBACK_GROUNDED_MAP_LOOKUP_FAILED
            return FALLBACK_GROUNDED_MAP_UNAVAILABLE
        if final_state.get("sources_exhausted"):
            return FALLBACK_ALL_SOURCES_EXHAUSTED

        context = str(final_state.get("context", ""))
        if VISUALIZATION_EMPTY_CONTEXT in context or "Visualization failed" in context:
            return FALLBACK_VISUALIZATION_FAILED
        if '"no_results": true' in context:
            return FALLBACK_NO_RESULTS
        return FALLBACK_DEFAULT

    @staticmethod
    def _convert_messages(messages: list[dict]) -> list[BaseMessage]:
        """Converts message dicts to LangChain messages."""
        langchain_messages = []
        for msg in messages:
            if msg.get("role") == "user":
                langchain_messages.append(HumanMessage(content=msg["content"]))
            else:
                langchain_messages.append(AIMessage(content=msg["content"]))
        return langchain_messages

    def _initial_turn_state(
        self, user_message: str, message_history: list[dict], session_summary: str
    ) -> dict:
        return {
            "messages": [
                *self._convert_messages(message_history),
                HumanMessage(content=user_message),
            ],
            "session_summary": session_summary,
            "request_scope": "unclassified",
            "routing_validated": False,
            "retrieval_status": "not_run",
            "retrieval_limitation": None,
            "retriever_empty": False,
            "sources_exhausted": False,
        }

    @staticmethod
    def _current_turn_messages(messages: list) -> list:
        """Select messages after the latest user input, or a node's message delta."""
        for index in range(len(messages) - 1, -1, -1):
            if getattr(messages[index], "type", None) == "human":
                return messages[index + 1 :]
        return messages

    @staticmethod
    def _response_event(content, agent: str, message=None) -> WorkflowEvent:
        data = {"content": content, "agent": agent}
        evidence = getattr(message, "additional_kwargs", {}).get("response_evidence")
        if evidence is not None:
            try:
                data["evidence"] = ResponseEvidence.model_validate(evidence)
            except ValidationError:
                logger.warning("Invalid response evidence")
        return WorkflowEvent(type=WorkflowEventType.RESPONSE, data=data)

    @_private_stream
    async def process_message(
        self,
        user_message: str,
        message_history: list[dict],
        recursion_limit: int = RECURSION_LIMIT,
        session_id: str = "",
        session_summary: str = "",
    ) -> AsyncGenerator[WorkflowEvent, None]:
        """
        Processes a user message through the workflow and yield events.

        Args:
            user_message: The user's message
            message_history: Previous messages in the conversation
            recursion_limit: Maximum recursion depth for the graph
            session_id: Session ID.
            session_summary: Session's conversation history summary.

        Yields:
            WorkflowEvent: Events during workflow execution
        """
        self._ensure_initialized()

        thread_id = str(uuid.uuid4())
        configurable = {"thread_id": thread_id}
        if session_id:
            configurable["checkpoint_ns"] = session_id
        config = {"recursion_limit": recursion_limit, "configurable": configurable}
        initial_state = self._initial_turn_state(
            user_message, message_history, session_summary
        )

        try:
            # Track which agents are being called
            # current_agent = None

            result = await self._graph.ainvoke(initial_state, config=config)

            if result:
                # Extract and yield context update
                context = result.get("context", "")
                if context:
                    yield WorkflowEvent(
                        type=WorkflowEventType.CONTEXT_UPDATE, data={"context": context}
                    )

                # Extract and yield visualization
                visual_artifacts = result.get("visual_artifacts", [])
                response_emitted = bool(visual_artifacts)
                if visual_artifacts:
                    yield WorkflowEvent(
                        type=WorkflowEventType.VISUALIZATION,
                        data={"artifacts": visual_artifacts},
                    )

                # Extract and yield agent responses
                result_messages = result.get("messages", [])
                for msg in self._current_turn_messages(result_messages):
                    if (
                        hasattr(msg, "content")
                        and hasattr(msg, "type")
                        and msg.type == "ai"
                    ):
                        agent_name = (
                            msg.additional_kwargs.get("agent", "").strip("[]").lower()
                        )
                        if agent_name in ("analyst", "mentor") and msg.content:
                            response_emitted = True
                            yield self._response_event(msg.content, agent_name, msg)

                if not response_emitted:
                    yield self._response_event(
                        self._get_fallback_message(result), "system"
                    )

                yield WorkflowEvent(
                    type=WorkflowEventType.COMPLETE,
                    data={"next_step": result.get("next_step", "__end__")},
                )

        except UserFacingChatError as exc:
            logger.warning("Workflow stopped", reason=safe_reason(exc.reason))
            yield WorkflowEvent(
                type=WorkflowEventType.ERROR,
                data={"message": exc.user_message, "reason": exc.reason},
            )

        except GraphRecursionError:
            logger.warning("Workflow exceeded recursion limit")
            yield WorkflowEvent(
                type=WorkflowEventType.ERROR, data={"message": ERROR_RECURSION_LIMIT}
            )

        except Exception:
            logger.error("Workflow error", reason="workflow_error")
            yield WorkflowEvent(
                type=WorkflowEventType.ERROR,
                data={"message": ERROR_WORKFLOW_FAILED},
            )

    @_private_stream
    async def stream_with_status(
        self,
        user_message: str,
        message_history: list[dict],
        recursion_limit: int = RECURSION_LIMIT,
        session_id: str = "",
        session_summary: str = "",
    ) -> AsyncGenerator[WorkflowEvent, None]:
        """Streams workflow execution with detailed status updates.

        This method uses the graph's stream mode to provide real-time
        updates about which agent is currently active.
        """
        self._ensure_initialized()

        thread_id = str(uuid.uuid4())
        configurable = {"thread_id": thread_id}
        if session_id:
            configurable["checkpoint_ns"] = session_id
        config = {"recursion_limit": recursion_limit, "configurable": configurable}
        initial_state = self._initial_turn_state(
            user_message, message_history, session_summary
        )

        try:
            final_state = {}

            async for event in self._graph.astream(initial_state, config=config):
                # Each event is a dict with node name as key
                for node_name, node_output in event.items():
                    yield WorkflowEvent(
                        type=WorkflowEventType.AGENT_START, data={"agent": node_name}
                    )

                    # Update final state with node output
                    if isinstance(node_output, dict):
                        final_state.update(node_output)

                    yield WorkflowEvent(
                        type=WorkflowEventType.AGENT_END, data={"agent": node_name}
                    )

            # Yield final results
            if final_state:
                context = final_state.get("context", "")
                if context:
                    yield WorkflowEvent(
                        type=WorkflowEventType.CONTEXT_UPDATE, data={"context": context}
                    )

                visual_artifacts = final_state.get("visual_artifacts", [])
                response_emitted = bool(visual_artifacts)
                if visual_artifacts:
                    yield WorkflowEvent(
                        type=WorkflowEventType.VISUALIZATION,
                        data={"artifacts": visual_artifacts},
                    )

                result_messages = final_state.get("messages", [])
                if isinstance(result_messages, list):
                    for msg in self._current_turn_messages(result_messages):
                        if (
                            hasattr(msg, "content")
                            and hasattr(msg, "type")
                            and msg.type == "ai"
                        ):
                            agent_name = (
                                msg.additional_kwargs.get("agent", "")
                                .strip("[]")
                                .lower()
                            )
                            if agent_name in ("analyst", "mentor") and msg.content:
                                response_emitted = True
                                yield self._response_event(msg.content, agent_name, msg)

                if not response_emitted:
                    yield self._response_event(
                        self._get_fallback_message(final_state), "system"
                    )

            yield WorkflowEvent(
                type=WorkflowEventType.COMPLETE, data={"status": "success"}
            )

        except UserFacingChatError as exc:
            logger.warning("Workflow stream stopped", reason=safe_reason(exc.reason))
            yield WorkflowEvent(
                type=WorkflowEventType.ERROR,
                data={"message": exc.user_message, "reason": exc.reason},
            )

        except GraphRecursionError:
            logger.warning("Workflow exceeded recursion limit")
            yield WorkflowEvent(
                type=WorkflowEventType.ERROR, data={"message": ERROR_RECURSION_LIMIT}
            )

        except Exception:
            logger.error("Workflow stream error", reason="workflow_error")
            yield WorkflowEvent(
                type=WorkflowEventType.ERROR,
                data={"message": ERROR_WORKFLOW_FAILED},
            )

    @_private_stream
    async def stream_with_tokens(
        self,
        user_message: str,
        message_history: list[dict],
        recursion_limit: int = RECURSION_LIMIT,
        session_id: str = "",
        session_summary: str = "",
        turn_context: ChatTurnContext | None = None,
        execution_started_at: float | None = None,
        evaluation_observer=None,
    ) -> AsyncGenerator[WorkflowEvent, None]:
        """Streams observed node boundaries and reconciles model tokens with node outputs."""
        configurable = {"thread_id": str(uuid.uuid4())}
        if session_id:
            configurable["checkpoint_ns"] = session_id
        config = {"recursion_limit": recursion_limit, "configurable": configurable}
        initial_state = self._initial_turn_state(
            user_message, message_history, session_summary
        )

        identity = {
            "session_id": turn_context.session_id
            if turn_context
            else str(uuid.uuid4()),
            "turn_id": turn_context.turn_id if turn_context else str(uuid.uuid4()),
        }
        started_at = (
            monotonic() if execution_started_at is None else execution_started_at
        )
        active: dict[str, ExecutionStage] = {}
        seen_runs: set[str] = set()
        streams: dict[str, dict[str, _StreamedResponse]] = {}
        emitted_ids: set[str] = set()
        emitted_messages: list[BaseMessage] = []
        root_id = None
        final_state = None
        interrupted = False
        incomplete = False
        failed = False
        node_failed = False
        observed = turn_context is not None and turn_context.observe_serving
        trace = (
            TraceCapture.sample(turn_context.turn_id)
            if observed and evaluation_observer is None
            else None
        )
        active_tools: dict[str, tuple[str, float]] = {}
        seen_tools: set[str] = set()
        unfinished: list[WorkflowEvent] = []

        def close_stage(stage: ExecutionStage, outcome: StageOutcome) -> WorkflowEvent:
            closed = stage.model_copy(
                update={"end_offset": monotonic() - started_at, "outcome": outcome}
            )
            if observed:
                record_stage(
                    turn_context, "agent", stage.agent, outcome, closed.duration_seconds
                )
            if trace:
                trace.close(stage.invocation_id, outcome)
            return _stage_event(WorkflowEventType.AGENT_END, closed)

        def close_tool(run_id: str, outcome: StageOutcome) -> None:
            stage, started = active_tools.pop(run_id)
            ended = monotonic()
            capture_tool_invocation(turn_context, stage, outcome, started, ended)
            record_stage(turn_context, "tool", stage, outcome, ended - started)
            if trace:
                trace.close(run_id, outcome)

        def responses(
            output: dict,
            stage: ExecutionStage | None = None,
        ) -> Iterator[WorkflowEvent]:
            raw_messages = output.get("messages")
            if not isinstance(raw_messages, list):
                return
            invocation_message_ids: set[str] = set()
            for message in self._current_turn_messages(raw_messages):
                if (
                    not isinstance(message, AIMessage)
                    or not isinstance(message.content, str)
                    or not message.content
                ):
                    continue
                agent = message.additional_kwargs.get("agent")
                agent = agent.strip("[]").lower() if isinstance(agent, str) else ""
                if agent not in STREAMING_NODES or (stage and agent != stage.agent):
                    continue
                known_ids = invocation_message_ids if stage else emitted_ids
                if (message.id and message.id in known_ids) or (
                    stage is None
                    and any(earlier is message for earlier in emitted_messages)
                ):
                    continue
                if message.id:
                    invocation_message_ids.add(message.id)
                    emitted_ids.add(message.id)
                emitted_messages.append(message)
                content = redact(message.content)
                result = self._response_event(content, agent, message)
                if stage:
                    candidates = [
                        stream.response_id
                        for stream in streams.get(stage.invocation_id, {}).values()
                        if message.id and stream.message_id == message.id
                    ]
                    result.data.update(
                        invocation_id=stage.invocation_id,
                        response_id=candidates[0]
                        if len(candidates) == 1
                        else str(uuid.uuid4()),
                    )
                    if evaluation_observer is not None:
                        evaluation_observer.retain_response_binding(
                            result.data["response_id"],
                            message.id,
                            stage.invocation_id,
                            content,
                        )
                yield result

        error = None
        terminal_outcome: TurnOutcome = "error"
        stage_outcome: StageOutcome = "failed"
        decision_made = False
        turn_token = set_current_chat_turn(turn_context)
        try:
            self._ensure_initialized()
            if evaluation_observer is not None:
                evaluation_observer.start(
                    user_message=user_message,
                    message_history=message_history,
                    session_summary=session_summary,
                    thread_id=configurable["thread_id"],
                    turn_context=turn_context,
                )
            events = self._graph.astream_events(
                initial_state, config=config, version="v2"
            )
            async with aclosing(events):
                async for event in events:
                    if not isinstance(event, dict):
                        continue
                    if evaluation_observer is not None:
                        evaluation_observer.observe(event)
                    event_type = event.get("event")
                    name = event.get("name")
                    run_id = event.get("run_id")
                    parents = event.get("parent_ids", [])
                    metadata = event.get("metadata", {})
                    data = event.get("data", {})
                    if (
                        not isinstance(parents, list)
                        or not isinstance(metadata, dict)
                        or not isinstance(data, dict)
                    ):
                        continue
                    node = metadata.get("langgraph_node")
                    if not parents and name == "LangGraph":
                        if (
                            root_id is None
                            and event_type == "on_chain_start"
                            and isinstance(run_id, str)
                            and run_id
                        ):
                            root_id = run_id
                        elif root_id is not None and run_id == root_id:
                            if event_type == "on_chain_stream":
                                chunk = data.get("chunk")
                                if isinstance(chunk, dict) and "__interrupt__" in chunk:
                                    interrupted = True
                            elif event_type == "on_chain_end":
                                output = data.get("output")
                                if isinstance(output, dict) and output:
                                    final_state = output
                            elif event_type == "on_chain_error":
                                failed = True
                        continue
                    if not isinstance(run_id, str) or not run_id:
                        continue
                    if (
                        isinstance(name, str)
                        and root_id is not None
                        and name in AGENTS
                        and name == node
                        and parents == [root_id]
                    ):
                        if event_type == "on_chain_start" and run_id not in seen_runs:
                            stage = ExecutionStage(
                                **identity,
                                invocation_id=run_id,
                                sequence=len(seen_runs),
                                agent=name,
                                start_offset=monotonic() - started_at,
                            )
                            seen_runs.add(run_id)
                            active[run_id] = stage
                            if trace:
                                trace.start(run_id, "agent", name)
                            yield _stage_event(WorkflowEventType.AGENT_START, stage)
                        elif (
                            event_type in ("on_chain_end", "on_chain_error")
                            and run_id in active
                            and active[run_id].agent == node
                        ):
                            stage = active.pop(run_id)
                            output = data.get("output")
                            final_responses = []
                            if event_type == "on_chain_error":
                                boundary = close_stage(stage, "failed")
                                failed = node_failed = True
                            elif isinstance(output, dict):
                                boundary = close_stage(stage, "completed")
                                if node in STREAMING_NODES:
                                    final_responses = list(responses(output, stage))
                                    boundary.data["response_ids"] = [
                                        result.data["response_id"]
                                        for result in final_responses
                                    ]
                            else:
                                boundary = close_stage(stage, "incomplete")
                                incomplete = True
                            streams.pop(run_id, None)
                            yield boundary
                            for result in final_responses:
                                yield result
                        continue
                    if (
                        observed
                        and event_type == "on_tool_start"
                        and run_id not in seen_tools
                    ):
                        if any(
                            isinstance(parent, str) and parent in seen_runs
                            for parent in parents
                        ):
                            tool = (
                                name
                                if isinstance(name, str) and name in TOOLS
                                else "other"
                            )
                            active_tools[run_id] = (tool, monotonic())
                            seen_tools.add(run_id)
                            if trace:
                                trace.start(
                                    run_id,
                                    "tool",
                                    tool,
                                    [p for p in parents if isinstance(p, str)],
                                )
                    elif (
                        event_type in ("on_tool_end", "on_tool_error")
                        and run_id in active_tools
                    ):
                        close_tool(
                            run_id,
                            "completed" if event_type == "on_tool_end" else "failed",
                        )
                    if trace and event_type == "on_chat_model_start":
                        trace.start(
                            run_id,
                            "model",
                            "chat_model",
                            [p for p in parents if isinstance(p, str)],
                        )
                    elif trace and event_type in (
                        "on_chat_model_end",
                        "on_chat_model_error",
                    ):
                        trace.close(
                            run_id,
                            "completed"
                            if event_type == "on_chat_model_end"
                            else "failed",
                        )
                    if event_type not in ("on_chat_model_stream", "on_chat_model_end"):
                        continue
                    if not isinstance(node, str) or node not in STREAMING_NODES:
                        continue
                    stage = next(
                        (
                            active[parent]
                            for parent in reversed(parents)
                            if isinstance(parent, str) and parent in active
                        ),
                        None,
                    )
                    if stage is None or stage.agent != node:
                        continue
                    invocation_streams = streams.setdefault(stage.invocation_id, {})
                    if event_type == "on_chat_model_end":
                        message_id = getattr(data.get("output"), "id", None)
                        if (
                            run_id in invocation_streams
                            and isinstance(message_id, str)
                            and message_id
                        ):
                            invocation_streams[run_id].message_id = message_id
                        continue
                    chunk = data.get("chunk")
                    content = getattr(chunk, "content", None)
                    if not isinstance(content, str) or not content:
                        continue
                    stream = invocation_streams.get(run_id)
                    if stream is None:
                        stream = _StreamedResponse(
                            str(uuid.uuid4()), getattr(chunk, "id", None)
                        )
                        invocation_streams[run_id] = stream
                    yield WorkflowEvent(
                        WorkflowEventType.TOKEN,
                        {
                            "chunk": content,
                            "agent": node,
                            "invocation_id": stage.invocation_id,
                            "response_id": stream.response_id,
                        },
                    )

            if interrupted or (final_state and "__interrupt__" in final_state):
                terminal_outcome = stage_outcome = "interrupted"
            elif not failed and (final_state is None or active or incomplete):
                terminal_outcome = stage_outcome = "incomplete"
            elif not failed:
                context = final_state.get("context", "")
                if context:
                    yield WorkflowEvent(
                        WorkflowEventType.CONTEXT_UPDATE, {"context": context}
                    )
                artifacts = final_state.get("visual_artifacts", [])
                if artifacts:
                    yield WorkflowEvent(
                        WorkflowEventType.VISUALIZATION, {"artifacts": artifacts}
                    )
                for result in responses(final_state):
                    yield result
                outcome = _turn_outcome(
                    final_state, answer=bool(emitted_messages), graph=bool(artifacts)
                )
                if not emitted_messages and not artifacts:
                    yield self._response_event(
                        self._get_fallback_message(final_state), "system"
                    )
                terminal_outcome = outcome
                stage_outcome = "incomplete"
                decision_made = True
                completion = {
                    "status": "error" if outcome == "error" else "success",
                    "outcome": outcome,
                }
                if outcome == "limitation":
                    limitation = final_state.get("retrieval_limitation")
                    retrieval_status = final_state.get("retrieval_status")
                    if limitation == "clarification_required":
                        completion["reason"] = limitation
                    elif retrieval_status in RETRIEVER_FAILURE_REASONS:
                        completion["reason"] = retrieval_status
                yield WorkflowEvent(WorkflowEventType.COMPLETE, completion)
                return

        except (asyncio.CancelledError, GeneratorExit):
            if not decision_made:
                terminal_outcome = stage_outcome = "cancelled"
            raise
        except UserFacingChatError as exc:
            if evaluation_observer is not None:
                evaluation_observer.error = exc
            logger.warning(
                "Workflow token stream stopped", reason=safe_reason(exc.reason)
            )
            error = {"message": exc.user_message, "reason": exc.reason}
        except GraphInterrupt:
            terminal_outcome = stage_outcome = "interrupted"
        except GraphRecursionError:
            logger.warning("Workflow exceeded recursion limit")
            error = {"message": ERROR_RECURSION_LIMIT, "reason": "recursion_limit"}
        except Exception as exc:
            if evaluation_observer is not None:
                evaluation_observer.error = exc
            logger.error("Workflow token stream error", reason="workflow_error")
        finally:
            try:
                if stage_outcome == "failed" and (len(active) > 1 or node_failed):
                    stage_outcome = "incomplete"
                for run_id in list(active_tools):
                    close_tool(run_id, stage_outcome)
                unfinished = [
                    close_stage(stage, stage_outcome) for stage in active.values()
                ]
                if trace:
                    trace.finish(terminal_outcome, stage_outcome)
            finally:
                reset_current_chat_turn(turn_token)

        for event in unfinished:
            yield event
        yield WorkflowEvent(
            WorkflowEventType.ERROR,
            {
                "message": ERROR_WORKFLOW_FAILED,
                "reason": f"workflow_{terminal_outcome}",
                **(error or {}),
                "outcome": terminal_outcome,
            },
        )


_workflow = ReflexLearnerWorkflow()


def get_workflow() -> ReflexLearnerWorkflow:
    """Returns the process-local workflow wrapper."""
    return _workflow


def resolve_response_evidence(
    evidence: ResponseEvidence | None,
    *,
    get_document=None,
) -> ResponseEvidence | None:
    """Resolve relationship references and backfill summaries for saved passages."""
    if evidence is None:
        return None
    previewed_notes = [
        source
        for source in evidence.sources
        if source.kind == "note"
        and ((source.excerpt or "").strip() or source.supports_relationship)
    ]
    summarized_ids = {
        source.chunk_id for source in previewed_notes if (source.summary or "").strip()
    }
    references = [
        source.chunk_id
        for source in evidence.sources
        if source.kind == "note"
        and source.chunk_id
        and source.chunk_id not in summarized_ids
    ]
    if not references:
        return evidence
    try:
        if get_document is None:
            store = get_workflow()._get_document_store()

            def get_document(chunk_id):
                return store.get_document(chunk_id, raise_error=False)

        details = {
            source.chunk_id: source
            for source in resolve_note_chunks(get_document, references)
            if source.excerpt or source.summary
        }
    except Exception as exc:
        logger.warning(
            "Response note previews unavailable", error_type=type(exc).__name__
        )
        return evidence
    previewed_ids = {source.chunk_id for source in previewed_notes}
    sources = []
    for source in evidence.sources:
        note = details.get(source.chunk_id) if source.kind == "note" else None
        if note is not None:
            if source.chunk_id not in previewed_ids:
                continue
            if (
                (source.excerpt or "").strip() or source.supports_relationship
            ) and note.summary:
                source = source.model_copy(update={"summary": note.summary})
        sources.append(source)
    sources.extend(
        note.model_copy(update={"supports_relationship": True})
        for chunk_id, note in details.items()
        if chunk_id not in previewed_ids
    )
    return evidence.model_copy(update={"sources": sources})
