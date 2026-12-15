"""Offline boundary cases for the compiled learner and shared delivery wrapper."""

import asyncio
import json
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver

from backend.configs.constants import RETRIEVAL_NO_RESULTS, RETRIEVAL_TOPIC_MISMATCH
from backend.configs.models import ModelSettings
from backend.configs.paths import PathSettings
from backend.configs.search import KnowledgeGraphSearchSettings
from backend.configs.storage import StorageSettings
from backend.utils.chat_errors import KnowledgeBaseUnavailable
from backend.utils.chat_limits import (
    ChatLimitService,
    ChatLimitsSettings,
    ChatTurnContext,
)
from backend.workflows.agents.factory import AgentsFactory
from backend.workflows.agents.schemas import ResearchResult, RoutingDecision
from backend.workflows.agents.tools import (
    KnowledgeSearchInput,
    QueryListInput,
    WebResearchInput,
)
from backend.workflows.learner import LearnerWorkflow
from backend.workflows.learner_reflex import ReflexLearnerWorkflow
from backend.workflows.presentation import (
    GraphNode,
    GraphPayload,
    GraphToolResult,
    ResponseEvidence,
    ResponseSource,
)

TEXT = "search_knowledge_base"
GRAPH = "get_subgraphs_to_visualize"
WEB = "deep_web_research"
QUERY = "Attention mechanisms"
LOCAL = "Please check only my local notes for attention mechanisms. Don’t search online in this turn."
QUESTION = "Compare attention mechanisms and their resource trade-offs."
FOLLOW_UP = "Can you visualize that?"
MAP = "Please draw a grounded map of attention mechanisms."
HISTORY = [
    {"role": "user", "content": "Explain attention mechanisms."},
    {"role": "assistant", "content": "Earlier explanation.", "agent": "analyst"},
]
NOTE = ResponseSource(
    kind="note",
    source_id="note:attention",
    chunk_id="attention",
    excerpt="Attention weights context.",
)
GRAPH_RESULT = GraphToolResult(
    queries=[QUERY],
    graph=GraphPayload(
        artifact_id="11111111-2222-4333-8444-555555555555",
        title=QUERY,
        nodes=[
            GraphNode(id="attention", label="Attention", source_ids=[NOTE.source_id])
        ],
        edges=[],
        sources=[NOTE],
    ),
)
TEXT_ARGS = {
    "queries": [QUERY],
    "topic_policy": "named",
    "required_topics": [["Attention"]],
}


def call(name, args):
    return {"name": name, "args": args, "id": f"fixture-{name}", "type": "tool_call"}


@dataclass(frozen=True)
class Case:
    name: str
    question: str = QUESTION
    route: str = "retriever"
    selection: str = "text"
    result: str = "mismatch"
    scope: str = "in_scope"
    modality: str = "text"
    local_only: bool = False
    follow_up: bool = False


CASES = (
    Case("blank_length", selection="blank"),
    Case("invalid_aliases", selection="aliases"),
    Case("malformed", selection="malformed"),
    Case("unknown", selection="unknown"),
    Case("other_agent_tool", selection="web"),
    Case("multiple", selection="multiple"),
    Case("unverified_broad", selection="broad", scope="ambiguous"),
    Case("invalid_graph_args", MAP, selection="graph_args", modality="graph"),
    Case("tool_exception", result="exception"),
    Case("tool_absent", result="absent"),
    Case("tool_empty_payload", result="empty_payload"),
    Case("tool_typed_error", result="typed_error"),
    Case(
        "ambiguous_instruction",
        "Explain the trade-offs of using only my local notes.",
        route="researcher",
    ),
    Case(
        "quoted_contraction",
        "The example says 'Please. Don't search online'. Search online for attention.",
        route="researcher",
    ),
    Case(
        "local_only_question",
        "Can you use only my local notes for this?",
        route="researcher",
        local_only=True,
    ),
    Case(
        "graph_malformed_selection",
        "Show how those ideas connect.",
        selection="malformed_graph",
        modality="graph",
    ),
    Case("genuine_miss"),
    Case(
        "same_clause_prohibition",
        "Search online for attention, but don't search online.",
        route="researcher",
        local_only=True,
    ),
    Case(
        "local_only_suffix",
        "Compare attention, using only my local knowledge base.",
        local_only=True,
    ),
    Case("empty_sentinel", result="empty_sentinel"),
    Case("local_only_miss", LOCAL, local_only=True),
    Case("local_only_model_route", LOCAL, route="researcher", local_only=True),
    Case(
        "ambiguous_local_only_route",
        LOCAL,
        route="researcher",
        scope="ambiguous",
        local_only=True,
    ),
    Case(
        "fresh_web_request",
        "Please search online for attention mechanisms.",
        route="researcher",
    ),
    Case(
        "quoted_restriction",
        "Compare attention. The example says “don’t search online”; please search online.",
        route="researcher",
    ),
    Case(
        "negated_restriction",
        "Don't use only my local notes. Search online for attention.",
        route="researcher",
    ),
    Case(
        "conflicting_restriction",
        "Search online for attention. Do not search online.",
        route="researcher",
        local_only=True,
    ),
    Case("graph_blank", FOLLOW_UP, selection="blank", modality="graph", follow_up=True),
    Case("graph_wrong_tool", MAP, modality="graph"),
    Case("graph_empty", MAP, selection="graph", result="graph_empty", modality="graph"),
    Case(
        "graph_selected_empty",
        "Show how those ideas connect.",
        selection="graph",
        result="graph_empty",
        modality="graph",
    ),
    Case(
        "graph_malformed_result",
        MAP,
        selection="graph",
        result="bad_graph",
        modality="graph",
    ),
    Case(
        "graph_valid",
        FOLLOW_UP,
        selection="graph",
        result="graph",
        modality="graph",
        follow_up=True,
    ),
    Case(
        "explicit_graph_visualizer_route",
        MAP,
        route="visualizer",
        selection="graph",
        result="graph",
        modality="graph",
    ),
    Case(
        "negated_graph", "Don't visualize it. Explain attention in text.", result="text"
    ),
    Case(
        "quoted_graph", "Explain the example “draw a map of attention”.", result="text"
    ),
    Case("local_text", result="text"),
)

AMBIGUITY_CASES = (
    Case("clarify-ambiguity", "What is EAGLE?", scope="ambiguous", result="web_miss"),
    Case(
        "ambiguous_researcher",
        "What is EAGLE?",
        route="researcher",
        scope="ambiguous",
        result="web_miss",
    ),
    Case(
        "ambiguous_visualizer",
        "Can you draw a map of EAGLE?",
        route="visualizer",
        selection="graph",
        result="graph",
        scope="ambiguous",
        modality="graph",
    ),
)


def selected_calls(case):
    if case.selection == "blank":
        return AIMessage(content="", response_metadata={"finish_reason": "length"})
    if case.selection in {"malformed", "malformed_graph"}:
        name = GRAPH if case.selection == "malformed_graph" else TEXT
        return AIMessage(content="", invalid_tool_calls=[call(name, "{")])
    calls = {
        "text": [call(TEXT, TEXT_ARGS)],
        "aliases": [
            call(
                TEXT,
                TEXT_ARGS
                | {
                    "required_topics": [
                        [
                            "Attention",
                            "Self attention",
                            "Cross attention",
                            "Attention layer",
                        ]
                    ]
                },
            )
        ],
        "broad": [call(TEXT, {"queries": [QUERY], "topic_policy": "broad"})],
        "unknown": [call("unbound_tool", {})],
        "web": [call(WEB, {"topic": QUERY})],
        "multiple": [call(TEXT, TEXT_ARGS), call(GRAPH, {"queries": [QUERY]})],
        "graph_args": [call(GRAPH, {"queries": []})],
        "graph": [call(GRAPH, {"queries": [QUERY]})],
    }
    return AIMessage(content="", tool_calls=calls[case.selection])


class ScriptedModel(RunnableLambda):
    def bind_tools(self, _tools):
        return self

    def with_structured_output(self, _schema, **_kwargs):
        return self


class TurnRecorder:
    def __init__(self):
        self.root_id = None
        self.state = {}
        self.error = None

    def start(self, **_kwargs):
        pass

    def retain_response_binding(self, *_args):
        pass

    def observe(self, event):
        if not event["parent_ids"] and event["name"] == "LangGraph":
            self.root_id = event["run_id"]
        if event["parent_ids"] == [self.root_id] and event["event"] == "on_chain_end":
            output = event["data"].get("output")
            if isinstance(output, dict):
                self.state.update(output)


class Replay:
    def __init__(self):
        self.case = None
        self.settings = KnowledgeGraphSearchSettings(
            _env_file=None,
            analyst_retrieval_mode="legacy_vector_context",
            visualizer_retrieval_mode="optimized",
        )
        models = ModelSettings()
        scripts = {
            id(models.orchestrator): ("orchestrator", self.route),
            id(models.retriever): ("retriever", self.selection),
            id(models.researcher.with_tools): (
                "researcher_with_tools",
                lambda: AIMessage(content="", tool_calls=[call(WEB, {"topic": QUERY})]),
            ),
            id(models.researcher.structured): (
                "researcher_structured",
                self.research_result,
            ),
            id(models.analyst): (
                "analyst",
                lambda: AIMessage(content="Attention weights context."),
            ),
            id(models.mentor): (
                "mentor",
                lambda: AIMessage(content="What does the attention weight tell you?"),
            ),
        }

        def model(settings):
            name, choose = scripts.get(id(settings), ("unexpected_model", lambda: None))

            def respond(_messages):
                self.models.append(name)
                return choose()

            return ScriptedModel(respond, name=name)

        def tool(name, schema, function, response_format="content", *, coroutine=None):
            return StructuredTool.from_function(
                function,
                coroutine=coroutine,
                name=name,
                description="Deterministic offline fixture.",
                args_schema=schema,
                response_format=response_format,
            )

        with (
            patch.object(AgentsFactory, "get_llm_by_role", side_effect=model),
            patch.object(
                LearnerWorkflow,
                "_build_kb_search_tool",
                return_value=tool(
                    TEXT,
                    KnowledgeSearchInput,
                    self.text,
                    "content_and_artifact",
                    coroutine=self.text_async,
                ),
            ),
            patch.object(
                LearnerWorkflow,
                "_build_visualizer_tool",
                return_value=tool(GRAPH, QueryListInput, self.graph),
            ),
            patch.object(
                LearnerWorkflow, "get_checkpointer", return_value=MemorySaver()
            ),
        ):
            workflow = LearnerWorkflow(
                models,
                PathSettings.model_construct(),
                StorageSettings.model_construct(),
                None,
                self.settings,
                prepared_indexer=SimpleNamespace(kg_search_settings=self.settings),
                web_search_tool=tool(WEB, WebResearchInput, self.web),
                chat_limit_service=ChatLimitService(
                    settings=ChatLimitsSettings(
                        _env_file=None, shared_quotas_enabled=False
                    )
                ),
            )
            self.workflow = workflow
            self.wrapper = ReflexLearnerWorkflow()
            self.wrapper._graph = workflow.run()

    def route(self):
        if self.case.route == "invalid":
            return {
                "raw": AIMessage(content='{"request_scope":"ambiguous"}'),
                "parsed": None,
                "parsing_error": None,
            }
        decision = RoutingDecision(
            request_scope=self.case.scope,
            next_step=self.case.route,
            reasoning="Scripted route.",
        )
        return {
            "raw": AIMessage(content=json.dumps(decision.model_dump())),
            "parsed": None,
            "parsing_error": None,
        }

    def selection(self):
        response = selected_calls(self.case)
        self.selected = [
            entry["name"]
            for entry in [*response.tool_calls, *response.invalid_tool_calls]
        ]
        return response

    def research_result(self):
        if self.case.result == "web_miss":
            return ResearchResult(
                key_findings="",
                sources=[],
                confidence_level="low",
                status="no_relevant_info",
            )
        return ResearchResult(
            key_findings="Attention assigns weights to context.",
            sources=[
                {
                    "title": "Synthetic attention reference",
                    "url": "https://example.test/attention",
                    "type": "paper",
                }
            ],
            confidence_level="high",
            status="success",
        )

    async def text_async(self, queries, topic_policy, required_topics=None):
        if self.case.result == "cancelled":
            self.dispatched.append(TEXT)
            self.tool_started.set()
            await asyncio.Future()
        return self.text(queries, topic_policy, required_topics)

    def text(self, queries, topic_policy, required_topics=None):
        self.dispatched.append(TEXT)
        match self.case.result:
            case "exception":
                raise RuntimeError("Synthetic tool failure")
            case "typed_error":
                raise KnowledgeBaseUnavailable()
            case "absent":
                return None, None
            case "empty_payload":
                return "", None
            case "text":
                return (
                    "[SOURCE] (Score: 0.90) Attention weights context.",
                    ResponseEvidence(sources=[NOTE]),
                )
            case "empty_sentinel" | "web_miss":
                return RETRIEVAL_NO_RESULTS, None
            case _:
                return RETRIEVAL_TOPIC_MISMATCH, None

    def graph(self, queries):
        self.dispatched.append(GRAPH)
        if self.case.result == "bad_graph":
            return {"queries": queries, "graph": {}}
        graph = GRAPH_RESULT.graph if self.case.result == "graph" else None
        return GraphToolResult(queries=queries, graph=graph).model_dump(mode="json")

    def web(self, topic):
        self.dispatched.append(WEB)
        if self.case.result == "web_miss":
            return "No relevant fixture evidence."
        return "Synthetic reference. Attention assigns weights to context."

    async def run(
        self,
        case,
        *,
        session="fixture-session",
        history=None,
        path="stream_with_tokens",
    ):
        self.case = case
        session = str(uuid5(NAMESPACE_URL, session))
        self.models, self.selected, self.dispatched = [], [], []
        recorder = TurnRecorder()
        turn = ChatTurnContext("fixture-visitor", session)
        if history is None:
            history = HISTORY if case.follow_up else []
        extra = (
            {"evaluation_observer": recorder, "turn_context": turn}
            if path == "stream_with_tokens"
            else {}
        )
        events = [
            event
            async for event in getattr(self.wrapper, path)(
                case.question, history, session_id=session, **extra
            )
        ]
        response = next(
            (event.data for event in events if event.type.value == "response"), {}
        )
        artifacts = next(
            (
                event.data["artifacts"]
                for event in events
                if event.type.value == "visualization"
            ),
            [],
        )
        terminal = events[-1]
        state = recorder.state
        evidence = response.get("evidence")
        return {
            "case": case.name,
            "question": case.question,
            "requested_modality": case.modality,
            "local_only": case.local_only,
            "selected": self.selected,
            "dispatched": self.dispatched,
            "workers": [
                event.data["agent"]
                for event in events
                if event.type.value == "agent_start"
            ],
            "model_attempts": self.models,
            "provider_attempt_count": turn.llm_provider_attempts,
            "retries_used": turn.retries_used,
            "fixture_attempts": self.dispatched.count(WEB),
            "retrieval_status": state.get("retrieval_status", "not_run"),
            "retrieval_limitation": state.get("retrieval_limitation"),
            "request_scope": state.get("request_scope", "unclassified"),
            "routing_validated": state.get("routing_validated", False),
            "sources_exhausted": state.get("sources_exhausted", False),
            "terminal_event": terminal.type.value,
            "terminal_outcome": terminal.data.get("outcome"),
            "terminal_status": terminal.data.get("status"),
            "error_reason": terminal.data.get("reason"),
            "response_agent": response.get("agent"),
            "response": response.get("content") or terminal.data.get("message"),
            "evidence": evidence.model_dump(mode="json") if evidence else None,
            "artifacts": artifacts,
            "output_modality": "graph"
            if artifacts
            else "text"
            if response
            else "error",
            "context_cleared": not state.get("context")
            and not state.get("context_evidence"),
        }


EXPECTED = {
    # Raw retrieval status, terminal outcome, dispatched tools, model attempts.
    "blank_length": ("no_tool_call", "limitation", [], 2),
    "invalid_aliases": ("invalid_model_output", "limitation", [], 2),
    "malformed": ("invalid_model_output", "limitation", [], 2),
    "unknown": ("invalid_model_output", "limitation", [], 2),
    "other_agent_tool": ("invalid_model_output", "limitation", [], 2),
    "multiple": ("invalid_model_output", "limitation", [], 2),
    "unverified_broad": ("not_run", "limitation", [], 1),
    "invalid_graph_args": ("invalid_model_output", "limitation", [], 2),
    "tool_exception": ("tool_error", "limitation", [TEXT], 2),
    "tool_absent": ("tool_error", "limitation", [TEXT], 2),
    "tool_empty_payload": ("tool_error", "limitation", [TEXT], 2),
    "tool_typed_error": ("not_run", "error", [TEXT], 2),
    "same_clause_prohibition": ("topic_mismatch", "no_results", [TEXT], 2),
    "local_only_suffix": ("topic_mismatch", "no_results", [TEXT], 2),
    "ambiguous_instruction": ("not_run", "answer", [WEB], 4),
    "quoted_contraction": ("not_run", "answer", [WEB], 4),
    "local_only_question": ("topic_mismatch", "no_results", [TEXT], 2),
    "graph_malformed_selection": ("invalid_model_output", "limitation", [], 2),
    "genuine_miss": ("topic_mismatch", "answer", [TEXT, WEB], 5),
    "empty_sentinel": ("no_results", "answer", [TEXT, WEB], 5),
    "local_only_miss": ("topic_mismatch", "no_results", [TEXT], 2),
    "local_only_model_route": ("topic_mismatch", "no_results", [TEXT], 2),
    "ambiguous_local_only_route": ("not_run", "limitation", [], 1),
    "fresh_web_request": ("not_run", "answer", [WEB], 4),
    "quoted_restriction": ("not_run", "answer", [WEB], 4),
    "negated_restriction": ("not_run", "answer", [WEB], 4),
    "conflicting_restriction": ("topic_mismatch", "no_results", [TEXT], 2),
    "graph_blank": ("no_tool_call", "limitation", [], 2),
    "graph_wrong_tool": ("invalid_model_output", "limitation", [], 2),
    "graph_empty": ("adequate", "limitation", [GRAPH], 2),
    "graph_selected_empty": ("adequate", "limitation", [GRAPH], 2),
    "graph_malformed_result": ("tool_error", "limitation", [GRAPH], 2),
    "graph_valid": ("adequate", "graph", [GRAPH], 2),
    "explicit_graph_visualizer_route": ("adequate", "graph", [GRAPH], 2),
    "negated_graph": ("adequate", "answer", [TEXT], 3),
    "quoted_graph": ("adequate", "answer", [TEXT], 3),
    "local_text": ("adequate", "answer", [TEXT], 3),
}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_compiled_workflow_reliability(case):
    row = asyncio.run(Replay().run(case))
    status, outcome, dispatched, models = EXPECTED[case.name]
    assert row["retrieval_status"] == status
    assert row["terminal_outcome"] == outcome
    assert row["dispatched"] == dispatched
    assert len(row["model_attempts"]) == row["provider_attempt_count"] == models
    if outcome in {"no_results", "limitation"}:
        assert row["terminal_event"] == "complete"
        assert row["response_agent"] == "system"
        assert row["output_modality"] == "text"
        assert row["context_cleared"] and not row["evidence"] and not row["artifacts"]
        assert not {"researcher", "analyst"} & set(row["workers"])
        if case.scope == "ambiguous":
            assert row["error_reason"] == "clarification_required"
            assert "context" in row["response"] and row["response"].endswith("?")
        elif case.modality == "graph":
            assert "grounded map" in row["response"] and "note" in row["response"]
            if status in {"no_tool_call", "invalid_model_output", "tool_error"}:
                assert "couldn't complete the local lookup" in row["response"]
        elif outcome == "no_results":
            assert "adequate local evidence" in row["response"]
        else:
            assert "couldn't complete the local lookup" in row["response"]
    elif outcome == "answer":
        assert row["response_agent"] == "analyst"
        assert row["response"] == "Attention weights context."
        kind = "web" if WEB in dispatched else "note"
        assert [source["kind"] for source in row["evidence"]["sources"]] == [kind]
        if kind == "note":
            assert row["evidence"]["sources"] == [NOTE.model_dump(mode="json")]
    elif outcome == "graph":
        expected = GRAPH_RESULT.graph.model_copy(update={"retrieval_queries": [QUERY]})
        assert row["artifacts"] == [expected.model_dump(mode="json")]
        assert row["workers"] == [
            "orchestrator",
            "retriever",
            "orchestrator",
            "visualizer",
            "orchestrator",
        ]
    else:
        assert row["error_reason"] == "knowledge_base_unavailable"
    if case.result == "graph_empty":
        assert "visualizer" in row["workers"]


@pytest.mark.parametrize(
    "case_name", ["blank_length", "local_only_miss", "graph_empty"]
)
def test_shared_wrapper_fallback_parity(case_name):
    case = next(case for case in CASES if case.name == case_name)

    async def compare():
        replay = Replay()
        rows = [
            await replay.run(case, path=path)
            for path in ("stream_with_tokens", "stream_with_status", "process_message")
        ]
        assert {row["terminal_event"] for row in rows} == {"complete"}
        assert {row["response_agent"] for row in rows} == {"system"}
        assert all(row["response"] == rows[0]["response"] for row in rows)

    asyncio.run(compare())


@pytest.mark.parametrize("case", AMBIGUITY_CASES, ids=lambda case: case.name)
@pytest.mark.parametrize(
    "path", ["stream_with_tokens", "stream_with_status", "process_message"]
)
def test_ambiguous_lookup_stops_for_clarification(case, path):
    row = asyncio.run(Replay().run(case, path=path))
    assert row["model_attempts"] == ["orchestrator"], row
    assert row["selected"] == row["dispatched"] == row["artifacts"] == []
    assert row["evidence"] is None
    assert row["terminal_event"] == "complete"
    assert row["response_agent"] == "system"
    assert "context" in row["response"] and row["response"].endswith("?")
    assert row["response"].count("?") == 1
    assert "Scripted route." not in row["response"]
    if path == "stream_with_tokens":
        assert row["request_scope"] == "ambiguous" and row["routing_validated"]
        assert row["retrieval_status"] == "not_run" and not row["sources_exhausted"]
        assert row["provider_attempt_count"] == 1 and row["fixture_attempts"] == 0
        assert row["retries_used"] == 0
        assert row["workers"] == ["orchestrator"]
        assert row["terminal_status"] == "success"
        assert row["terminal_outcome"] == "limitation"
        assert row["error_reason"] == "clarification_required"


async def replay_clarified_follow_up(local_only):
    replay = Replay()
    opening = Case(
        "opening_ambiguous",
        "What are weights?"
        if local_only
        else "What are weights? Use only my local notes.",
        route="researcher",
        scope="ambiguous",
        result="web_miss",
        local_only=not local_only,
    )
    first = await replay.run(opening)
    history = [
        {"role": "user", "content": opening.question},
        {"role": "assistant", "content": first["response"]},
    ]
    question = "I mean attention weights in Transformer self-attention."
    if local_only:
        question += " Use only my local notes."
    second = await replay.run(
        Case("qualified", question, local_only=local_only), history=history
    )
    return first, second


@pytest.mark.parametrize("local_only", [False, True])
def test_clarified_follow_up_uses_current_turn_permissions(local_only):
    first, second = asyncio.run(replay_clarified_follow_up(local_only))
    assert first["error_reason"] == "clarification_required"
    assert second["request_scope"] == "in_scope"
    assert second["retrieval_status"] == "topic_mismatch"
    if local_only:
        assert second["terminal_outcome"] == "no_results"
        assert second["dispatched"] == [TEXT]
    else:
        assert second["terminal_outcome"] == "answer"
        assert second["dispatched"] == [TEXT, WEB]
        assert [source["kind"] for source in second["evidence"]["sources"]] == ["web"]


def test_ambiguous_non_lookup_keeps_active_mentor_and_allows_explicit_switch():
    async def episode():
        replay = Replay()
        first = await replay.run(Case("quiz", "Quiz me on attention.", route="mentor"))
        history = [
            {"role": "user", "content": first["question"]},
            {"role": "assistant", "content": first["response"]},
        ]
        second = await replay.run(
            Case("continue", "I'm stuck.", route="mentor", scope="ambiguous"),
            history=history,
        )
        history.extend(
            [
                {"role": "user", "content": second["question"]},
                {"role": "assistant", "content": second["response"]},
            ]
        )
        third = await replay.run(
            Case("switch", "Stop the quiz and explain attention.", result="text"),
            history=history,
        )
        return second, third

    continuation, switch = asyncio.run(episode())
    assert continuation["request_scope"] == "ambiguous"
    assert continuation["terminal_outcome"] == "answer"
    assert continuation["response_agent"] == "mentor"
    assert continuation["model_attempts"] == ["orchestrator", "mentor"]
    assert continuation["dispatched"] == []
    assert (
        switch["terminal_outcome"] == "answer" and switch["response_agent"] == "analyst"
    )
    assert switch["dispatched"] == [TEXT]


@pytest.mark.parametrize(
    "case, terminal, outcome, reason",
    [
        (
            Case("malformed_route", route="invalid"),
            "error",
            "error",
            "ai_response_invalid",
        ),
        (
            Case(
                "scope_refusal",
                "Please tell me about biological cats",
                scope="out_of_scope",
            ),
            "complete",
            "out_of_scope",
            None,
        ),
        (
            Case("no_lookup", route="__end__", scope="ambiguous"),
            "complete",
            "empty",
            None,
        ),
    ],
)
def test_non_lookup_terminal_controls(case, terminal, outcome, reason):
    row = asyncio.run(Replay().run(case))
    assert row["model_attempts"] == ["orchestrator"]
    assert row["dispatched"] == []
    assert (row["terminal_event"], row["terminal_outcome"], row["error_reason"]) == (
        terminal,
        outcome,
        reason,
    )
    if case.route == "invalid":
        assert not row["routing_validated"]


async def replay_two_turns():
    replay = Replay()
    first_case = next(case for case in CASES if case.name == "local_only_miss")
    next_case = next(case for case in CASES if case.name == "fresh_web_request")
    first = await replay.run(first_case, session="two-turn-session")
    history = [
        {"role": "user", "content": first_case.question},
        {
            "role": "assistant",
            "content": first["response"],
            "agent": first["response_agent"],
        },
    ]
    second = await replay.run(next_case, session="two-turn-session", history=history)
    return first, second


def test_local_only_permission_expires_on_the_next_turn():
    first, second = asyncio.run(replay_two_turns())
    assert first["terminal_outcome"] == "no_results"
    assert first["dispatched"] == [TEXT]
    assert second["terminal_outcome"] == "answer"
    assert second["retrieval_status"] == "not_run"
    assert second["dispatched"] == [WEB]
    assert [source["kind"] for source in second["evidence"]["sources"]] == ["web"]


def test_cancelled_local_execution_keeps_cancellation():
    async def cancel():
        replay = Replay()
        replay.tool_started = asyncio.Event()
        task = asyncio.create_task(replay.run(Case("cancelled", result="cancelled")))
        try:
            await asyncio.wait_for(replay.tool_started.wait(), timeout=2)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert replay.dispatched == [TEXT]

    asyncio.run(cancel())


def test_terminal_retriever_failure_clears_stale_state():
    from langchain_core.messages import HumanMessage

    from backend.workflows.agents.schemas import State

    replay = Replay()
    workflow = replay.workflow
    replay.case = Case("stale", selection="blank")
    replay.models = []
    state = State(
        messages=[HumanMessage(content=QUESTION)],
        context="[SOURCE] Stale context.",
        context_evidence=ResponseEvidence(sources=[NOTE]),
        visual_artifacts=[GRAPH_RESULT.graph.model_dump(mode="json")],
    )
    update = asyncio.run(workflow.retriever_node(state))
    assert update["context"] == ""
    assert update["context_evidence"] is None
    assert update["visual_artifacts"] == []
