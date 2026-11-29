"""Drive the real chat submit handler with an isolated synthetic workflow."""

import argparse
import asyncio
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import requests
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from app import state as app_state
from backend.configs.chat_limits import ChatLimitsSettings
from backend.configs.enums import ModelRoleType
from backend.configs.observability import LangSmithSettings
from backend.utils import chat_tracing
from backend.utils.chat_errors import KnowledgeBaseUnavailable
from backend.utils.chat_limits import ChatLimitService
from backend.utils.chat_metrics import chat_metrics_lifespan
from backend.workflows.agents.schemas import State
from backend.workflows.learner import LearnerWorkflow
from backend.workflows.learner_reflex import ReflexLearnerWorkflow


def synthetic_workflow(limits, *, delay=0.0, failure=False):
    """Builds real graph callbacks around fake model and tool work."""
    workflow = object.__new__(LearnerWorkflow)
    workflow.models_settings = SimpleNamespace(
        analyst=SimpleNamespace(provider="ollama")
    )
    workflow.chat_limit_service = limits
    response = AIMessage(
        content="SYNTHETIC_ANSWER",
        additional_kwargs={"agent": "[ANALYST]", "reasoning": "SYNTHETIC_REASONING"},
        response_metadata={
            "finish_reason": "stop",
            "provider_detail": "SYNTHETIC_MODEL",
        },
        usage_metadata={"input_tokens": 0, "output_tokens": 4, "total_tokens": 4},
    )
    workflow.analyst = FakeMessagesListChatModel(responses=[response]).with_config(
        run_name="SYNTHETIC_RUN_NAME",
        tags=["SYNTHETIC_TAG"],
        metadata={"context": "SYNTHETIC_CALLBACK_METADATA"},
    )

    @tool("search_knowledge_base")
    async def retrieve(query: str) -> str:
        """Return synthetic evidence or fail synthetically."""
        assert query == "SYNTHETIC_TOOL_ARGUMENT"
        await asyncio.sleep(delay)
        if failure:
            raise KnowledgeBaseUnavailable from OSError("SYNTHETIC_EXCEPTION")
        return "SYNTHETIC_EVIDENCE"

    async def analyst(state: State):
        answer = await workflow.call_model(state.messages, ModelRoleType.analyst)
        selection = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "fixture-tool",
                    "name": "search_knowledge_base",
                    "args": {"query": "SYNTHETIC_TOOL_ARGUMENT"},
                }
            ],
        )
        results = await workflow.call_tools(selection)
        return {"messages": [answer], "context": results["search_knowledge_base"]}

    workflow.tools = {"search_knowledge_base": retrieve}
    graph = StateGraph(State)
    graph.add_node("analyst", analyst)
    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", END)
    wrapper = ReflexLearnerWorkflow()
    wrapper._graph = graph.compile()
    return wrapper


class SyntheticMemory:
    def get(self, *args, **kwargs):
        return None

    def get_prompt_summary(self, *args):
        return "SYNTHETIC_SESSION_SUMMARY"

    def replace_snapshot(self, snapshot):
        assert snapshot.executions


def trace_settings() -> LangSmithSettings:
    return LangSmithSettings(
        _env_file=None,
        wp2_langsmith_enabled=True,
        wp2_langsmith_sample_rate=1,
        langsmith_endpoint="https://trace.invalid",
        langsmith_api_key="lsv2_pt_SYNTHETIC_TRACE_KEY",
        langsmith_project="wp2-smoke",
    )


class FakeTraceTransport:
    """Intercepts the prepared request from the locked LangSmith client."""

    def __init__(self):
        self.payloads = []
        self.received = Event()

    def send(self, _session, request, **kwargs):
        assert request.url == "https://trace.invalid/runs/batch"
        self.payloads.append(json.loads(request.body))
        self.received.set()
        response = requests.Response()
        response.status_code = 200
        response._content = b"{}"
        return response


async def submit(limits, *, delay=0.0, failure=False):
    wrapper = synthetic_workflow(limits, delay=delay, failure=failure)
    state = app_state.AppState(_reflex_internal_init=True)
    with (
        patch.object(app_state, "get_workflow", lambda: wrapper),
        patch.object(app_state, "get_chat_limit_service", lambda: limits),
        patch.object(app_state, "get_session_memory_store", SyntheticMemory),
    ):
        await state._process_message("SYNTHETIC_PRIVATE_PROMPT")
    assert not state.is_processing
    assert state.executions[-1].outcome == ("error" if failure else "answer")
    return state


async def smoke(args):
    limits = ChatLimitService(
        settings=ChatLimitsSettings(
            _env_file=None,
            shared_quotas_enabled=False,
        )
    )
    tracing = FakeTraceTransport()
    selected = LangSmithSettings(_env_file=None, wp2_langsmith_enabled=False)
    with (
        patch.object(chat_tracing, "_settings", lambda: selected),
        patch.object(
            chat_tracing._TraceSession,
            "send",
            side_effect=lambda request, **kw: tracing.send(None, request, **kw),
        ),
    ):
        async with chat_metrics_lifespan():
            for round_index in range(args.rounds):
                for failure, count in ((False, args.successes), (True, args.failures)):
                    for index in range(count):
                        first = round_index == index == 0 and not tracing.payloads
                        selected = (
                            trace_settings()
                            if first
                            else LangSmithSettings(
                                _env_file=None,
                                wp2_langsmith_enabled=False,
                            )
                        )
                        state = await submit(
                            limits, delay=1.1 if first else 0, failure=failure
                        )
                        if first:
                            assert await asyncio.to_thread(tracing.received.wait, 3)
                            payload = tracing.payloads[0]
                            assert "SYNTHETIC_" not in json.dumps(payload)
                            root, *children = payload["post"]
                            turn_id = state.executions[-1].turn_id
                            assert root["extra"]["metadata"]["turn_id"] == turn_id
                            print(
                                json.dumps(
                                    {
                                        "event": "synthetic_trace_payload",
                                        "turn_id": turn_id,
                                        "root": root,
                                        "stages": children,
                                    }
                                ),
                                flush=True,
                            )
                if args.hold_seconds:
                    await asyncio.sleep(args.hold_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--successes", type=int, default=1)
    parser.add_argument("--failures", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--hold-seconds", type=float, default=0)
    args = parser.parse_args()
    if (
        min(args.successes, args.failures, args.hold_seconds) < 0
        or not 1 <= (args.successes + args.failures) * args.rounds <= 100
    ):
        parser.error("Run between 1 and 100 synthetic submits with a nonnegative hold.")
    if (Path(__file__).resolve().parents[1] / ".env").exists():
        parser.error("Use a source-only copy without a .env file.")
    asyncio.run(smoke(args))


if __name__ == "__main__":
    main()
