import json
import logging
from io import StringIO
from uuid import uuid4

import pytest
import requests
from structlog.stdlib import ProcessorFormatter

from backend.configs.constants import WORKFLOW_LOGGING
from backend.configs.observability import LangSmithSettings


def test_trace_batch_contains_only_bounded_diagnostics(monkeypatch):
    from backend.utils.chat_tracing import TraceCapture

    payloads = []

    def send(self, request, **kwargs):
        assert request.url == "https://trace.invalid/runs/batch"
        payloads.append(json.loads(request.body))
        result = requests.Response()
        result.status_code = 200
        result._content = b"{}"
        return result

    monkeypatch.setattr(requests.Session, "send", send)
    monkeypatch.setenv("LANGCHAIN_REVISION_ID", "SENTINEL_REVISION")
    monkeypatch.setenv("LANGSMITH_TRACING_SAMPLING_RATE", "0")
    monkeypatch.setenv("LANGSMITH_OTEL_ENABLED", "true")
    turn_id = str(uuid4())
    settings = LangSmithSettings(
        _env_file=None,
        wp2_langsmith_enabled=True,
        wp2_langsmith_sample_rate=1,
        langsmith_endpoint="https://trace.invalid",
        langsmith_api_key="lsv2_pt_SENTINEL_KEY",
        langsmith_project="wp2-tests",
    )
    trace = TraceCapture.sample(turn_id, settings)
    assert trace is not None
    trace.start("agent-id", "agent", "analyst")
    trace.start("tool-id", "tool", "deep_web_research", ["agent-id"])
    trace.close("tool-id", "failed")
    trace.close("agent-id", "completed")
    trace.finish("answer").result(timeout=3)
    assert len(payloads) == 1
    assert "SENTINEL" not in json.dumps(payloads)
    root, agent, tool = payloads[0]["post"]
    assert root["extra"]["metadata"] == {"turn_id": turn_id, "outcome": "answer"}
    assert agent["trace_id"] == tool["trace_id"] == root["id"]
    assert agent["parent_run_id"] == root["id"]
    assert tool["parent_run_id"] == agent["id"]
    assert tool["error"] == "failed"


def test_nested_serving_callbacks_cannot_export_private_data(monkeypatch):
    import asyncio

    from langsmith import Client
    from langsmith.utils import get_env_var, tracing_is_enabled

    from backend.configs.chat_limits import ChatLimitsSettings
    from backend.utils import chat_tracing
    from backend.utils.chat_limits import ChatLimitService
    from scripts.smoke_chat_observability import (
        FakeTraceTransport,
        submit,
        trace_settings,
    )

    config = trace_settings()
    transport = FakeTraceTransport()
    logs = StringIO()
    handler = next(
        handler
        for handler in logging.getLogger(WORKFLOW_LOGGING).handlers
        if isinstance(handler.formatter, ProcessorFormatter)
    )
    monkeypatch.setattr(handler, "stream", logs)
    monkeypatch.setattr(
        chat_tracing._TraceSession,
        "send",
        lambda session, request, **kw: transport.send(session, request, **kw),
    )
    monkeypatch.setattr(chat_tracing, "_settings", lambda: config)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv(
        "LANGSMITH_RUNS_ENDPOINTS",
        '{"https://ambient.invalid":"SYNTHETIC_AMBIENT_KEY"}',
    )
    monkeypatch.setenv("LANGSMITH_REVISION_ID", "SYNTHETIC_REVISION")
    monkeypatch.setenv("LANGSMITH_OTEL_ENABLED", "true")
    monkeypatch.setattr(
        Client,
        "create_run",
        lambda *args, **kwargs: pytest.fail("Raw create path was used"),
    )
    monkeypatch.setattr(
        Client,
        "update_run",
        lambda *args, **kwargs: pytest.fail("Raw update path was used"),
    )

    async def run():
        limits = ChatLimitService(
            settings=ChatLimitsSettings(
                _env_file=None,
                shared_quotas_enabled=False,
            )
        )
        for failure in (False, True):
            transport.received.clear()
            state = await submit(limits, failure=failure)
            assert await asyncio.to_thread(transport.received.wait, 3)
            batch = transport.payloads[-1]
            serialized = json.dumps(batch)
            assert "SYNTHETIC_" not in serialized
            assert state.session_id not in serialized
            assert state.visitor_id not in serialized
            assert set(batch) == {"post"}
            root, agent, model, tool = batch["post"]
            assert root["extra"]["metadata"]["turn_id"] == state.executions[-1].turn_id
            assert [span["name"] for span in (agent, model, tool)] == [
                "analyst",
                "chat_model",
                "search_knowledge_base",
            ]
            assert all(span["trace_id"] == root["id"] for span in (agent, model, tool))
            assert agent["parent_run_id"] == root["id"]
            assert tool["parent_run_id"] == model["parent_run_id"] == agent["id"]
            assert all(run["inputs"] == run["outputs"] == {} for run in batch["post"])
            assert all(
                not ({"events", "tags", "serialized", "attachments"} & run.keys())
                for run in batch["post"]
            )
            assert tool.get("error") == ("failed" if failure else None)
            assert root.get("error") == ("error" if failure else None)
        assert tracing_is_enabled()

    get_env_var.cache_clear()
    try:
        assert tracing_is_enabled()
        asyncio.run(run())
    finally:
        get_env_var.cache_clear()
    assert len(transport.payloads) == 2
    assert "SYNTHETIC_" not in logs.getvalue()
    rows = [json.loads(line) for line in logs.getvalue().splitlines()]
    for payload in transport.payloads:
        root = payload["post"][0]
        turn_id = root["extra"]["metadata"]["turn_id"]
        linked = [row for row in rows if row.get("turn_id") == turn_id]
        assert {row["event"] for row in linked} == {
            "chat_stage_closed",
            "chat_trace_sampled",
            "chat_turn_terminal",
        }
        assert (
            next(
                row["trace_id"]
                for row in linked
                if row["event"] == "chat_trace_sampled"
            )
            == root["id"]
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"wp2_langsmith_enabled": False},
        {"wp2_langsmith_sample_rate": 0.2},
        {"langsmith_api_key": ""},
        {"langsmith_api_key": "invalid"},
        {"langsmith_endpoint": "https://user:secret@trace.invalid"},
        {"langsmith_endpoint": "http://trace.invalid"},
        {"langsmith_project": ""},
        {},
    ],
)
def test_disabled_unsampled_or_invalid_setup_never_uses_default_client(
    monkeypatch, overrides
):
    from backend.utils import chat_tracing
    from scripts.smoke_chat_observability import trace_settings

    config = trace_settings().model_dump()
    settings = LangSmithSettings(_env_file=None, **(config | overrides))
    monkeypatch.setattr(chat_tracing, "random", lambda: 0.5)
    called = []

    def fail(*args):
        called.append(args)
        raise RuntimeError("SYNTHETIC_SDK_SETUP")

    monkeypatch.setattr(chat_tracing, "_client", fail)
    assert chat_tracing.TraceCapture.sample(str(uuid4()), settings) is None
    assert len(called) == (0 if overrides else 1)


def test_unsampled_or_unavailable_diagnostics_keep_serving_and_alternate_streams_working(
    monkeypatch,
):
    import asyncio

    from langsmith import Client, tracing_context

    from backend.configs.chat_limits import ChatLimitsSettings
    from backend.configs.enums import WorkflowEventType
    from backend.utils import chat_tracing
    from backend.utils.chat_limits import ChatLimitService
    from scripts.smoke_chat_observability import (
        submit,
        synthetic_workflow,
        trace_settings,
    )

    settings = trace_settings().model_copy(update={"wp2_langsmith_sample_rate": 0})
    monkeypatch.setattr(chat_tracing, "_settings", lambda: settings)

    def upload(*args, **kwargs):
        pytest.fail("Unsampled or alternate stream tried to export")

    monkeypatch.setattr(Client, "create_run", upload)
    monkeypatch.setattr(Client, "update_run", upload)
    monkeypatch.setattr(Client, "batch_ingest_runs", upload)

    def fail_closed(*args):
        raise RuntimeError("SYNTHETIC_SETUP_ERROR")

    monkeypatch.setattr(chat_tracing, "_client", fail_closed)
    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )

    async def run():
        nonlocal settings
        with tracing_context(
            enabled=True, metadata={"context": "SYNTHETIC_PARENT_CONTEXT"}
        ):
            await submit(limits)
            settings = trace_settings()
            await submit(limits)
            wrapper = synthetic_workflow(limits)
            for stream in (
                wrapper.process_message,
                wrapper.stream_with_status,
                wrapper.stream_with_tokens,
            ):
                events = [event async for event in stream("Synthetic alternate", [])]
                assert events[-1].type == WorkflowEventType.COMPLETE

    asyncio.run(run())


@pytest.mark.parametrize("legacy_flag", ["LANGCHAIN_TRACING", "LANGCHAIN_HANDLER"])
def test_deprecated_ambient_tracing_cannot_break_serving_or_upload(
    legacy_flag, monkeypatch
):
    import asyncio

    from langsmith import Client, tracing_context
    from langsmith.run_helpers import get_tracing_context

    from app.app import app
    from backend.configs.chat_limits import ChatLimitsSettings
    from backend.utils.chat_limits import ChatLimitService
    from scripts.smoke_chat_observability import submit

    monkeypatch.setenv(legacy_flag, "true")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")

    def upload(*args, **kwargs):
        pytest.fail("Disabled tracing tried to upload a chat turn")

    monkeypatch.setattr(Client, "create_run", upload)
    monkeypatch.setattr(Client, "update_run", upload)
    monkeypatch.setattr(Client, "batch_ingest_runs", upload)
    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )

    async def run():
        async with app._run_lifespan_tasks(app._api):
            with tracing_context(
                enabled=True, tags=["outside-chat"], metadata={"caller": "test"}
            ):
                inherited = get_tracing_context()
                state = await submit(limits)
                assert state.messages[-1].content == "SYNTHETIC_ANSWER"
                assert get_tracing_context() == inherited

    asyncio.run(run())
