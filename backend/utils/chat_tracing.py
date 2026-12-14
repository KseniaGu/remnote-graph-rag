"""Manual, content-free LangSmith runs for the admitted serving workflow."""

import logging
import os
import re
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from random import random
from threading import BoundedSemaphore
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import requests
from langchain_core.tracers.context import tracing_v2_callback_var
from langsmith import Client, tracing_context

from backend.configs.observability import LangSmithSettings
from backend.utils.helpers import logger

AGENTS = {"orchestrator", "retriever", "researcher", "analyst", "mentor", "visualizer"}
TOOLS = {"search_knowledge_base", "get_subgraphs_to_visualize", "deep_web_research"}
_STAGE_OUTCOMES = {"completed", "failed", "interrupted", "incomplete", "cancelled"}
_ROOT_OUTCOMES = {
    "answer",
    "graph",
    "out_of_scope",
    "no_results",
    "limitation",
    "empty",
    "error",
    "interrupted",
    "incomplete",
    "cancelled",
}
_EXPORTING_TRACE: ContextVar[bool] = ContextVar("exporting_chat_trace", default=False)
_EXPORT_CAPACITY = BoundedSemaphore(value=8)
_EXPORT_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chat-trace")


def disable_legacy_tracing() -> None:
    """Clear unsupported LangChain v1 flags before the serving process handles requests."""
    # The pinned callback manager checks these outside the LangSmith tracing context.
    os.environ.pop("LANGCHAIN_TRACING", None)
    os.environ.pop("LANGCHAIN_HANDLER", None)


@contextmanager
def without_automatic_tracing() -> Iterator[None]:
    """Suppress inherited and ambient LangSmith callbacks in this execution scope."""
    token = tracing_v2_callback_var.set(None)
    try:
        with tracing_context(enabled=False, parent=False):
            yield
    finally:
        tracing_v2_callback_var.reset(token)


def _turn_uuid(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        canonical = UUID(value)
    except ValueError:
        return None
    return value if canonical.version == 4 and str(canonical) == value else None


def _metadata(value: dict) -> dict:
    safe = {}
    if turn_id := _turn_uuid(value.get("turn_id")):
        safe["turn_id"] = turn_id
    outcome = value.get("outcome")
    if isinstance(outcome, str) and outcome in _STAGE_OUTCOMES | _ROOT_OUTCOMES:
        safe["outcome"] = outcome
    return safe


def _trace_export_failed(_: Exception) -> None:
    logger.warning("chat_trace_export_failed")


class _TraceSession(requests.Session):
    def request(self, method, url, **kwargs):
        # The configured destination is the only host allowed to receive this key.
        return super().request(method, url, **{**kwargs, "allow_redirects": False})


def _drop_export_details(_: logging.LogRecord) -> bool:
    return not _EXPORTING_TRACE.get()


@lru_cache(maxsize=1)
def _client(endpoint: str, key: str) -> Client:
    session = _TraceSession()
    session.trust_env = False
    logging.getLogger("langsmith.client").addFilter(_drop_export_details)
    return Client(
        api_urls={endpoint: key},
        session=session,
        timeout_ms=1000,
        auto_batch_tracing=False,
        hide_inputs=True,
        hide_outputs=True,
        hide_metadata=_metadata,
        omit_traced_runtime_info=True,
        tracing_sampling_rate=1.0,
        tracing_mode="langsmith",
        tracing_error_callback=_trace_export_failed,
        info={"batch_ingest_config": {"use_multipart_endpoint": False}},
    )


@lru_cache(maxsize=1)
def _settings() -> LangSmithSettings:
    return LangSmithSettings()


def _export(client: Client, runs: list[dict]) -> None:
    token = _EXPORTING_TRACE.set(True)
    try:
        client.batch_ingest_runs(create=runs)
    except Exception:
        logger.warning("chat_trace_export_failed")
    finally:
        _EXPORTING_TRACE.reset(token)
        _EXPORT_CAPACITY.release()


def _stamp() -> tuple[datetime, UUID, str]:
    time = datetime.now(UTC)
    run_id = uuid4()
    return time, run_id, f"{time:%Y%m%dT%H%M%S%fZ}{run_id}"


@dataclass
class TraceCapture:
    """Collects only explicitly named spans and sends their completed tree as one batch."""

    client: Client
    project: str
    turn_id: str
    _root: dict = field(init=False)
    _spans: dict[str, dict] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        started, run_id, order = _stamp()
        self._root = {
            "id": run_id,
            "trace_id": run_id,
            "dotted_order": order,
            "session_name": self.project,
            "name": "chat_workflow",
            "run_type": "chain",
            "start_time": started,
            "inputs": {},
            "outputs": {},
        }

    @classmethod
    def sample(
        cls, turn_id: str, settings: LangSmithSettings | None = None
    ) -> "TraceCapture | None":
        try:
            settings = settings if settings is not None else _settings()
            if (
                not settings.wp2_langsmith_enabled
                or not _turn_uuid(turn_id)
                or random() >= settings.wp2_langsmith_sample_rate
            ):
                return None
            key = settings.langsmith_api_key.get_secret_value()
            project = settings.langsmith_project
            endpoint = settings.langsmith_endpoint
            url = urlsplit(endpoint)
            if (
                not re.fullmatch(r"lsv2_(?:pt|sk)_[A-Za-z0-9_-]+", key)
                or not re.fullmatch(r"[A-Za-z0-9_. -]{1,80}", project)
                or not project.strip()
                or url.scheme != "https"
                or not url.hostname
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
                or any(c.isspace() for c in endpoint)
            ):
                logger.warning("chat_trace_setup_failed")
                return None
            # Validate the port before allowing the SDK to start an upload.
            _ = url.port
            return cls(_client(endpoint, key), project, turn_id)
        except Exception:
            logger.warning("chat_trace_setup_failed")
            return None

    def start(
        self, key: str, kind: str, name: str, parents: Sequence[str] = ()
    ) -> None:
        if key in self._spans or len(self._spans) >= 96:
            return
        names = {"agent": AGENTS, "tool": TOOLS, "model": {"chat_model"}}
        if name not in names.get(kind, ()):
            return
        parent = next(
            (
                self._spans[parent]
                for parent in reversed(parents)
                if parent in self._spans
            ),
            self._root,
        )
        started, run_id, order = _stamp()
        self._spans[key] = {
            "id": run_id,
            "trace_id": self._root["id"],
            "parent_run_id": parent["id"],
            "dotted_order": f"{parent['dotted_order']}.{order}",
            "session_name": self.project,
            "name": name,
            "run_type": {"agent": "chain", "model": "llm", "tool": "tool"}[kind],
            "start_time": started,
            "inputs": {},
            "outputs": {},
        }

    def close(self, key: str, outcome: str) -> None:
        run = self._spans.get(key)
        if run is not None and "end_time" not in run:
            outcome = outcome if outcome in _STAGE_OUTCOMES else "incomplete"
            run.update(
                end_time=datetime.now(UTC), extra={"metadata": {"outcome": outcome}}
            )
            if outcome != "completed":
                run["error"] = outcome

    def finish(self, outcome: str, unfinished: str = "incomplete") -> Future | None:
        if not _EXPORT_CAPACITY.acquire(blocking=False):
            logger.warning("chat_trace_export_dropped", reason="queue_full")
            return None
        try:
            for key in self._spans:
                self.close(key, unfinished)
            outcome = outcome if outcome in _ROOT_OUTCOMES else "error"
            self._root.update(
                end_time=datetime.now(UTC),
                extra={"metadata": {"turn_id": self.turn_id, "outcome": outcome}},
            )
            if outcome in {"error", "interrupted", "incomplete", "cancelled"}:
                self._root["error"] = outcome
            future = _EXPORT_WORKER.submit(
                _export, self.client, [self._root, *self._spans.values()]
            )
        except Exception:
            _EXPORT_CAPACITY.release()
            logger.warning("chat_trace_export_failed")
            return None
        logger.info(
            "chat_trace_sampled", turn_id=self.turn_id, trace_id=str(self._root["id"])
        )
        return future
