"""Evaluation-only observers for results returned by existing retrieval operations."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from math import isfinite
from uuid import uuid4

from llama_index.core.callbacks import CallbackManager, CBEventType, EventPayload
from llama_index.core.callbacks.base_handler import BaseCallbackHandler
from llama_index.core.graph_stores.types import TRIPLET_SOURCE_KEY, VECTOR_SOURCE_KEY
from llama_index.core.vector_stores.simple import SimpleVectorStore

from backend.workflows.presentation import stored_string

_review = ContextVar("retrieval_diagnostic_review", default=None)
_tool = ContextVar("retrieval_diagnostic_tool", default=None)
_query = ContextVar("retrieval_diagnostic_query", default=None)
_prepare = ContextVar("prepare_retrieval_diagnostics", default=False)
_RETRIEVAL_TOOLS = {"search_knowledge_base", "get_subgraphs_to_visualize"}


@contextmanager
def _bind(variable, value):
    token = variable.set(value)
    try:
        yield
    finally:
        variable.reset(token)


def capture_retrieval_review(sink):
    return _bind(_review, sink)


def prepare_retrieval_diagnostics(enabled):
    return _bind(_prepare, enabled)


@contextmanager
def retrieval_tool(name):
    if _review.get() is None or name not in _RETRIEVAL_TOOLS:
        yield None
        return
    invocation = uuid4()
    with _bind(_tool, (name, str(invocation))):
        yield {"run_id": invocation}


@contextmanager
def retrieval_query(ordinal, query):
    if _tool.get() is None:
        yield
        return
    with _bind(_query, ordinal):
        if query is not None:
            observe_retrieval("query", lambda: {"text": query})
        yield


def observe_retrieval(stage, project, *, ordinal=None):
    sink, tool = _review.get(), _tool.get()
    if sink is None or tool is None:
        return
    identity = {
        "tool": tool[0],
        "invocation": tool[1],
        "query_ordinal": ordinal if ordinal is not None else _query.get(),
        "stage": stage,
    }
    try:
        sink(identity, project())
    except Exception:
        # Review failures must stay outside the tool result and retry path.
        try:
            sink(identity, None)
        except Exception:
            pass


def node_id(node):
    return getattr(node, "id", None) or getattr(node, "node_id", None)


def _number(value):
    return float(value) if value is not None and isfinite(value) else None


def _available(value):
    return (
        {"availability": "unavailable"}
        if value is None
        else {"availability": "captured", "value": value}
    )


def vector_response(result, *, component, backend, requested_type=None, store=None):
    def project():
        nodes = getattr(result, "nodes", None)
        ids = getattr(result, "ids", None)
        similarities = getattr(result, "similarities", None)
        if ids is None and nodes is None:
            return {
                "availability": "unavailable",
                "backend": backend,
                "component": component,
            }
        hits = []
        loaded_metadata = (
            store.data.metadata_dict or {}
            if isinstance(store, SimpleVectorStore)
            else {}
        )
        size = len(ids) if ids is not None else len(nodes)
        for index in range(size):
            node = nodes[index] if nodes is not None and index < len(nodes) else None
            identifier = ids[index] if ids is not None else node_id(node)
            metadata = getattr(node, "metadata", {}) or {}
            stored_metadata = loaded_metadata.get(identifier) or {}
            graph_id = stored_string(metadata.get(VECTOR_SOURCE_KEY)) or stored_string(
                stored_metadata.get(VECTOR_SOURCE_KEY)
            )
            hits.append(
                {
                    "id": identifier,
                    "original_rank": index + 1,
                    "raw_similarity": _available(
                        _number(similarities[index])
                        if similarities is not None and index < len(similarities)
                        else None
                    ),
                    "record_type": _available(
                        stored_string(metadata.get("docstore_node_kind"))
                        or stored_string(stored_metadata.get("docstore_node_kind"))
                        or getattr(node, "label", None)
                    ),
                    "text_locator": _available(
                        {"id": graph_id or identifier, "store": "graph_or_docstore"}
                        if graph_id or identifier
                        else None
                    ),
                    "parent_chunk_id": stored_string(metadata.get("parent_chunk_id"))
                    or stored_string(stored_metadata.get("parent_chunk_id")),
                }
            )
        return {
            "availability": "captured",
            "backend": backend,
            "component": component,
            "requested_type": requested_type,
            "count": size,
            "hits": hits,
        }

    observe_retrieval("vector_response", project)


def graph_resolution(requested, returned, *, component, origin="store"):
    def project():
        if not isinstance(returned, (list, tuple)):
            return {"availability": "unavailable", "component": component}
        resolved = [node_id(node) for node in returned]
        return {
            "component": component,
            "origin": origin,
            "requested_ids": requested,
            "resolved_ids": resolved,
            "missing_ids": [key for key in requested if key not in resolved],
            "resolved_types": {
                node_id(node): getattr(node, "label", None) for node in returned
            },
        }

    observe_retrieval("graph_resolution", project)


def graph_edges(seeds, returned, *, component, operation):
    def project():
        if not isinstance(returned, (list, tuple)):
            return {
                "availability": "unavailable",
                "component": component,
                "operation": operation,
            }
        seed_ids = [seed if isinstance(seed, str) else node_id(seed) for seed in seeds]
        edges = []
        for subject, relation, target in returned:
            head, tail = node_id(subject), node_id(target)
            props = getattr(relation, "properties", {}) or {}
            head_props = getattr(subject, "properties", {}) or {}
            tail_props = getattr(target, "properties", {}) or {}
            edges.append(
                {
                    "head": head,
                    "tail": tail,
                    "predicate": getattr(relation, "label", None),
                    "relation_id": stored_string(props.get("postprocess_relation_id"))
                    or stored_string(props.get("relation_id")),
                    "source_chunk_ids": props.get("evidence_chunk_ids")
                    or props.get("source_chunk_ids"),
                    "head_source_chunk_id": head_props.get(TRIPLET_SOURCE_KEY),
                    "tail_source_chunk_id": tail_props.get(TRIPLET_SOURCE_KEY),
                    "source_spans": props.get("evidence_spans")
                    or props.get("source_spans"),
                    "derived_seed_endpoint_ids": [
                        key for key in seed_ids if key in (head, tail)
                    ],
                }
            )
        return {
            "component": component,
            "operation": operation,
            "seed_ids": seed_ids,
            "edges": edges,
            "per_seed_traversal": "unavailable",
        }

    observe_retrieval("graph_edges", project)


def ranked_nodes(nodes):
    return [
        {
            "id": node_id(node),
            "expanded_score": _number(getattr(node, "score", None)),
            "rank": rank,
            "source_chunk_id": getattr(getattr(node, "node", node), "ref_doc_id", None),
            "text_sha256": (
                sha256(text.encode()).hexdigest()
                if isinstance(text := getattr(node, "text", None), str)
                else None
            ),
        }
        for rank, node in enumerate(nodes, 1)
    ]


class _RetrieveResults(BaseCallbackHandler):
    def __init__(self, stage):
        super().__init__(event_starts_to_ignore=[], event_ends_to_ignore=[])
        self.stage = stage

    def on_event_end(self, event_type, payload=None, **kwargs):
        if (
            event_type == CBEventType.RETRIEVE
            and payload
            and EventPayload.NODES in payload
        ):
            observe_retrieval(
                self.stage, lambda: ranked_nodes(payload[EventPayload.NODES])
            )

    def on_event_start(self, event_type, payload=None, event_id="", **kwargs):
        return event_id

    def start_trace(self, trace_id=None):
        pass

    def end_trace(self, trace_id=None, trace_map=None):
        pass


class _LegacyStore:
    """Delegate store operations once and inspect their response without traversing it."""

    def __init__(self, store, methods):
        self._store = store
        self._methods = methods

    def __getattr__(self, name):
        method = getattr(self._store, name)
        if name not in self._methods:
            return method

        def observe(args, kwargs, result):
            if _tool.get() is None:
                return
            if name in {"query", "aquery"}:
                vector_response(
                    result,
                    component="legacy",
                    backend=type(self._store).__name__,
                    store=self._store,
                )
            elif name in {"get", "aget"} and kwargs.get("ids") is not None:
                graph_resolution(kwargs["ids"], result, component="legacy")
            elif name in {"get_rel_map", "aget_rel_map"}:
                graph_edges(
                    args[0],
                    result,
                    component="legacy",
                    operation="relation_map",
                )

        if name.startswith("a"):

            @wraps(method)
            async def async_observed(*args, **kwargs):
                result = await method(*args, **kwargs)
                observe(args, kwargs, result)
                return result

            return async_observed

        @wraps(method)
        def observed(*args, **kwargs):
            result = method(*args, **kwargs)
            observe(args, kwargs, result)
            return result

        return observed


def observe_legacy_retriever(retriever, vector_context):
    """Install observers on the evaluation-owned retrievers at construction."""
    if not _prepare.get():
        return
    for owner, stage in (
        (vector_context, "legacy_before_deduplication"),
        (retriever, "legacy_after_deduplication"),
    ):
        owner._check_callback_manager()
        owner.callback_manager = CallbackManager([*owner.callback_manager.handlers])
        owner.callback_manager.add_handler(_RetrieveResults(stage))
    if vector_context._vector_store is not None:
        vector_context._vector_store = _LegacyStore(
            vector_context._vector_store, {"query", "aquery"}
        )
    vector_context._graph_store = _LegacyStore(
        vector_context._graph_store, {"get", "aget", "get_rel_map", "aget_rel_map"}
    )
