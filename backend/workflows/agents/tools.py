import asyncio
import json
import random
import re
from hashlib import sha256
from typing import Annotated, Any, Literal
from uuid import uuid4

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.configs.chat_limits import ChatLimitsSettings
from backend.configs.constants import (
    MIN_RELEVANCE_SCORE,
    RETRIEVAL_BELOW_THRESHOLD,
    RETRIEVAL_NO_RESULTS,
    RETRIEVAL_TOPIC_MISMATCH,
    WORKFLOW_LOGGING,
)
from backend.utils.chat_errors import (
    KnowledgeBaseUnavailable,
    UserFacingChatError,
    WebSearchCapacity,
    WebSearchUnavailable,
)
from backend.utils.chat_limits import (
    CONTEXT_TRUNCATION_MARKER,
    ChatLimitService,
    get_chat_limit_service,
    get_current_chat_turn,
    is_transient_provider_error,
    provider_status_code,
    truncate_text,
)
from backend.utils.chat_observations import ProviderAttempt
from backend.utils.evaluation_transfer import redact
from backend.utils.helpers import get_logger
from backend.workflows.agents.retrieval_access import RetrievalStoreAccess
from backend.workflows.agents.retrieval_diagnostics import (
    observe_retrieval,
    ranked_nodes,
    retrieval_query,
)
from backend.workflows.agents.retrieval_evidence import (
    EvidenceSpan,
    QueryEvidenceResult,
    RelationEvidence,
    admitted_evidence,
    evidence_from_retrieved_node,
    format_search_results,
    format_visualization_results,
    graph_sources,
)
from backend.workflows.presentation import (
    GraphEdge,
    GraphNode,
    GraphPayload,
    GraphToolResult,
    graph_title,
    note_source_id,
    stored_string,
)

logger = get_logger(WORKFLOW_LOGGING)


class QueryListInput(BaseModel):
    """Validated query-list arguments shared by knowledge retrieval tools."""

    queries: list[str] = Field(
        min_length=1,
        max_length=3,
        description=(
            "A native JSON array containing 1 to 3 distinct semantic search queries. "
            "Do not encode the array as a string."
        ),
    )

    @field_validator("queries", mode="before")
    @classmethod
    def normalize_stringified_queries(cls, value: Any) -> Any:
        """Recovers common stringified-list tool calls while preserving array schema."""
        if not isinstance(value, str):
            return value

        raw_value = value.strip()
        if not raw_value:
            return []

        if raw_value.startswith("[") and raw_value.endswith("]"):
            try:
                decoded = json.loads(raw_value)
            except json.JSONDecodeError:
                inner = raw_value[1:-1].strip()
                if not inner:
                    return []
                if "," in inner:
                    return [
                        part.strip().strip("'\"")
                        for part in inner.split(",")
                        if part.strip().strip("'\"")
                    ]
                return [inner.strip("'\"")]
            else:
                return decoded

        return [raw_value]

    @field_validator("queries")
    @classmethod
    def normalize_query_text(cls, queries: list[str]) -> list[str]:
        normalized = list(
            dict.fromkeys(query.strip() for query in queries if query.strip())
        )
        if not normalized:
            raise ValueError("at least one non-empty query is required")
        if any(len(query) > 256 for query in normalized):
            raise ValueError("each query must contain at most 256 characters")
        return normalized


TopicAliasGroup = Annotated[list[str], Field(min_length=1, max_length=3)]


class KnowledgeSearchInput(QueryListInput):
    """Knowledge-search arguments with deterministic named-topic requirements."""

    topic_policy: Literal["named", "broad"] = Field(
        description="Use named for required topic aliases, or broad for an in-scope broad search."
    )

    required_topics: list[TopicAliasGroup] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "Up to three required topic groups. At least one alias in every group "
            "must occur in retrieved evidence."
        ),
    )

    @field_validator("required_topics")
    @classmethod
    def normalize_required_topics(
        cls, required_topics: list[list[str]]
    ) -> list[list[str]]:
        normalized_groups: list[list[str]] = []
        for group in required_topics:
            if len(group) > 3:
                raise ValueError(
                    "each required topic group may contain at most 3 aliases"
                )

            normalized_aliases: list[str] = []
            seen_aliases: set[str] = set()
            for alias in group:
                alias = " ".join(alias.strip().split())
                if not alias:
                    continue
                if len(alias) > 80:
                    raise ValueError(
                        "each required topic alias must contain at most 80 characters"
                    )
                dedupe_key = alias.casefold()
                if dedupe_key not in seen_aliases:
                    seen_aliases.add(dedupe_key)
                    normalized_aliases.append(alias)

            if not normalized_aliases:
                raise ValueError("required topic groups must contain a non-empty alias")
            normalized_groups.append(normalized_aliases)

        return normalized_groups

    @model_validator(mode="after")
    def validate_topic_policy(self):
        if self.topic_policy == "named" and not self.required_topics:
            raise ValueError("named searches require topic aliases")
        if self.topic_policy == "broad" and self.required_topics:
            raise ValueError("broad searches must not specify topic aliases")
        return self


def _topic_tokens(text: str) -> list[str]:
    """Normalizes punctuation and case while retaining exact token boundaries."""
    return re.findall(r"[^\W_]+", text.casefold())


def _contains_token_sequence(tokens: list[str], alias_tokens: list[str]) -> bool:
    if not alias_tokens or len(alias_tokens) > len(tokens):
        return False
    width = len(alias_tokens)
    return any(
        tokens[index : index + width] == alias_tokens
        for index in range(len(tokens) - width + 1)
    )


def retrieval_covers_required_topics(
    formatted_result: str, required_topics: list[list[str]]
) -> bool:
    """Checks that formatted evidence covers every required topic group."""
    if not required_topics:
        return True

    evidence_lines = []
    for line in formatted_result.splitlines():
        stripped = line.strip()
        if stripped.startswith("QUERY:") or stripped == "RETRIEVER RESULTS:":
            continue
        evidence_lines.append(line)

    evidence_tokens = _topic_tokens("\n".join(evidence_lines))
    return all(
        any(
            _contains_token_sequence(evidence_tokens, _topic_tokens(alias))
            for alias in group
        )
        for group in required_topics
    )


class WebResearchInput(BaseModel):
    """Validated arguments for one Tavily search."""

    topic: str = Field(min_length=1, max_length=256)

    @field_validator("topic")
    @classmethod
    def normalize_topic(cls, topic: str) -> str:
        """Rejects whitespace-only topics and searches the normalized value."""
        topic = topic.strip()
        if not topic:
            raise ValueError("a non-empty research topic is required")
        return topic


def search_knowledge_base(
    retriever: Any = None,
    reranker: Any = None,
    analyst_pipeline: Any = None,
    max_context_chars: int | None = None,
):
    context_limit = (
        max_context_chars or ChatLimitsSettings().retrieval_context_max_chars
    )

    def result_with_evidence(text: str, spans: list[EvidenceSpan]):
        text = redact(text)
        context = truncate_text(text, context_limit)
        limit = (
            len(context)
            if context == text
            else len(context.removesuffix(CONTEXT_TRUNCATION_MARKER))
        )
        evidence = admitted_evidence(text, spans, limit).model_dump(mode="json")
        observe_retrieval(
            "context_cap",
            lambda: {
                "before_chars": len(text),
                "retained_prefix_chars": limit,
                "final_chars": len(context),
                "final_context_sha256": sha256(context.encode()).hexdigest(),
                "source_ids": [source["source_id"] for source in evidence["sources"]],
                "spans": [
                    {
                        "start": span.start,
                        "end": span.end,
                        "retained_chars": max(0, min(span.end, limit) - span.start),
                        "kind": "source" if span.source else "relation",
                        "source_ids": [
                            source.source_id
                            for source in (
                                (span.source,) if span.source else span.related_sources
                            )
                        ],
                    }
                    for span in spans
                ],
            },
        )
        return context, evidence

    def topic_mismatch(text, required_topics):
        mismatch = (
            text != RETRIEVAL_NO_RESULTS
            and not retrieval_covers_required_topics(text, required_topics)
        )
        observe_retrieval(
            "topic_check",
            lambda: {
                "required_topics": required_topics,
                "outcome": "no_results"
                if text == RETRIEVAL_NO_RESULTS
                else "mismatch"
                if mismatch
                else "passed",
            },
        )
        return mismatch

    @tool(
        "search_knowledge_base",
        args_schema=KnowledgeSearchInput,
        response_format="content_and_artifact",
    )
    def _search_knowledge_base(
        queries: list[str],
        topic_policy: str,
        required_topics: list[list[str]] | None = None,
    ):
        """Searches the knowledge base using advanced graph and vector retrieval.

        This tool performs semantic search across the entire knowledge base, combining vector similarity search with graph traversal to find relevant information. It retrieves facts, concepts, relationships, and text snippets from stored documents.

        Use this as the primary search method for:
        - Finding definitions, explanations, and detailed concepts
        - Retrieving relationships between topics and entities
        - Accessing stored knowledge from the documents
        - Getting contextual information about specific subjects

        Search results include:
        - Relations: Graph connections between concepts (e.g., "Topic A -> RELATES_TO -> Topic B")
        - Sources: Text snippets from documents with relevance scores
        - Source paths: Hierarchical paths showing document structure

        Args:
            queries: Search queries for relevant knowledge-base information.
            required_topics: Optional alias groups that must all be covered by the
                formatted evidence before it can be used for generation.

        Returns:
            Formatted search results, or a deterministic inadequacy sentinel when
            results are empty, below threshold, or miss a required topic.

        Example output:
            [RELATION] Classical Computer Vision -> FOCUSES_ON -> Handcrafted features (Score: 0.85)
            [SOURCE] Classical computer vision relied on manually engineered features...
            [SOURCE PATH] CV History > Classical Era > Feature Extraction
        """
        required_topics = required_topics or []
        spans: list[EvidenceSpan] = []
        if analyst_pipeline is not None:
            observe_retrieval(
                "route",
                lambda: {
                    "route": "optimized_analyst",
                    "candidate_and_rendering_decisions": "unavailable",
                },
            )
            try:
                result = analyst_pipeline.search(queries, spans=spans)
            except UserFacingChatError:
                raise
            except Exception as exc:
                logger.error(
                    "Optimized knowledge retrieval failed",
                    error_type=type(exc).__name__,
                )
                raise KnowledgeBaseUnavailable() from exc
            if topic_mismatch(result, required_topics):
                return RETRIEVAL_TOPIC_MISMATCH, None
            return result_with_evidence(result, spans)

        if retriever is None:
            observe_retrieval("route", lambda: {"availability": "unavailable"})
            return RETRIEVAL_NO_RESULTS, None

        observe_retrieval("route", lambda: {"route": "legacy_analyst"})
        query_results: list[QueryEvidenceResult] = []
        saw_raw_nodes = False
        saw_threshold_qualified_node = False

        for ordinal, query in enumerate(queries, 1):
            try:
                with retrieval_query(ordinal, query):
                    nodes = retriever.retrieve(query)
            except UserFacingChatError:
                raise
            except Exception as exc:
                logger.error(
                    "Knowledge retrieval failed",
                    error_type=type(exc).__name__,
                )
                raise KnowledgeBaseUnavailable() from exc
            observe_retrieval(
                "legacy_before_cutoff",
                lambda nodes=nodes: ranked_nodes(nodes),
                ordinal=ordinal,
            )
            cutoff = "top_10"
            if reranker is not None:
                try:
                    nodes = reranker.postprocess_nodes(nodes, query_str=query)
                    cutoff = "rerank"
                except Exception:
                    logger.error("Rerank failed, using top 10 raw results.")
                    nodes = nodes[:10]
            else:
                nodes = nodes[:10]
            observe_retrieval(
                "legacy_after_cutoff",
                lambda cutoff=cutoff, nodes=nodes: {
                    "policy": cutoff,
                    "retained": ranked_nodes(nodes),
                },
                ordinal=ordinal,
            )

            saw_raw_nodes = saw_raw_nodes or bool(nodes)
            saw_threshold_qualified_node = saw_threshold_qualified_node or any(
                getattr(node, "score", None) is None
                or node.score >= MIN_RELEVANCE_SCORE
                for node in nodes
            )
            nodes = [
                n
                for n in nodes
                if getattr(n, "score", None) is None or n.score >= MIN_RELEVANCE_SCORE
            ]
            observe_retrieval(
                "legacy_score_filter",
                lambda nodes=nodes: {
                    "minimum_score": MIN_RELEVANCE_SCORE,
                    "missing_scores_retained": True,
                    "retained": ranked_nodes(nodes),
                },
                ordinal=ordinal,
            )

            evidence_items = []
            for rank, node_with_score in enumerate(nodes, start=1):
                with retrieval_query(ordinal, None):
                    parsed = evidence_from_retrieved_node(
                        node_with_score, query=query, rank=rank
                    )
                evidence_items.extend(parsed)
                observe_retrieval(
                    "legacy_parse_candidate",
                    lambda node_with_score=node_with_score, rank=rank, parsed=parsed: {
                        "candidate": ranked_nodes([node_with_score])[0]
                        | {"rank": rank},
                        "item_count": len(parsed),
                        "item_kinds": [item.kind for item in parsed],
                    },
                    ordinal=ordinal,
                )

            query_results.append(QueryEvidenceResult(query=query, items=evidence_items))

        formatted_result = format_search_results(query_results, spans=spans)
        if (
            formatted_result == RETRIEVAL_NO_RESULTS
            and saw_raw_nodes
            and not saw_threshold_qualified_node
        ):
            observe_retrieval("topic_check", lambda: {"outcome": "below_threshold"})
            return RETRIEVAL_BELOW_THRESHOLD, None
        if topic_mismatch(formatted_result, required_topics):
            return RETRIEVAL_TOPIC_MISMATCH, None
        return result_with_evidence(formatted_result, spans)

    return _search_knowledge_base


def deep_web_research(
    search_engine: Any,
    limit_service: ChatLimitService | None = None,
    settings: ChatLimitsSettings | None = None,
):
    limits = limit_service or get_chat_limit_service()
    chat_settings = settings or limits.settings

    @tool("deep_web_research", args_schema=WebResearchInput)
    async def _deep_web_research(topic: str):
        """Performs comprehensive web research on the given topic using advanced search capabilities.

        This tool conducts deep web research using advanced search to gather
        comprehensive, up-to-date information about any topic.

        Use this when:
        - The knowledge base has no relevant information
        - You need current events or recent developments
        - The topic requires real-time data or external sources
        - User asks for information beyond the stored knowledge

        Args:
            topic (str): The research topic or question to investigate

        Returns:
            str: Formatted search results with content snippets and source metadata for synthesis
        """
        topic = topic.strip()
        context = get_current_chat_turn()
        observation = ProviderAttempt(context, "tool", "tavily", "researcher")
        try:
            limits.begin_tavily_search(context)
        except Exception:
            observation.rejected()
            raise
        attempt_number = 0
        while True:
            attempt_number += 1
            try:
                await limits.reserve_tavily_attempt(context)
            except Exception:
                observation.rejected()
                raise
            try:
                with observation.dispatch(attempt_number):
                    response = await asyncio.to_thread(
                        search_engine.search,
                        query=topic,
                        search_depth="advanced",
                        max_results=chat_settings.tavily_max_results,
                        timeout=chat_settings.tavily_timeout_seconds,
                    )
                break
            except UserFacingChatError:
                raise
            except Exception as exc:
                should_retry = (
                    attempt_number == 1
                    and is_transient_provider_error(exc)
                    and limits.claim_retry(context)
                )
                if should_retry:
                    logger.warning(
                        "Retrying transient Tavily failure",
                        error_type=type(exc).__name__,
                    )
                    await asyncio.sleep(1.0 + random.uniform(0.0, 0.25))
                    continue

                status = provider_status_code(exc)
                logger.error(
                    "Tavily search failed",
                    error_type=type(exc).__name__,
                    status_code=status,
                )
                if status == 429:
                    raise WebSearchCapacity() from exc
                raise WebSearchUnavailable() from exc

        results = response.get("results", [])[: chat_settings.tavily_max_results]

        if not results:
            return f"No web search results found for topic: '{topic}'"

        formatted_output = [f"Web Search Results for: '{topic}'", "=" * 80, ""]

        for idx, result in enumerate(results, 1):
            content = str(result.get("content", "No content available"))[
                : chat_settings.tavily_result_max_chars
            ]
            title = result.get("title", "Unknown Title")
            url = result.get("url", "No URL")
            score = result.get("score", 0.0)

            formatted_output.extend(
                [
                    f"[Result {idx}] (Relevance: {score:.2f})",
                    f"Title: {title}",
                    f"URL: {url}",
                    f"Content: {content}",
                    "",
                ]
            )

        formatted_output.append(f"\nTotal sources found: {len(results)}")

        joined = "\n".join(formatted_output)
        joined = joined.encode("utf-8", "ignore").decode("utf-8")
        return truncate_text(joined, chat_settings.tavily_context_max_chars)

    return _deep_web_research


def get_subgraphs_to_visualize(
    retriever: Any = None,
    visualizer_pipeline: Any = None,
    *,
    structured: bool = False,
    graph_access: RetrievalStoreAccess | None = None,
):
    if structured and visualizer_pipeline is None and graph_access is None:
        raise ValueError("Structured graphs require access to the graph store")

    @tool("get_subgraphs_to_visualize", args_schema=QueryListInput)
    def _get_subgraphs_to_visualize(queries: list[str]):
        """Retrieves subgraphs for visualization based on multiple search queries.

        This tool extracts graph structures and nodes from the knowledge base to support visualization workflows. It processes multiple queries simultaneously to gather comprehensive subgraph data.

        Use this for:
        - Creating visual representations of knowledge graphs
        - Exploring connections between multiple topics

        The tool extracts:
        - Nodes: Individual text chunks or entities from the knowledge base
        - Triplets: Relationship structures in format (Node1 -> Relationship -> Node2)

        Args:
            queries (list[str]): A list of search queries to find relevant information and relationships in the knowledge base. Each query should target specific topics or concepts you want to visualize.

        Returns:
            A tuple containing:
                - List of unique node IDs found across all queries
                - List of unique relationship triplets (subject, predicate, object) for graph visualization

        Example:
            queries = ["machine learning", "neural networks", "deep learning"]
            Returns: (['node1', 'node2', ...], [('ML', 'USES', 'Neural Networks'), ...])
        """
        if visualizer_pipeline is not None:
            observe_retrieval(
                "route",
                lambda: {
                    "route": "optimized_visualizer",
                    "text_context_and_formatter": "unavailable",
                },
            )
            try:
                if structured:
                    return visualizer_pipeline.structured_graph(queries).model_dump(
                        mode="json"
                    )
                return visualizer_pipeline.visualize(queries)
            except UserFacingChatError:
                raise
            except Exception as exc:
                logger.error(
                    "Optimized graph visualization retrieval failed",
                    error_type=type(exc).__name__,
                )
                raise KnowledgeBaseUnavailable() from exc

        if retriever is None:
            if structured:
                return GraphToolResult(queries=queries, graph=None).model_dump(
                    mode="json"
                )
            return [], [], queries

        query_results: list[QueryEvidenceResult] = []

        for query in queries:
            try:
                retrieved_nodes = retriever.retrieve(query)
            except UserFacingChatError:
                raise
            except Exception as exc:
                logger.error(
                    "Graph visualization retrieval failed",
                    error_type=type(exc).__name__,
                )
                raise KnowledgeBaseUnavailable() from exc
            evidence_items = []

            for rank, node in enumerate(retrieved_nodes, start=1):
                evidence_items.extend(
                    evidence_from_retrieved_node(node, query=query, rank=rank)
                )

            query_results.append(QueryEvidenceResult(query=query, items=evidence_items))

        if graph_access is None:
            return format_visualization_results(query_results)

        labels = {}
        edges = {}
        for result in query_results:
            for evidence in result.items:
                if not isinstance(evidence, RelationEvidence):
                    if (
                        evidence.metadata.node_id
                        and not evidence.derived_from_relation_node
                    ):
                        labels.setdefault(
                            evidence.metadata.node_id, evidence.metadata.node_id
                        )
                    continue
                triplet = evidence.as_triplet()
                if triplet is None:
                    continue
                subject, predicate, obj = triplet
                source = evidence.subject_id or subject
                target = evidence.object_id or obj
                labels.setdefault(source, subject)
                labels.setdefault(target, obj)
                key = (source, predicate, target)
                if key not in edges:
                    edges[key] = GraphEdge.from_relationship(
                        *key, relation_id=evidence.relation_id, synthetic=False
                    )
                edge = edges[key]
                edge.relation_id = edge.relation_id or evidence.relation_id
                edge.evidence_source_ids = list(
                    dict.fromkeys(
                        [
                            *edge.evidence_source_ids,
                            *(
                                note_source_id(chunk)
                                for chunk in evidence.evidence_chunk_ids
                            ),
                        ]
                    )
                )

        graph = None
        if labels:
            stored_nodes = []
            if graph_access.graph_store is not None:
                try:
                    stored_nodes = list(graph_access.graph_store.get(ids=list(labels)))
                except Exception as exc:
                    logger.warning(
                        "Graph node details unavailable", error_type=type(exc).__name__
                    )
            by_id = {graph_access.node_id(node): node for node in stored_nodes}
            node_records = []
            for node_id, retrieved_label in labels.items():
                node = by_id.get(node_id)
                properties = getattr(node, "properties", {}) or {}
                text = next(
                    (
                        line.lstrip("#").strip()
                        for line in graph_access.node_text(node).splitlines()
                        if line.lstrip("#").strip()
                    ),
                    "",
                )
                node_records.append(
                    GraphNode(
                        id=node_id,
                        label=text or graph_access.node_label(node) or retrieved_label,
                        type=stored_string(getattr(node, "label", None)),
                        description=stored_string(properties.get("description")),
                        source_ids=[
                            note_source_id(chunk)
                            for chunk in graph_access.node_source_chunk_ids(node)
                        ],
                    )
                )
            graph = GraphPayload(
                artifact_id=str(uuid4()),
                title=graph_title(queries),
                nodes=node_records,
                sources=graph_sources(graph_access, node_records),
                edges=list(edges.values()),
            )
        return GraphToolResult(queries=queries, graph=graph).model_dump(mode="json")

    return _get_subgraphs_to_visualize
