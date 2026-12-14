from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from llama_index.core.schema import NodeWithScore, TextNode

from backend.configs.constants import (
    MAX_SOURCE_CHARS,
    MIN_RELEVANCE_SCORE,
    WORKFLOW_LOGGING,
)
from backend.configs.models import RerankerSettings
from backend.configs.search import KnowledgeGraphSearchSettings
from backend.data_processing.embedding_passages import clean_embedding_text
from backend.utils.evaluation_transfer import redact, redact_clipped
from backend.utils.helpers import get_logger
from backend.workflows.agents.analyst_passage_context import (
    MIN_PASSAGE_EXCERPT_CHARS,
    passage_excerpt,
)
from backend.workflows.agents.retrieval_access import (
    POSTPROCESSED_CHUNK_KIND,
    POSTPROCESSED_PASSAGE_KIND,
    RetrievalStoreAccess,
)
from backend.workflows.agents.retrieval_evidence import (
    EvidenceSpan,
    NormalizedMetadata,
    normalize_metadata,
    note_source,
)

logger = get_logger(WORKFLOW_LOGGING)


DENIED_ANALYST_RELATIONS = {"MENTIONS", "PARENT", "CHILD"}
TRUNCATED_LINE_SUFFIX = " ...[truncated]"


@dataclass
class SourceCandidate:
    node_id: str
    node: Any
    metadata: NormalizedMetadata
    text: str
    base_score: float
    score: float
    rank: int
    rank_score: float | None = None
    reranked: bool = False
    mentioned_concepts: list[Any] = field(default_factory=list)
    vector_node_id: str | None = None
    matched_text: str | None = None
    passage_char_start: int | None = None
    passage_char_end: int | None = None


@dataclass
class RelationCandidate:
    relation_id: str
    subject: str
    predicate: str
    object: str
    score: float
    rank: int
    rank_score: float | None = None
    reranked: bool = False
    confidence: float | None = None
    predicate_family: str | None = None
    relation_phrases: list[str] = field(default_factory=list)
    generality_score: float | None = None
    retrieval_usefulness: float | None = None
    evidence_chunk_ids: list[str] = field(default_factory=list)
    evidence_spans: list[str] = field(default_factory=list)
    concept_ids: tuple[str, ...] = ()


class SentenceTransformerReranker:
    """Small LlamaIndex-compatible adapter around sentence-transformers CrossEncoder."""

    def __init__(
        self,
        *,
        model_name: str,
        top_n: int,
        batch_size: int,
        device: str | None,
        local_files_only: bool,
        trust_remote_code: bool,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.top_n = top_n
        self.batch_size = batch_size
        self.model = CrossEncoder(
            model_name,
            device=device,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )

    def postprocess_nodes(
        self, nodes: list[NodeWithScore], query_str: str
    ) -> list[NodeWithScore]:
        if not nodes:
            return []

        pairs = [(query_str, node.node.get_content()) for node in nodes]
        raw_scores = self.model.predict(pairs, batch_size=self.batch_size)
        scored_nodes = [
            NodeWithScore(node=node.node, score=float(score))
            for node, score in zip(nodes, raw_scores, strict=False)
        ]
        scored_nodes.sort(key=lambda item: float(item.score or 0.0), reverse=True)
        return scored_nodes[: self.top_n]


class AnalystRetrievalPipeline:
    """Source-first, graph-enriched retrieval for the Analyst tool only."""

    def __init__(
        self,
        knowledge_graph_indexer: Any,
        settings: KnowledgeGraphSearchSettings | None = None,
        reranker_settings: Any | None = None,
        reranker: Any | None = None,
        *,
        source_only: bool = False,
    ) -> None:
        self.indexer = knowledge_graph_indexer
        self.source_only = source_only
        self.settings = settings or knowledge_graph_indexer.kg_search_settings
        self.reranker_settings = reranker_settings or RerankerSettings()
        self.access = RetrievalStoreAccess(
            knowledge_graph_indexer, include_graph=not source_only
        )
        self.embedder = self.access.embedder
        self.storage_context = self.access.storage_context
        self.vector_store = self.access.vector_store
        self.graph_store = self.access.graph_store
        self.reranker = (
            None
            if source_only
            else (
                reranker if reranker is not None else self._create_configured_reranker()
            )
        )
        self._reranker_failure_logged = False
        self._observation: dict[str, Any] | None = None

    def start_observation(self) -> None:
        """Start per-case counters without measuring initialization or health checks."""
        requested = (
            "disabled" if self.source_only else self.settings.analyst_reranker_mode
        )
        self._observation = {
            "embedding_operations": 0,
            "reranking_operations": 0,
            "reranking_failures": 0,
            "reranking_applied_ids": 0,
            "reranking_incomplete_operations": 0,
            "requested_reranker_mode": requested,
        }

    def finish_observation(self) -> dict[str, Any]:
        """Return per-case operation counts and the observed reranker disposition."""
        observation = self._observation
        self._observation = None
        if observation is None:
            raise RuntimeError("No retrieval observation is active")
        requested = observation["requested_reranker_mode"]
        if observation["reranking_failures"]:
            effective = "fallback"
        elif observation["reranking_incomplete_operations"]:
            effective = (
                "partial" if observation["reranking_applied_ids"] else "fallback"
            )
        elif requested == "disabled" and observation["reranking_operations"]:
            effective = "injected"
        elif requested == "disabled":
            effective = "disabled"
        elif self.reranker is None:
            effective = "fallback"
        elif not observation["reranking_operations"]:
            effective = "not_invoked"
        else:
            effective = requested
        return {**observation, "effective_reranker_mode": effective}

    def observe_context(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        """Count retained source bodies and relations from retrieved results.

        This evaluation-only observation runs after retrieval; it makes no
        embedding, vector, graph, or reranker calls.
        """
        remaining_chars = max(
            0, self.settings.analyst_context_max_chars - len("RETRIEVER RESULTS:\n\n")
        )
        included = [
            (index, result)
            for index, result in enumerate(results)
            if result["sources"] or result["relations"]
        ]
        counts_by_query = [0] * len(results)
        source_id_by_chunk: dict[str, str] = {}
        emitted_source_ids: set[str] = set()
        blocks = []
        relation_count = 0
        for index, (original_index, result) in enumerate(included):
            for source in result["sources"]:
                if source.node_id not in source_id_by_chunk:
                    source_id_by_chunk[source.node_id] = (
                        f"S{len(source_id_by_chunk) + 1}"
                    )
            remaining_results = max(1, len(included) - index)
            block_budget = max(0, remaining_chars // remaining_results)
            previously_emitted = len(emitted_source_ids)
            block = self._format_query_result(
                result["query"],
                result["sources"],
                result["relations"],
                block_budget,
                relation_sources=result.get("relation_sources"),
                source_id_by_chunk=source_id_by_chunk,
                emitted_source_ids=emitted_source_ids,
            )
            if block:
                sources = len(emitted_source_ids) - previously_emitted
                relations = sum(
                    line.startswith("[RELATION] ") for line in block.splitlines()
                )
                relation_count += relations
                counts_by_query[original_index] = sources + relations
                blocks.append(block)
                remaining_chars -= len(block) + 2
            if remaining_chars <= 0:
                break
        context = (
            "RETRIEVER RESULTS:\n\n" + "\n\n".join(blocks)
            if blocks
            else "No relevant information found."
        )
        source_count = len(emitted_source_ids)
        return {
            "context_count": source_count + relation_count,
            "context_source_count": source_count,
            "context_relation_count": relation_count,
            "context_counts_by_query": counts_by_query,
            "context_characters": len(context),
        }

    @property
    def health_report(self):
        return self.access.health_report

    def search(
        self, queries: list[str], *, spans: list[EvidenceSpan] | None = None
    ) -> str:
        formatted_blocks: list[str] = []
        block_start = len("RETRIEVER RESULTS:\n\n")
        remaining_chars = max(
            0, self.settings.analyst_context_max_chars - len("RETRIEVER RESULTS:\n\n")
        )
        results = [self._search_one(query) for query in queries]
        results = [
            result for result in results if result["sources"] or result["relations"]
        ]
        source_id_by_chunk: dict[str, str] = {}
        emitted_source_ids: set[str] = set()

        for idx, result in enumerate(results):
            for source in result["sources"]:
                if source.node_id not in source_id_by_chunk:
                    source_id_by_chunk[source.node_id] = (
                        f"S{len(source_id_by_chunk) + 1}"
                    )
            remaining_results = max(1, len(results) - idx)
            block_budget = max(0, remaining_chars // remaining_results)
            block_spans: list[EvidenceSpan] | None = [] if spans is not None else None
            block = self._format_query_result(
                result["query"],
                result["sources"],
                result["relations"],
                block_budget,
                relation_sources=result.get("relation_sources"),
                source_id_by_chunk=source_id_by_chunk,
                emitted_source_ids=emitted_source_ids,
                spans=block_spans,
            )
            if block:
                if spans is not None and block_spans:
                    for span in block_spans:
                        span.start += block_start
                        span.end += block_start
                    spans.extend(block_spans)
                formatted_blocks.append(block)
                block_start += len(block) + 2
                remaining_chars -= len(block) + 2
            if remaining_chars <= 0:
                break

        if not formatted_blocks:
            return "No relevant information found."

        return "RETRIEVER RESULTS:\n\n" + "\n\n".join(formatted_blocks)

    def _search_one(self, query: str) -> dict[str, Any]:
        source_candidates = self._retrieve_source_candidates(query)
        candidate_count = len(source_candidates)
        source_candidates = self._dedupe_sources(source_candidates)
        if self.source_only:
            final_sources = self._select_final_sources(
                self._sort_sources(source_candidates)
            )
            return {
                "query": query,
                "sources": final_sources,
                "relations": [],
                "relation_sources": [],
                "diagnostics": {
                    "candidate_count": candidate_count,
                    "final_count": len(final_sources),
                    "relation_count": 0,
                    "source_only": True,
                },
            }
        source_candidates = self._rerank_sources(query, source_candidates)
        self._attach_mentioned_concepts(source_candidates)
        if self.reranker is None:
            source_candidates = self._rescore_sources_with_graph_support(
                query, source_candidates
            )
        source_candidates = self._sort_sources(source_candidates)

        final_sources = self._select_final_sources(source_candidates)
        relation_sources = self._select_relation_seed_sources(
            final_sources, source_candidates
        )
        relation_candidates = self._expand_semantic_relations(
            query,
            relation_sources,
            displayed_source_ids={source.node_id for source in final_sources},
        )
        relation_candidates = self._dedupe_relations(relation_candidates)
        relation_candidates = self._rerank_relations(
            query, relation_sources, relation_candidates
        )
        final_relations = self._select_final_relations(relation_candidates)

        return {
            "query": query,
            "sources": final_sources,
            "relations": final_relations,
            "relation_sources": relation_sources,
            "diagnostics": {
                "candidate_count": candidate_count,
                "final_count": len(final_sources),
                "relation_count": len(final_relations),
                "source_only": False,
            },
        }

    def _retrieve_source_candidates(self, query: str) -> list[SourceCandidate]:
        if self.vector_store is None:
            self.health_report.record(
                "missing_vector_store",
                "Analyst retrieval has no vector store; returning no source candidates.",
                component="analyst",
            )
            logger.warning(
                "Analyst retrieval has no vector store; returning no source candidates."
            )
            return []

        if self._observation is not None:
            self._observation["embedding_operations"] += 1
        query_embedding = self.embedder.get_query_embedding(query)
        query_result = self._query_vector_store(
            query_embedding, node_kind=POSTPROCESSED_PASSAGE_KIND
        )
        if not query_result.ids:
            query_result = self._query_vector_store(
                query_embedding, node_kind=POSTPROCESSED_CHUNK_KIND
            )
        if not query_result.ids:
            query_result = self._query_vector_store(query_embedding, node_kind=None)

        ids = list(query_result.ids or [])
        similarities = list(query_result.similarities or [0.0] * len(ids))
        candidates: list[SourceCandidate] = []

        for rank, (node_id, similarity) in enumerate(
            zip(ids, similarities, strict=False), start=1
        ):
            resolved = self._resolve_source_hit(node_id)
            if resolved is None:
                continue
            parent_id, node, metadata, text, matched_text, (start, end) = resolved

            base_score = self._clip_score(similarity)
            score = self._score_source(
                query, matched_text or text, metadata, base_score
            )
            if score < MIN_RELEVANCE_SCORE:
                continue

            candidates.append(
                SourceCandidate(
                    node_id=parent_id,
                    node=node,
                    metadata=metadata,
                    text=text,
                    base_score=base_score,
                    score=score,
                    rank=rank,
                    rank_score=score,
                    vector_node_id=node_id,
                    matched_text=matched_text,
                    passage_char_start=start,
                    passage_char_end=end,
                )
            )

        return candidates

    def _query_vector_store(
        self, query_embedding: list[float], *, node_kind: str | None
    ) -> Any:
        return self.access.query_vector(
            query_embedding,
            top_k=self.settings.analyst_source_candidate_k,
            node_kind=node_kind,
            component="analyst",
            fallback_message="Analyst vector query with metadata filters failed; retrying unfiltered.",
        )

    def _rerank_sources(
        self, query: str, candidates: list[SourceCandidate]
    ) -> list[SourceCandidate]:
        if not candidates or self.reranker is None:
            return candidates

        ordered_candidates = self._sort_sources(candidates)
        rerank_limit = max(0, self.settings.analyst_source_rerank_candidate_k)
        rerank_candidates = ordered_candidates[:rerank_limit]
        if not rerank_candidates:
            return ordered_candidates

        candidate_by_id = {
            candidate.node_id: candidate for candidate in ordered_candidates
        }
        nodes = [
            NodeWithScore(
                node=TextNode(
                    id_=candidate.node_id,
                    text=self._rerank_text(candidate, query=query),
                ),
                score=candidate.score,
            )
            for candidate in rerank_candidates
        ]

        if self._observation is not None:
            self._observation["reranking_operations"] += 1
        try:
            reranked_nodes = self.reranker.postprocess_nodes(nodes, query_str=query)
        except Exception:
            if self._observation is not None:
                self._observation["reranking_failures"] += 1
            self._log_reranker_failure()
            return candidates

        reranked_ids: list[str] = []
        for reranked in reranked_nodes:
            node_id = self._node_id(reranked.node)
            candidate = candidate_by_id.get(node_id)
            if candidate is None:
                continue
            candidate.rank_score = self._raw_reranker_score(reranked.score)
            candidate.reranked = True
            reranked_ids.append(candidate.node_id)

        if self._observation is not None:
            submitted = {candidate.node_id for candidate in rerank_candidates}
            applied = set(reranked_ids) & submitted
            self._observation["reranking_applied_ids"] += len(applied)
            self._observation["reranking_incomplete_operations"] += int(
                not submitted.issubset(applied)
            )

        ordered = self._sort_sources(
            [
                candidate_by_id[node_id]
                for node_id in reranked_ids
                if node_id in candidate_by_id
            ],
        )
        reranked_id_set = set(reranked_ids)
        ordered.extend(
            candidate
            for candidate in ordered_candidates
            if candidate.node_id not in reranked_id_set
        )
        return ordered

    def _attach_mentioned_concepts(self, candidates: list[SourceCandidate]) -> None:
        if self.graph_store is None:
            self.health_report.record(
                "missing_graph_store",
                "Analyst retrieval has no graph store; skipping concept attachment.",
                component="analyst",
            )
            return
        if not candidates:
            return

        candidate_by_id = {candidate.node_id: candidate for candidate in candidates}
        for source_node, relation, target_node in self._get_triplets(
            ids=list(candidate_by_id), relation_names=["MENTIONS"]
        ):
            if self._relation_label(relation) != "MENTIONS":
                continue
            source_id = getattr(source_node, "id", None)
            candidate = candidate_by_id.get(source_id)
            if candidate is not None:
                candidate.mentioned_concepts.append(target_node)

    def _rescore_sources_with_graph_support(
        self,
        query: str,
        candidates: list[SourceCandidate],
    ) -> list[SourceCandidate]:
        query_terms = self._query_terms(query)
        for candidate in candidates:
            concept_labels = [
                self._node_label(concept) for concept in candidate.mentioned_concepts
            ]
            if any(
                self._has_term_overlap(query_terms, label) for label in concept_labels
            ):
                candidate.score = self._clip_score(candidate.score + 0.05)
            if (
                concept_labels
                and self._semantic_relation_count(candidate.mentioned_concepts) > 0
            ):
                candidate.score = self._clip_score(candidate.score + 0.03)
            candidate.rank_score = candidate.score
        return candidates

    def _expand_semantic_relations(
        self,
        query: str,
        seed_sources: list[SourceCandidate],
        *,
        displayed_source_ids: set[str] | None = None,
    ) -> list[RelationCandidate]:
        if self.graph_store is None:
            self.health_report.record(
                "missing_graph_store",
                "Analyst retrieval has no graph store; skipping semantic relation expansion.",
                component="analyst",
            )
            return []
        if not seed_sources:
            return []

        source_score_by_chunk = {
            source.node_id: source.score for source in seed_sources
        }
        allowed_source_chunks = set(source_score_by_chunk)
        concepts = self._ordered_unique(
            concept for source in seed_sources for concept in source.mentioned_concepts
        )
        if not concepts:
            return []

        displayed_source_ids = displayed_source_ids or set()
        source_grounded_triplets = self._source_grounded_relation_triplets(
            concepts, allowed_source_chunks
        )
        relation_map_triplets = self._get_relation_map(concepts)
        triplets = self._dedupe_relation_triplets(
            [*source_grounded_triplets, *relation_map_triplets]
        )

        relation_candidates: list[RelationCandidate] = []
        for rank, (subject_node, relation, object_node) in enumerate(triplets, start=1):
            candidate = self._relation_candidate_from_triplet(
                query,
                subject_node,
                relation,
                object_node,
                rank=rank,
                source_score_by_chunk=source_score_by_chunk,
                allowed_source_chunks=allowed_source_chunks,
                displayed_source_ids=displayed_source_ids,
            )
            if candidate is None:
                continue
            relation_candidates.append(candidate)

        return relation_candidates

    def _source_grounded_relation_triplets(
        self,
        concepts: list[Any],
        allowed_source_chunks: set[str],
    ) -> list[tuple[Any, Any, Any]]:
        concept_ids = [
            node_id for concept in concepts if (node_id := self._node_id(concept))
        ]
        if not concept_ids:
            return []

        triplets: list[tuple[Any, Any, Any]] = []
        for triplet in self._get_triplets(ids=concept_ids):
            _, relation, _ = triplet
            predicate = self._relation_label(relation)
            if predicate in DENIED_ANALYST_RELATIONS:
                continue
            evidence_chunk_ids = self._relation_evidence_chunk_ids(relation)
            if not set(evidence_chunk_ids).intersection(allowed_source_chunks):
                continue
            triplets.append(triplet)
        return triplets

    def _relation_candidate_from_triplet(
        self,
        query: str,
        subject_node: Any,
        relation: Any,
        object_node: Any,
        *,
        rank: int,
        source_score_by_chunk: dict[str, float],
        allowed_source_chunks: set[str],
        displayed_source_ids: set[str],
    ) -> RelationCandidate | None:
        predicate = self._relation_label(relation)
        if predicate in DENIED_ANALYST_RELATIONS:
            return None

        relation_properties = getattr(relation, "properties", {}) or {}
        evidence_chunk_ids = self._relation_evidence_chunk_ids(relation)
        grounded_evidence_chunk_ids = [
            chunk_id
            for chunk_id in evidence_chunk_ids
            if chunk_id in allowed_source_chunks
        ]
        if (
            self.settings.analyst_relation_require_source_evidence
            and not grounded_evidence_chunk_ids
        ):
            return None

        evidence_spans = self._string_list(relation_properties.get("evidence_spans"))
        confidence = self._float_or_none(
            relation_properties.get("max_confidence")
            or relation_properties.get("confidence")
        )
        predicate_family = self._string_or_none(
            relation_properties.get("predicate_family")
        )
        relation_phrases = self._string_list(
            relation_properties.get("relation_phrases")
        )
        generality_score = self._float_or_none(
            relation_properties.get("max_generality_score")
        )
        retrieval_usefulness = self._float_or_none(
            relation_properties.get("max_retrieval_usefulness")
        )

        subject_label = self._node_label(subject_node)
        object_label = self._node_label(object_node)
        relation_text = " ".join(
            [
                subject_label,
                predicate,
                object_label,
                predicate_family or "",
                " ".join(relation_phrases),
                " ".join(evidence_spans),
            ]
        )
        evidence_score = max(
            (
                source_score_by_chunk.get(chunk_id, 0.0)
                for chunk_id in grounded_evidence_chunk_ids
            ),
            default=0.0,
        )
        query_boost = (
            0.08
            if self._has_term_overlap(self._query_terms(query), relation_text)
            else 0.0
        )
        confidence_boost = (confidence or 0.0) * 0.04
        usefulness_boost = (retrieval_usefulness or 0.0) * 0.08
        displayed_source_boost = (
            0.04
            if set(grounded_evidence_chunk_ids).intersection(displayed_source_ids)
            else 0.0
        )
        generic_penalty = (
            0.04 if predicate in {"RELATED_TO"} or predicate_family == "other" else 0.0
        )
        score = self._clip_score(
            evidence_score
            + query_boost
            + confidence_boost
            + usefulness_boost
            + displayed_source_boost
            - generic_penalty
        )

        if score < MIN_RELEVANCE_SCORE:
            return None

        return RelationCandidate(
            relation_id=self._stable_relation_id(
                relation, fallback_rank=rank, relation_text=relation_text
            ),
            subject=subject_label,
            predicate=predicate,
            object=object_label,
            score=score,
            rank=rank,
            rank_score=score,
            confidence=confidence,
            predicate_family=predicate_family,
            relation_phrases=relation_phrases,
            generality_score=generality_score,
            retrieval_usefulness=retrieval_usefulness,
            evidence_chunk_ids=grounded_evidence_chunk_ids or evidence_chunk_ids,
            evidence_spans=evidence_spans,
            concept_ids=tuple(
                node_id
                for node in (subject_node, object_node)
                if (node_id := self._node_id(node))
            ),
        )

    def _rerank_relations(
        self,
        query: str,
        sources: list[SourceCandidate],
        relations: list[RelationCandidate],
    ) -> list[RelationCandidate]:
        if not relations:
            return []
        if self.reranker is None or not self.settings.analyst_relation_reranker_enabled:
            return self._sort_relations(relations)

        relation_by_id = {relation.relation_id: relation for relation in relations}
        ordered_relations = self._sort_relations(relations)
        rerank_limit = max(0, self.settings.analyst_relation_rerank_candidate_k)
        rerank_relations = ordered_relations[:rerank_limit]
        if not rerank_relations:
            return ordered_relations

        source_text_by_chunk = {
            source.node_id: self._source_excerpt(
                query,
                source.matched_text or source.text,
                max_chars=max(
                    120, self.settings.analyst_relation_rerank_max_chars // 2
                ),
            )
            for source in sources
        }
        nodes = [
            NodeWithScore(
                node=TextNode(
                    id_=relation.relation_id,
                    text=self._relation_rerank_text(
                        relation, source_text_by_chunk, query=query
                    ),
                ),
                score=relation.score,
            )
            for relation in rerank_relations
        ]

        if self._observation is not None:
            self._observation["reranking_operations"] += 1
        try:
            reranked_nodes = self.reranker.postprocess_nodes(nodes, query_str=query)
        except Exception:
            if self._observation is not None:
                self._observation["reranking_failures"] += 1
            self._log_reranker_failure()
            return sorted(
                relations, key=lambda item: (item.score, -item.rank), reverse=True
            )

        reranked_ids: set[str] = set()
        ordered: list[RelationCandidate] = []
        for reranked in reranked_nodes:
            relation_id = self._node_id(reranked.node)
            relation = relation_by_id.get(str(relation_id))
            if relation is None:
                continue
            relation.rank_score = self._raw_reranker_score(reranked.score)
            relation.reranked = True
            reranked_ids.add(relation.relation_id)
            ordered.append(relation)

        if self._observation is not None:
            submitted = {relation.relation_id for relation in rerank_relations}
            applied = reranked_ids & submitted
            self._observation["reranking_applied_ids"] += len(applied)
            self._observation["reranking_incomplete_operations"] += int(
                not submitted.issubset(applied)
            )

        ordered = self._sort_relations(ordered)
        ordered.extend(
            self._sort_relations(
                [
                    relation
                    for relation in ordered_relations
                    if relation.relation_id not in reranked_ids
                ]
            )
        )
        return ordered

    def _select_final_sources(
        self, candidates: list[SourceCandidate]
    ) -> list[SourceCandidate]:
        if not candidates:
            return []

        ordered = self._sort_sources(candidates)
        reranked_candidates = [candidate for candidate in ordered if candidate.reranked]
        if reranked_candidates:
            self._calibrate_display_scores(
                reranked_candidates,
                raw_margin=self.settings.analyst_source_min_raw_margin,
            )

        selected: list[SourceCandidate] = []
        path_counts: dict[str, int] = {}
        top_rank_score = (
            self._ranking_score(reranked_candidates[0]) if reranked_candidates else 0.0
        )
        bounded_reranker_scores = self._has_bounded_scores(
            [self._ranking_score(candidate) for candidate in reranked_candidates]
        )
        min_keep = min(
            max(0, self.settings.analyst_source_min_keep),
            max(0, self.settings.analyst_source_final_k),
        )
        max_per_path = max(1, self.settings.analyst_source_max_per_path)

        for candidate in ordered:
            if len(selected) >= self.settings.analyst_source_final_k:
                break

            path_key = self._source_path_key(candidate)
            if path_counts.get(path_key, 0) >= max_per_path:
                continue

            if reranked_candidates:
                if not candidate.reranked:
                    continue
                if (
                    candidate.reranked
                    and not self._passes_rerank_threshold(
                        candidate,
                        top_rank_score=top_rank_score,
                        min_relative_score=self.settings.analyst_source_min_relative_score,
                        raw_margin=self.settings.analyst_source_min_raw_margin,
                        bounded_reranker_scores=bounded_reranker_scores,
                    )
                    and (
                        len(selected) >= min_keep
                        or candidate.score
                        < self.settings.analyst_source_min_relative_score
                    )
                ):
                    continue

            selected.append(candidate)
            path_counts[path_key] = path_counts.get(path_key, 0) + 1

        if len(selected) >= min_keep:
            return selected

        return self._fill_minimum_diverse_sources(
            selected=selected,
            ordered=ordered,
            min_keep=min_keep,
            max_per_path=max_per_path,
        )

    def _select_relation_seed_sources(
        self,
        final_sources: list[SourceCandidate],
        ordered_candidates: list[SourceCandidate],
    ) -> list[SourceCandidate]:
        seed_sources = list(final_sources)
        seed_ids = {source.node_id for source in seed_sources}
        extra_limit = max(0, self.settings.analyst_relation_seed_extra_k)
        if extra_limit <= 0:
            return seed_sources

        for candidate in self._sort_sources(ordered_candidates):
            if len(seed_sources) >= len(final_sources) + extra_limit:
                break
            if candidate.node_id in seed_ids:
                continue
            if candidate.score < self.settings.analyst_relation_seed_min_score:
                continue
            seed_sources.append(candidate)
            seed_ids.add(candidate.node_id)

        return seed_sources

    def _fill_minimum_diverse_sources(
        self,
        *,
        selected: list[SourceCandidate],
        ordered: list[SourceCandidate],
        min_keep: int,
        max_per_path: int,
    ) -> list[SourceCandidate]:
        if len(selected) >= min_keep:
            return selected

        selected_ids = {candidate.node_id for candidate in selected}
        top_score = max(
            [candidate.score for candidate in selected]
            or [ordered[0].score if ordered else 0.0]
        )
        min_fill_score = max(
            self.settings.analyst_source_fill_min_score,
            top_score * self.settings.analyst_source_fill_min_relative_score,
        )
        path_counts: dict[str, int] = {}
        for candidate in selected:
            path_key = self._source_path_key(candidate)
            path_counts[path_key] = path_counts.get(path_key, 0) + 1

        def add_candidates(mode: str) -> None:
            for candidate in ordered:
                if (
                    len(selected) >= min_keep
                    or len(selected) >= self.settings.analyst_source_final_k
                ):
                    break
                if candidate.node_id in selected_ids:
                    continue
                if candidate.score < min_fill_score:
                    continue

                path_key = self._source_path_key(candidate)
                path_count = path_counts.get(path_key, 0)
                if mode == "new_path" and path_count > 0:
                    continue
                if mode == "under_path_cap" and path_count >= max_per_path:
                    continue

                selected.append(candidate)
                selected_ids.add(candidate.node_id)
                path_counts[path_key] = path_count + 1

        add_candidates("new_path")
        add_candidates("under_path_cap")

        return selected

    def _select_final_relations(
        self, relations: list[RelationCandidate]
    ) -> list[RelationCandidate]:
        if not relations:
            return []

        ordered = self._sort_relations(relations)
        reranked_relations = [relation for relation in ordered if relation.reranked]
        if not reranked_relations:
            return ordered[: self.settings.analyst_relation_final_k]

        self._calibrate_display_scores(
            reranked_relations,
            raw_margin=self.settings.analyst_relation_min_raw_margin,
        )
        top_rank_score = self._ranking_score(reranked_relations[0])
        bounded_reranker_scores = self._has_bounded_scores(
            [self._ranking_score(relation) for relation in reranked_relations]
        )

        selected: list[RelationCandidate] = []
        for relation in ordered:
            if len(selected) >= self.settings.analyst_relation_final_k:
                break
            if not relation.reranked:
                continue
            if not self._passes_rerank_threshold(
                relation,
                top_rank_score=top_rank_score,
                min_relative_score=self.settings.analyst_relation_min_relative_score,
                raw_margin=self.settings.analyst_relation_min_raw_margin,
                bounded_reranker_scores=bounded_reranker_scores,
            ):
                continue
            selected.append(relation)

        return selected

    def _passes_rerank_threshold(
        self,
        item: SourceCandidate | RelationCandidate,
        *,
        top_rank_score: float,
        min_relative_score: float,
        raw_margin: float,
        bounded_reranker_scores: bool,
    ) -> bool:
        rank_score = self._ranking_score(item)
        if rank_score == top_rank_score:
            return True
        if bounded_reranker_scores:
            return (
                item.score >= min_relative_score
                or rank_score >= top_rank_score * min_relative_score
            )
        return (
            top_rank_score - rank_score
        ) <= raw_margin and item.score >= min_relative_score

    def _calibrate_display_scores(
        self,
        items: list[SourceCandidate] | list[RelationCandidate],
        *,
        raw_margin: float,
    ) -> None:
        if not items:
            return

        ordered = sorted(
            items,
            key=lambda item: (self._ranking_score(item), -item.rank),
            reverse=True,
        )
        scores = [self._ranking_score(item) for item in ordered]
        top_score = scores[0]
        bottom_score = scores[-1]

        if len(ordered) > 1 and abs(top_score - bottom_score) < 1e-9:
            for idx, item in enumerate(ordered):
                item.score = self._clip_score(max(0.2, 1.0 - (idx * 0.05)))
            return

        if self._has_bounded_scores(scores):
            for item in ordered:
                item.score = self._clip_score(self._ranking_score(item))
            return

        display_window = max(raw_margin * 1.5, 1e-6)
        for item in ordered:
            distance_from_top = max(0.0, top_score - self._ranking_score(item))
            relative = max(0.0, 1.0 - (distance_from_top / display_window))
            item.score = self._clip_score(0.2 + (0.8 * relative))

    def _sort_sources(self, candidates: list[SourceCandidate]) -> list[SourceCandidate]:
        return sorted(
            candidates,
            key=lambda item: (item.reranked, self._ranking_score(item), -item.rank),
            reverse=True,
        )

    def _sort_relations(
        self, relations: list[RelationCandidate]
    ) -> list[RelationCandidate]:
        return sorted(
            relations,
            key=lambda item: (item.reranked, self._ranking_score(item), -item.rank),
            reverse=True,
        )

    def _format_query_result(
        self,
        query: str,
        sources: list[SourceCandidate],
        relations: list[RelationCandidate],
        char_budget: int,
        *,
        relation_sources: list[SourceCandidate] | None = None,
        source_id_by_chunk: dict[str, str] | None = None,
        emitted_source_ids: set[str] | None = None,
        spans: list[EvidenceSpan] | None = None,
    ) -> str:
        if char_budget <= 0 or (not sources and not relations):
            return ""

        if source_id_by_chunk is None:
            source_id_by_chunk = {
                source.node_id: f"S{idx}" for idx, source in enumerate(sources, start=1)
            }
        if emitted_source_ids is None:
            emitted_source_ids = set()
        relation_source_by_chunk = {
            source.node_id: source for source in (relation_sources or sources)
        }
        lines = [f"QUERY: {query}"]
        line_start = len(lines[0]) + 1
        source_body_starts: dict[str, int] = {}

        for source in sources:
            if source.node_id in emitted_source_ids:
                continue
            source_id = source_id_by_chunk[source.node_id]
            source_label = (
                f"; Source: {source.metadata.source}" if source.metadata.source else ""
            )
            prefix = f"[SOURCE] [{source_id}] (Score: {source.score:.2f}; Chunk: {source.node_id}{source_label}) "
            body_start = line_start + len(prefix)
            display_text = self._display_source_text(source)
            passage_payload = self._format_passage_payload(
                source, display_text, char_budget - body_start
            )
            if passage_payload is None:
                source_text = self._clean(
                    self._format_source_payload(source, display_text)
                )
                line = prefix + source_text
            else:
                summary_prefix, source_text = passage_payload
                line = prefix + summary_prefix + source_text
                body_start += len(summary_prefix)
            lines.append(line)
            if source_text.strip():
                source_body_starts[source.node_id] = body_start
            if spans is not None and source.node_id in source_body_starts:
                spans.append(
                    EvidenceSpan(
                        body_start,
                        line_start + len(line),
                        source=note_source(
                            source.metadata,
                            source.node_id,
                            retrieval_score=source.score,
                        ),
                        concept_ids=tuple(
                            node_id
                            for node in source.mentioned_concepts
                            if (node_id := self._node_id(node))
                        ),
                    )
                )
            line_start += len(line) + 1
            path = self._display_metadata_path(source.metadata)
            if path:
                line = f"[SOURCE PATH] [{source_id}] {self._clean(path)}"
                lines.append(line)
                line_start += len(line) + 1

        for idx, relation in enumerate(relations, start=1):
            # Fitting stops at the first overflow, so a retained relation
            # follows every body in this block as well as earlier ones.
            evidence_ids = [
                source_id_by_chunk[chunk_id]
                for chunk_id in relation.evidence_chunk_ids
                if chunk_id in emitted_source_ids or chunk_id in source_body_starts
            ]
            evidence_label = ", ".join(evidence_ids)
            if evidence_label:
                evidence_display = f"Evidence: {evidence_label}"
            elif relation.evidence_chunk_ids:
                evidence_display = self._format_hidden_evidence_display(
                    relation.evidence_chunk_ids,
                    relation_source_by_chunk,
                )
                if evidence_display is None and relation.evidence_spans:
                    evidence_display = f"Evidence span: {self._clean('; '.join(relation.evidence_spans[:2]))}"
                elif evidence_display is None:
                    evidence_display = "Evidence: unavailable"
            elif relation.evidence_spans:
                evidence_display = f"Evidence span: {self._clean('; '.join(relation.evidence_spans[:2]))}"
            else:
                evidence_display = "Evidence: unavailable"

            confidence_display = (
                f"; Confidence: {relation.confidence:.2f}"
                if relation.confidence is not None
                else ""
            )
            line = (
                f"[RELATION] [R{idx}] {self._clean(relation.subject)} -> {relation.predicate} -> "
                f"{self._clean(relation.object)} (Score: {relation.score:.2f}; {evidence_display}{confidence_display})"
            )
            lines.append(line)
            if spans is not None:
                spans.append(
                    EvidenceSpan(
                        line_start,
                        line_start + len(line),
                        related_sources=tuple(
                            note_source(
                                candidate.metadata
                                if (candidate := relation_source_by_chunk.get(chunk_id))
                                else None,
                                chunk_id,
                            )
                            for chunk_id in relation.evidence_chunk_ids
                        ),
                        concept_ids=relation.concept_ids,
                    )
                )
            line_start += len(line) + 1

        block, retained_length = self._fit_lines(lines, char_budget, spans=spans)
        emitted_source_ids.update(
            chunk_id
            for chunk_id, body_start in source_body_starts.items()
            if body_start < retained_length
        )
        return block

    def _format_source_payload(self, source: SourceCandidate, display_text: str) -> str:
        truncated = len(display_text) > MAX_SOURCE_CHARS
        source_text = redact_clipped(
            display_text, self._truncate(display_text, MAX_SOURCE_CHARS)
        )
        return (
            self._source_summary_prefix(source) + source_text
            if truncated
            else source_text
        )

    def _format_passage_payload(
        self, source: SourceCandidate, display_text: str, remaining: int
    ) -> tuple[str, str] | None:
        start, end = source.passage_char_start, source.passage_char_end
        if start is None or end is None or len(display_text) <= MAX_SOURCE_CHARS:
            return None

        summary_prefix = self._clean(self._source_summary_prefix(source))
        limit = min(MAX_SOURCE_CHARS, remaining - len(summary_prefix))
        if limit < MIN_PASSAGE_EXCERPT_CHARS:
            return None

        cleaned_parent = clean_embedding_text(source.text)
        body = self._strip_redundant_source_prefix(cleaned_parent, source.metadata)
        # Prefix stripping returns a suffix of the cleaned parent, so offsets only shift.
        body_start = len(cleaned_parent) - len(body)
        if (
            len(body) <= MAX_SOURCE_CHARS
            or not 0 <= start < end <= len(cleaned_parent)
            or end <= body_start
        ):
            return None
        excerpt = self._clean(
            passage_excerpt(cleaned_parent, body_start, start, end, limit)
        )
        return (summary_prefix, excerpt) if excerpt.strip() else None

    def _source_summary_prefix(self, source: SourceCandidate) -> str:
        summary = self._source_summary(source)
        if not summary:
            return ""
        return f"Summary: {redact_clipped(summary, self._truncate_to_length(summary, 240))} Text: "

    def _format_hidden_evidence_display(
        self,
        evidence_chunk_ids: list[str],
        source_by_chunk: dict[str, SourceCandidate],
    ) -> str | None:
        for chunk_id in evidence_chunk_ids:
            source = source_by_chunk.get(chunk_id)
            if source is None:
                continue
            summary = self._source_summary(source)
            if summary:
                return (
                    f"Evidence chunk: {chunk_id}; "
                    f"Summary: {self._clean(redact_clipped(summary, self._truncate_to_length(summary, 180)))}"
                )
            return f"Evidence chunk: {chunk_id}"
        return None

    def _create_configured_reranker(self) -> Any | None:
        if self.settings.analyst_reranker_mode == "disabled":
            return None

        if self.settings.analyst_reranker_mode == "sentence_transformers":
            try:
                reranker = SentenceTransformerReranker(
                    **self.reranker_settings.sentence_transformer_params()
                )
            except Exception as exc:
                logger.warning(
                    f"Sentence-transformers Analyst reranker initialization failed; deterministic ranking will be used. Error: {exc}"
                )
                self.health_report.record(
                    "analyst_reranker_init_failed",
                    "Sentence-transformers Analyst reranker initialization failed; deterministic ranking will be used.",
                    component="analyst",
                    details={
                        "mode": self.settings.analyst_reranker_mode,
                        "error": str(exc),
                    },
                )
                return None

            if not self._reranker_health_check(reranker):
                logger.warning(
                    "Sentence-transformers Analyst reranker health check failed; deterministic ranking will be used."
                )
                self.health_report.record(
                    "analyst_reranker_health_check_failed",
                    "Sentence-transformers Analyst reranker health check failed; deterministic ranking will be used.",
                    component="analyst",
                    details={"mode": self.settings.analyst_reranker_mode},
                )
                return None
            return reranker

        if self.settings.analyst_reranker_mode == "ollama_llm_rerank":
            try:
                from llama_index.core.postprocessor import LLMRerank
                from llama_index.llms.ollama import Ollama
            except Exception:
                logger.warning(
                    "LLMRerank/Ollama imports failed; Analyst reranker disabled.",
                )
                self.health_report.record(
                    "analyst_reranker_import_failed",
                    "LLMRerank/Ollama imports failed; Analyst reranker disabled.",
                    component="analyst",
                    details={"mode": self.settings.analyst_reranker_mode},
                )
                return None

            reranker_params = self.reranker_settings.ollama_llm_rerank_params()
            reranker_llm = Ollama(
                model=reranker_params["model"],
                base_url=reranker_params["base_url"],
                request_timeout=reranker_params["request_timeout"],
                temperature=0.0,
            )
            reranker = LLMRerank(
                llm=reranker_llm,
                choice_batch_size=reranker_params["choice_batch_size"],
                top_n=reranker_params["top_n"],
            )

            if not self._reranker_health_check(reranker):
                logger.warning(
                    "Analyst LLM reranker health check failed; deterministic ranking will be used."
                )
                self.health_report.record(
                    "analyst_reranker_health_check_failed",
                    "Analyst LLM reranker health check failed; deterministic ranking will be used.",
                    component="analyst",
                    details={"mode": self.settings.analyst_reranker_mode},
                )
                return None
            return reranker

        logger.warning(
            "Unknown Analyst reranker mode %r; deterministic ranking will be used.",
            self.settings.analyst_reranker_mode,
        )
        self.health_report.record(
            "analyst_reranker_unknown_mode",
            "Unknown Analyst reranker mode; deterministic ranking will be used.",
            component="analyst",
            details={"mode": self.settings.analyst_reranker_mode},
        )
        return None

    def _reranker_health_check(self, reranker: Any) -> bool:
        nodes = [
            NodeWithScore(
                node=TextNode(
                    text="Graph retrieval expands concepts into evidence-backed relations."
                ),
                score=0.1,
            ),
            NodeWithScore(
                node=TextNode(
                    text="A cooking recipe lists ingredients and oven temperature."
                ),
                score=0.1,
            ),
        ]
        try:
            ranked = reranker.postprocess_nodes(nodes, query_str="graph retrieval")
        except Exception as exc:
            logger.warning(
                f"Analyst reranker health check raised an exception; deterministic ranking will be used. Error: {exc}"
            )
            self.health_report.record(
                "analyst_reranker_health_check_exception",
                "Analyst reranker health check raised an exception; deterministic ranking will be used.",
                component="analyst",
                details={"error": str(exc)},
            )
            return False
        return (
            bool(ranked) and "graph retrieval" in ranked[0].node.get_content().lower()
        )

    def _get_docstore_node(self, node_id: str) -> Any | None:
        return self.access.docstore_node(node_id)

    def _resolve_source_hit(
        self, node_id: str
    ) -> (
        tuple[str, Any, NormalizedMetadata, str, str, tuple[int | None, int | None]]
        | None
    ):
        hit_node = self._get_docstore_node(node_id)
        if hit_node is None:
            return None

        hit_metadata = normalize_metadata(hit_node)
        hit_kind = hit_metadata.raw.get("docstore_node_kind")
        if hit_kind == POSTPROCESSED_PASSAGE_KIND:
            parent_id = str(
                hit_metadata.raw.get("parent_chunk_id")
                or hit_metadata.raw.get("chunk_id")
                or ""
            )
            if not parent_id:
                return None
            parent_node = self._get_docstore_node(parent_id)
            if parent_node is None:
                return None
            parent_metadata = normalize_metadata(parent_node)
            parent_text = self._node_text(parent_node)
            if not self._is_usable_source(parent_metadata, parent_text):
                return None
            start = hit_metadata.raw.get("passage_char_start")
            end = hit_metadata.raw.get("passage_char_end")
            if not (
                parent_metadata.node_id == parent_metadata.chunk_id == parent_id
                and hit_metadata.raw.get("chunk_id", parent_id) == parent_id
                and type(start) is int
                and type(end) is int
                and 0 <= start < end <= len(clean_embedding_text(parent_text))
            ):
                start = end = None
            return (
                parent_id,
                parent_node,
                parent_metadata,
                parent_text,
                self._node_text(hit_node),
                (start, end),
            )

        parent_metadata = normalize_metadata(hit_node)
        parent_text = self._node_text(hit_node)
        if not self._is_usable_source(parent_metadata, parent_text):
            return None
        parent_id = str(parent_metadata.raw.get("chunk_id") or node_id)
        return (
            parent_id,
            hit_node,
            parent_metadata,
            parent_text,
            parent_text,
            (None, None),
        )

    def _is_usable_source(self, metadata: NormalizedMetadata, text: str) -> bool:
        if not text.strip():
            return False
        if metadata.raw.get("docstore_node_kind") not in {
            None,
            POSTPROCESSED_CHUNK_KIND,
        }:
            return False
        if metadata.retrieval_enabled is not True:
            return False
        if metadata.quarantined is True:
            return False
        return True

    def _score_source(
        self,
        query: str,
        text: str,
        metadata: NormalizedMetadata,
        base_score: float,
    ) -> float:
        query_terms = self._query_terms(query)
        path_text = " ".join([*metadata.path, *metadata.heading_path]).lower()
        summary = str(metadata.raw.get("postprocess_chunk_summary") or "").lower()
        text_lower = text.lower()

        score = min(0.90, 0.15 + (base_score * 0.75))
        if self._has_exact_topic_match(query, path_text):
            score += 0.04
        if self._has_exact_topic_match(query, summary):
            score += 0.06
        if self._has_exact_topic_match(query, text_lower):
            score += 0.04
        if self._has_exact_topic_match(
            query, self._topic_match_text(metadata, summary)
        ):
            score += self.settings.analyst_source_exact_topic_boost
        if "dataset" in query_terms and (
            "dataset" in path_text or "dataset" in summary or "dataset" in text_lower
        ):
            score += 0.08
        if self._has_term_overlap(query_terms, path_text):
            score += 0.02
        if self._has_term_overlap(query_terms, summary):
            score += 0.03

        postprocess_action = str(metadata.raw.get("postprocess_action") or "").lower()
        if postprocess_action == "metadata_only":
            score -= 0.20
        if self._looks_like_broad_index_page(text, metadata, query_terms):
            score -= 0.15

        return self._clip_score(min(score, 0.99))

    def _topic_match_text(self, metadata: NormalizedMetadata, summary: str) -> str:
        return " ".join(
            [
                metadata.source,
                *metadata.path,
                *metadata.heading_path,
                summary,
            ]
        )

    def _looks_like_broad_index_page(
        self,
        text: str,
        metadata: NormalizedMetadata,
        query_terms: set[str],
    ) -> bool:
        text_lower = text.lower()
        summary = str(metadata.raw.get("postprocess_chunk_summary") or "").lower()
        broad_markers = (
            "course",
            "guide",
            "lectures",
            "what's inside",
            "seminars",
            "homeworks",
        )
        if len(text) < 3000 or not any(
            marker in text_lower for marker in broad_markers
        ):
            return False
        focused_metadata = " ".join([*metadata.path, *metadata.heading_path, summary])
        return not self._has_term_overlap(query_terms, focused_metadata)

    def _semantic_relation_count(self, concepts: list[Any]) -> int:
        return len(self._get_relation_map(concepts[:3], limit=5))

    def _get_relation_map(
        self, concepts: list[Any], limit: int | None = None
    ) -> list[tuple[Any, Any, Any]]:
        return self.access.relation_map(
            concepts,
            depth=self.settings.analyst_graph_depth,
            limit=limit or self.settings.analyst_graph_relation_limit,
            ignore_rels=DENIED_ANALYST_RELATIONS,
            component="analyst",
            fallback_message="Analyst graph relation-map lookup failed; retrying with triplet lookup.",
        )

    def _get_triplets(
        self,
        *,
        ids: list[str] | None = None,
        relation_names: list[str] | None = None,
    ) -> list[tuple[Any, Any, Any]]:
        return self.access.triplets(
            ids=ids, relation_names=relation_names, component="analyst"
        )

    def _dedupe_relation_triplets(
        self, triplets: list[tuple[Any, Any, Any]]
    ) -> list[tuple[Any, Any, Any]]:
        seen: set[tuple[Any, ...]] = set()
        deduped: list[tuple[Any, Any, Any]] = []
        for subject, relation, object_ in triplets:
            key = self._relation_triplet_key(subject, relation, object_)
            if key in seen:
                continue
            seen.add(key)
            deduped.append((subject, relation, object_))
        return deduped

    def _relation_triplet_key(
        self, subject: Any, relation: Any, object_: Any
    ) -> tuple[Any, ...]:
        stable_id = self._stable_relation_id(
            relation, fallback_rank=0, relation_text=""
        )
        if stable_id and not stable_id.startswith("0:"):
            return ("id", stable_id)
        return (
            "spec",
            self._node_id(subject),
            self._relation_label(relation),
            self._node_id(object_),
            tuple(self._relation_evidence_chunk_ids(relation)),
        )

    def _stable_relation_id(
        self, relation: Any, *, fallback_rank: int, relation_text: str
    ) -> str:
        properties = getattr(relation, "properties", {}) or {}
        for key in ("postprocess_relation_id", "relation_id", "id"):
            value = self._string_or_none(properties.get(key))
            if value:
                return value
        return f"{fallback_rank}:{relation_text}"

    def _relation_evidence_chunk_ids(self, relation: Any) -> list[str]:
        properties = getattr(relation, "properties", {}) or {}
        return self._string_list(
            properties.get("evidence_chunk_ids") or properties.get("source_chunk_ids")
        )

    def _dedupe_sources(
        self, candidates: list[SourceCandidate]
    ) -> list[SourceCandidate]:
        seen_chunks: set[str] = set()
        deduped: list[SourceCandidate] = []
        for candidate in self._sort_sources(candidates):
            if candidate.node_id in seen_chunks:
                continue
            seen_chunks.add(candidate.node_id)
            deduped.append(candidate)
        return deduped

    def _dedupe_relations(
        self, relations: list[RelationCandidate]
    ) -> list[RelationCandidate]:
        seen: set[tuple[str, str, str]] = set()
        deduped: list[RelationCandidate] = []
        for relation in relations:
            key = (relation.subject, relation.predicate, relation.object)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(relation)
        return deduped

    def _fit_lines(
        self,
        lines: list[str],
        char_budget: int,
        *,
        spans: list[EvidenceSpan] | None = None,
    ) -> tuple[str, int]:
        """Return the block and its retained length excluding a clipping marker."""
        fitted: list[str] = []
        used = 0
        for line in lines:
            line_len = len(line) + (1 if fitted else 0)
            if used + line_len > char_budget:
                remaining = char_budget - used - (1 if fitted else 0)
                if line.startswith("[SOURCE]") and remaining > 120:
                    clipped = self._truncate_to_length(line, remaining)
                    used += (1 if fitted else 0) + len(
                        clipped.removesuffix(TRUNCATED_LINE_SUFFIX)
                    )
                    fitted.append(redact_clipped(line, clipped))
                break
            fitted.append(redact(line))
            used += line_len
        if len(fitted) <= 1:
            return "", 0
        if spans is not None:
            spans[:] = [
                span
                for span in spans
                if span.start < used and (span.source is not None or span.end <= used)
            ]
            for span in spans:
                span.end = min(span.end, used)
        return "\n".join(fitted), used

    def _rerank_text(self, candidate: SourceCandidate, query: str = "") -> str:
        evidence_text = candidate.matched_text or candidate.text
        parts = [
            self._display_metadata_path(candidate.metadata),
            str(candidate.metadata.raw.get("postprocess_chunk_summary") or ""),
            self._source_excerpt(
                query,
                evidence_text,
                max_chars=self.settings.analyst_source_rerank_max_chars,
            ),
        ]
        return self._truncate_to_length(
            "\n".join(part for part in parts if part),
            max(120, self.settings.analyst_source_rerank_max_chars),
        )

    def _relation_rerank_text(
        self,
        relation: RelationCandidate,
        source_text_by_chunk: dict[str, str],
        query: str = "",
    ) -> str:
        source_evidence = "\n".join(
            source_text_by_chunk[chunk_id]
            for chunk_id in relation.evidence_chunk_ids
            if chunk_id in source_text_by_chunk
        )
        parts = [
            f"{relation.subject} {relation.predicate} {relation.object}",
            f"Family: {relation.predicate_family}" if relation.predicate_family else "",
            "Relation phrase: " + "; ".join(relation.relation_phrases)
            if relation.relation_phrases
            else "",
            " ".join(relation.evidence_spans),
            source_evidence,
        ]
        text = "\n".join(part for part in parts if part)
        if query:
            return self._truncate_to_length(
                text, max(120, self.settings.analyst_relation_rerank_max_chars)
            )
        return text

    def _source_excerpt(self, query: str, text: str, *, max_chars: int) -> str:
        text = " ".join(str(text or "").split())
        if not text or max_chars <= 0:
            return ""
        if len(text) <= max_chars:
            return text

        query_lower = query.strip().lower()
        query_terms = self._query_terms(query)
        sentences = self._split_sentences(text)
        if not sentences:
            return self._truncate(text, max_chars)

        best_index = -1
        best_score = 0
        for idx, sentence in enumerate(sentences):
            lowered = sentence.lower()
            score = 0
            if query_lower and query_lower in lowered:
                score += 5
            score += sum(1 for term in query_terms if term in lowered)
            if score > best_score:
                best_score = score
                best_index = idx

        if best_index < 0:
            return self._truncate(text, max_chars)

        selected: list[str] = []
        used = 0
        for idx in self._sentence_window_order(best_index, len(sentences)):
            sentence = sentences[idx]
            sentence_len = len(sentence) + (1 if selected else 0)
            if selected and used + sentence_len > max_chars:
                continue
            if not selected and sentence_len > max_chars:
                return self._truncate(sentence, max_chars)
            selected.append(sentence)
            used += sentence_len
            if used >= max_chars:
                break

        excerpt = " ".join(selected)
        return self._truncate(excerpt or text, max_chars)

    def _display_source_text(self, source: SourceCandidate) -> str:
        text = source.text.strip()
        stripped = self._strip_redundant_source_prefix(text, source.metadata)
        return stripped or text

    def _source_summary(self, source: SourceCandidate) -> str:
        return " ".join(
            str(source.metadata.raw.get("postprocess_chunk_summary") or "").split()
        )

    def _strip_redundant_source_prefix(
        self, text: str, metadata: NormalizedMetadata
    ) -> str:
        for prefix in self._metadata_prefix_candidates(metadata):
            if not self._prefix_matches(text, prefix):
                continue

            remainder = text[len(prefix) :].lstrip()
            if remainder.startswith(">"):
                remainder = remainder[1:].lstrip()
            if remainder:
                return remainder

        return text

    def _metadata_prefix_candidates(self, metadata: NormalizedMetadata) -> list[str]:
        candidates: list[str] = []
        for path in (metadata.path, metadata.heading_path):
            cleaned_parts = [
                self._clean_path_part(part)
                for part in path
                if self._clean_path_part(part)
            ]
            candidates.extend(
                " > ".join(cleaned_parts[:idx])
                for idx in range(len(cleaned_parts), 0, -1)
            )

        if metadata.source:
            candidates.append(metadata.source)

        return sorted(self._ordered_unique(candidates), key=len, reverse=True)

    def _metadata_path(self, metadata: NormalizedMetadata) -> str:
        path = metadata.path or metadata.heading_path
        return " > ".join(path)

    def _display_metadata_path(self, metadata: NormalizedMetadata) -> str:
        path = metadata.path or metadata.heading_path
        cleaned_parts = []
        for part in path:
            cleaned = self._clean_path_part(part)
            if not cleaned or cleaned.startswith("external:"):
                continue
            cleaned_parts.append(cleaned)
        return " > ".join(cleaned_parts)

    def _source_path_key(self, candidate: SourceCandidate) -> str:
        return (
            self._display_metadata_path(candidate.metadata)
            or self._metadata_path(candidate.metadata)
            or candidate.node_id
        )

    def _node_text(self, node: Any) -> str:
        return self.access.node_text(node)

    def _node_id(self, node: Any) -> str | None:
        return self.access.node_id(node)

    def _node_label(self, node: Any) -> str:
        return self.access.node_label(node)

    def _relation_label(self, relation: Any) -> str:
        return self.access.relation_label(relation)

    def _log_reranker_failure(self) -> None:
        if self._reranker_failure_logged:
            return
        self._reranker_failure_logged = True
        self.health_report.record(
            "analyst_reranker_runtime_failed",
            "Analyst reranker failed; deterministic ranking will be used.",
            component="analyst",
        )
        logger.warning("Analyst reranker failed; deterministic ranking will be used.")

    @staticmethod
    def _query_terms(query: str) -> set[str]:
        return {
            term for term in query.lower().replace("/", " ").split() if len(term) > 2
        }

    @staticmethod
    def _has_term_overlap(query_terms: set[str], text: str) -> bool:
        if not query_terms or not text:
            return False
        lowered = text.lower()
        return any(
            AnalystRetrievalPipeline._term_matches_text(term, lowered)
            for term in query_terms
        )

    @staticmethod
    def _term_matches_text(term: str, text: str) -> bool:
        if len(term) <= 4:
            pattern = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
            return re.search(pattern, text) is not None
        return term in text

    @staticmethod
    def _has_exact_topic_match(query: str, text: str) -> bool:
        normalized_query = " ".join(str(query or "").lower().split())
        normalized_text = " ".join(str(text or "").lower().split())
        if len(normalized_query) <= 2 or not normalized_text:
            return False
        pattern = rf"(?<![a-z0-9]){re.escape(normalized_query)}(?![a-z0-9])"
        return re.search(pattern, normalized_text) is not None

    @staticmethod
    def _clean_path_part(part: str) -> str:
        stripped = str(part).strip()
        while stripped.startswith("#"):
            stripped = stripped[1:].lstrip()
        return " ".join(stripped.split())

    @staticmethod
    def _prefix_matches(text: str, prefix: str) -> bool:
        if not prefix or not text.startswith(prefix):
            return False
        if len(text) == len(prefix):
            return True
        next_char = text[len(prefix)]
        return next_char.isspace() or next_char in {">", ":", "-", ".", ","}

    @staticmethod
    def _string_or_none(value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @staticmethod
    def _string_list(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list | tuple | set):
            return [str(item) for item in value if item is not None]
        return [str(value)] if str(value) else []

    @staticmethod
    def _float_or_none(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _clip_score(score: float | int | None) -> float:
        if score is None:
            return 0.0
        return max(0.0, min(1.0, float(score)))

    @staticmethod
    def _raw_reranker_score(score: float | int | None) -> float:
        if score is None:
            return 0.0
        return float(score)

    @staticmethod
    def _ranking_score(item: SourceCandidate | RelationCandidate) -> float:
        return float(item.rank_score if item.rank_score is not None else item.score)

    @staticmethod
    def _has_bounded_scores(scores: list[float]) -> bool:
        return bool(scores) and all(0.0 <= score <= 1.0 for score in scores)

    @staticmethod
    def _truncate(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        cut = text[:limit]
        for separator in (". ", "! ", "? ", "\n"):
            index = cut.rfind(separator)
            if index >= int(limit * 0.6):
                return cut[: index + len(separator)].rstrip() + " ...[truncated]"
        return cut.rstrip() + " ...[truncated]"

    @staticmethod
    def _truncate_to_length(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        suffix = TRUNCATED_LINE_SUFFIX
        if limit <= len(suffix):
            return text[:limit]
        return text[: limit - len(suffix)].rstrip() + suffix

    @staticmethod
    def _clean(text: str) -> str:
        return text.encode("utf-8", "ignore").decode("utf-8")

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        return [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
            if sentence.strip()
        ]

    @staticmethod
    def _sentence_window_order(center: int, length: int) -> list[int]:
        ordered = [center]
        distance = 1
        while len(ordered) < length:
            left = center - distance
            right = center + distance
            if left >= 0:
                ordered.append(left)
            if right < length:
                ordered.append(right)
            distance += 1
        return ordered

    @staticmethod
    def _ordered_unique(values: Any) -> list[Any]:
        seen: set[Any] = set()
        result: list[Any] = []
        for value in values:
            key = getattr(value, "id", value)
            if key in seen:
                continue
            seen.add(key)
            result.append(value)
        return result
