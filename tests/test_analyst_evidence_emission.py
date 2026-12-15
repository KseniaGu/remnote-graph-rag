from unittest.mock import patch

from synthetic_analyst import FakeTextNode, FakeVectorStore, make_indexer, make_metadata

from backend.workflows.agents.analyst_retrieval import (
    AnalystRetrievalPipeline,
    RelationCandidate,
    SourceCandidate,
)
from backend.workflows.agents.retrieval_evidence import (
    admitted_evidence,
    normalize_metadata,
)


def _source(chunk, text, rank=1, **metadata):
    node = FakeTextNode(
        chunk,
        text,
        make_metadata(
            **{
                "chunk_id": chunk,
                "source": None,
                "path": [],
                "heading_path": [],
                "postprocess_chunk_summary": "",
                **metadata,
            }
        ),
    )
    return SourceCandidate(chunk, node, normalize_metadata(node), text, 0.9, 0.9, rank)


def _relation(*chunks):
    return RelationCandidate(
        "relation", "Layer", "USES", "Boundary", 0.8, 1, evidence_chunk_ids=list(chunks)
    )


def _result(query, sources, relations=(), *, relation_sources=None):
    return {
        "query": query,
        "sources": sources,
        "relations": list(relations),
        "relation_sources": sources if relation_sources is None else relation_sources,
        "diagnostics": {
            "candidate_count": len(sources),
            "final_count": len(sources),
            "relation_count": len(relations),
            "source_only": False,
        },
    }


def _retry_results():
    anchor = _source("anchor", "Copper anchor holds. " + "a" * 1150)
    filler = _source("filler", "b" * 1170, 2)
    padding = _source("padding", "c" * 950, 3)
    late = _source(
        "late",
        "A quartz boundary resets the counter.",
        4,
        note_id="quartz-note",
        path=["Synthetic Notes"],
    )
    return [
        _result("first facet", [anchor, filler, padding, late]),
        _result("second facet", [anchor, late], [_relation("anchor", "late")]),
    ]


def _prefix_only_results():
    hidden = _source(
        "hidden",
        "A quartz boundary resets the counter.",
        source="Header " * 540,
        note_id="hidden-note",
        postprocess_chunk_summary="A short synthetic rationale.",
    )
    return [
        _result("first facet", [hidden]),
        _result(
            "second facet",
            [],
            [_relation("hidden"), _relation("missing")],
            relation_sources=[hidden],
        ),
    ]


def _clipped_results():
    first = _source("first", "a" * 1170)
    second = _source("second", "b" * 1170, 2)
    clipped = _source(
        "clipped",
        "A copper anchor holds. " + "c" * 1100 + " The tail is hidden.",
        3,
    )
    return [
        _result("first facet", [first, second, clipped]),
        _result("second facet", [clipped], [_relation("clipped")]),
    ]


def _render(results, *, spans=None):
    pipeline = AnalystRetrievalPipeline(make_indexer(FakeVectorStore([]), {}))
    by_query = {result["query"]: result for result in results}
    with patch.object(pipeline, "_search_one", side_effect=by_query.__getitem__):
        context = pipeline.search(list(by_query), spans=spans)
    return context, pipeline.observe_context(results)


def test_readmits_source_omitted_from_an_earlier_query():
    results = _retry_results()
    spans = []
    context, observation = _render(results, spans=spans)
    first, second = context.split("\n\nQUERY: second facet")
    assert "[SOURCE] [S4]" not in first
    assert "[SOURCE] [S4]" in second
    assert context.count("[SOURCE] [S1]") == 1
    assert "Evidence: S1, S4)" in second
    assert _render(results)[0] == context
    assert observation == {
        "context_source_count": 4,
        "context_relation_count": 1,
        "context_count": 5,
        "context_counts_by_query": [3, 2],
        "context_characters": len(context),
    }
    assert len(context) <= 7000
    late_span = next(
        span for span in spans if span.source and span.source.chunk_id == "late"
    )
    assert (
        context[late_span.start : late_span.end]
        == "A quartz boundary resets the counter."
    )
    relation_span = next(span for span in spans if span.related_sources)
    assert context[relation_span.start : relation_span.end] == second.splitlines()[-1]
    assert [source.chunk_id for source in relation_span.related_sources] == [
        "anchor",
        "late",
    ]
    late_source = next(
        source
        for source in admitted_evidence(context, spans, len(context)).sources
        if source.chunk_id == "late"
    )
    assert (late_source.note_id, late_source.excerpt) == (
        "quartz-note",
        "A quartz boundary resets the counter.",
    )


def test_prefix_only_source_cannot_supply_a_compact_reference():
    results = _prefix_only_results()
    spans = []
    context, observation = _render(results, spans=spans)
    assert "A quartz boundary resets the counter." not in context
    assert "Evidence: S1" not in context
    assert "Evidence chunk: hidden; Summary: A short synthetic rationale." in context
    assert "Evidence: unavailable" in context
    assert all(span.source is None for span in spans)
    assert _render(results)[0] == context
    assert observation["context_source_count"] == 0
    assert observation["context_relation_count"] == 2
    assert observation["context_counts_by_query"] == [0, 2]
    assert observation["context_characters"] == len(context) <= 7000
    evidence = admitted_evidence(context, spans, len(context))
    hidden = next(source for source in evidence.sources if source.chunk_id == "hidden")
    assert hidden.note_id == "hidden-note"
    assert not hidden.excerpt


def test_clipped_source_is_emitted_once_and_capture_excludes_the_marker():
    results = _clipped_results()
    spans = []
    context, observation = _render(results, spans=spans)
    assert context.count("[SOURCE] [S3]") == 1
    assert "Evidence: S3)" in context
    clipped_span = next(
        span for span in spans if span.source and span.source.chunk_id == "clipped"
    )
    excerpt = context[clipped_span.start : clipped_span.end]
    assert excerpt.startswith("A copper anchor holds. ")
    assert excerpt.endswith("c")
    assert context[clipped_span.end :].startswith(" ...[truncated]\n")
    assert "The tail is hidden." not in context
    assert observation["context_source_count"] == 3
    assert observation["context_counts_by_query"] == [3, 1]
    assert observation["context_characters"] == len(context) <= 7000
