import json
from unittest.mock import patch

import pytest
from synthetic_analyst import (
    FakeTextNode,
    FakeVectorStore,
    SequencedVectorStore,
    make_indexer,
    make_metadata,
)

from backend.utils.chat_limits import CONTEXT_TRUNCATION_MARKER
from backend.utils.evaluation_transfer import TransferPolicy, bind_transfer_policy
from backend.workflows.agents.analyst_retrieval import (
    AnalystRetrievalPipeline,
    RelationCandidate,
)
from backend.workflows.agents.retrieval_evidence import admitted_evidence
from backend.workflows.agents.tools import search_knowledge_base

LEAD = "The parent lead identifies the experiment."
WITNESS = "Copper permits a calibrated reset."


def _document(chunk, text, **metadata):
    return FakeTextNode(
        chunk,
        text,
        make_metadata(
            chunk_id=chunk,
            source="Study",
            path=[],
            heading_path=[],
            note_id="parent-note",
            postprocess_chunk_summary="",
            **metadata,
        ),
    )


def _passage(passage_id, start, end, **metadata):
    return FakeTextNode(
        passage_id,
        "An embedding-specific heading that should never be displayed.",
        make_metadata(
            **{
                "chunk_id": "parent",
                "parent_chunk_id": "parent",
                "docstore_node_kind": "postprocessed_embedding_passage",
                "passage_char_start": start,
                "passage_char_end": end,
                **metadata,
            }
        ),
    )


def _pipeline(text, start, end, *, child_fields=None, direct=False):
    parent = _document("parent", text)
    passage = _passage("child", start, end, **(child_fields or {}))
    vector = FakeVectorStore(["parent" if direct else "child"])
    return AnalystRetrievalPipeline(
        make_indexer(vector, {"parent": parent, "child": passage})
    )


def _body(context, spans, chunk="parent"):
    span = next(span for span in spans if span.source and span.source.chunk_id == chunk)
    return context[span.start : span.end], span


def test_disjoint_excerpt_uses_cleaned_coordinates_and_parent_citation():
    filler = "A repeated baseline sentence. " * 120
    raw = f"Study\t >  {LEAD}\n[Descriptor](https://example.test/long-path)\t\t{filler}\n\n {WITNESS}  Next observation. "
    start = len(f"Study > {LEAD}\nDescriptor {filler.strip()}\n")
    pipeline = _pipeline(raw, start, start + len(WITNESS))
    spans = []
    context = pipeline.search(["calibrated reset"], spans=spans)

    body, span = _body(context, spans)
    assert body.startswith(LEAD)
    assert body.count(" … ") == 1
    assert f"{WITNESS} Next observation." in body
    assert "embedding-specific" not in context
    assert "https://" not in context
    assert len(body) <= 1200
    assert (span.source.chunk_id, span.source.note_id) == ("parent", "parent-note")
    assert context[span.start - 2 : span.start] == ") "
    evidence = admitted_evidence(context, spans, len(context))
    assert evidence.sources[0].excerpt == body[:500].strip()
    assert span.end - span.start > 500


def test_nearby_match_merges_with_lead_without_repeating_parent_text():
    text = f"{LEAD}\n{WITNESS} " + "Surrounding observation. " * 90
    start = len(LEAD) + 1
    pipeline = _pipeline(text, start, start + len(WITNESS))
    spans = []
    context = pipeline.search(["calibrated reset"], spans=spans)

    body, _ = _body(context, spans)
    assert body.startswith(f"{LEAD} {WITNESS}")
    assert body.count(WITNESS) == body.count(LEAD) == 1
    assert " … " not in body
    assert 1150 < len(body) <= 1200


@pytest.mark.parametrize(
    ("start", "end", "child_fields"),
    [
        (None, None, {}),
        (-1, 1800, {}),
        (1700, 1700, {}),
        (1750, 1700, {}),
        (1700, 9000, {}),
        (True, 1800, {}),
        ("1700", 1800, {}),
        (1700, 1800, {"chunk_id": "other-parent"}),
    ],
)
def test_invalid_passage_metadata_keeps_parent_prefix(start, end, child_fields):
    text = LEAD + " Sandstone repeats. " * 100 + WITNESS
    pipeline = _pipeline(text, start, end, child_fields=child_fields)
    result = pipeline._search_one("calibrated reset")
    candidate = result["sources"][0]
    assert candidate.node_id == "parent"
    assert getattr(candidate, "passage_char_start", None) is None
    assert getattr(candidate, "passage_char_end", None) is None

    spans = []
    context = pipeline.search(["calibrated reset"], spans=spans)
    body, _ = _body(context, spans)
    assert body.startswith(LEAD)
    assert body.endswith(" ...[truncated]")
    assert WITNESS not in context


def test_short_and_direct_parent_hits_keep_legacy_rendering():
    short = f"{LEAD}\n\n{WITNESS}"
    direct = LEAD + " Sandstone repeats. " * 100 + WITNESS
    spans = []
    context = _pipeline(short, 0, len(LEAD)).search(["experiment"], spans=spans)
    assert _body(context, spans)[0] == short

    spans = []
    context = _pipeline(direct, 1700, 1900, direct=True).search(
        ["experiment"], spans=spans
    )
    assert _body(context, spans)[0].endswith(" ...[truncated]")
    assert WITNESS not in context


def test_winning_query_passage_survives_an_earlier_omission():
    first = "early: Glass expands when heated."
    second = "late: Copper permits a calibrated reset."
    text = LEAD + "a" * 1400 + first + "b" * 1300 + second + "c" * 1200
    nodes = {
        "parent": _document("parent", text),
        "first": _passage("first", text.index(first), text.index(first) + len(first)),
        "second": _passage(
            "second", text.index(second), text.index(second) + len(second)
        ),
    }
    pipeline = AnalystRetrievalPipeline(
        make_indexer(
            SequencedVectorStore(
                [(["first", "second"], [0.99, 0.7]), (["second", "first"], [0.99, 0.7])]
            ),
            nodes,
        )
    )
    results = [
        pipeline._search_one("first facet"),
        pipeline._search_one("second facet"),
    ]
    winners = [result["sources"][0] for result in results]
    assert [winner.vector_node_id for winner in winners] == ["first", "second"]

    for i, marker in enumerate("xyz", start=1):
        filler = _document(marker, marker * 1140)
        filler_pipeline = AnalystRetrievalPipeline(
            make_indexer(FakeVectorStore([marker]), {marker: filler})
        )
        results[0]["sources"].insert(
            i - 1, filler_pipeline._search_one("first facet")["sources"][0]
        )
    results[1]["relations"] = [
        RelationCandidate(
            "r", "Copper", "PERMITS", "Reset", 0.8, 1, evidence_chunk_ids=["parent"]
        )
    ]

    spans = []
    with patch.object(pipeline, "_search_one", side_effect=results):
        context = pipeline.search(["first facet", "second facet"], spans=spans)
    body, span = _body(context, spans)
    assert span.start > context.index("QUERY: second facet")
    assert second in body
    assert first not in body
    assert context.count("[SOURCE] [S4]") == 1
    assert "Evidence: S4)" in context
    assert pipeline.observe_context(results)["context_counts_by_query"] == [3, 2]


def test_excerpt_accounts_for_remaining_allowance_after_header_and_summary():
    filler_text = "x" * 1070
    parent_text = LEAD + " " + "a" * 1600 + WITNESS + "b" * 1400
    nodes = {"parent": _document("parent", parent_text)}
    nodes["parent"].metadata["postprocess_chunk_summary"] = "A synthetic study."
    nodes["child"] = _passage(
        "child", parent_text.index(WITNESS), parent_text.index(WITNESS) + len(WITNESS)
    )
    for chunk in "xy":
        nodes[chunk] = _document(chunk, filler_text)
    pipeline = AnalystRetrievalPipeline(
        make_indexer(FakeVectorStore(["x", "y", "child"], [0.99, 0.98, 0.8]), nodes)
    )
    result = pipeline._search_one("calibrated reset")

    spans = []
    block = pipeline._format_query_result(
        result["query"], result["sources"], [], 2640, spans=spans
    )
    body, span = _body(block, spans)
    assert len(block) <= 2640
    assert 200 < len(body) < 400
    assert body.startswith(LEAD)
    assert WITNESS in body
    assert block[: span.start].endswith("Summary: A synthetic study. Text: ")
    assert block[span.end :] == ""


def test_tool_cap_at_gap_reports_the_exact_retained_source_prefix():
    text = (
        LEAD
        + " Sandstone repeats." * 100
        + " "
        + WITNESS
        + " Copper forms a conductor."
    )
    start = text.index(WITNESS)
    pipeline = _pipeline(text, start, start + len(WITNESS))
    spans = []
    queries = ["calibrated reset"]
    full = pipeline.search(queries, spans=spans)
    body, span = _body(full, spans)
    gap_start = span.start + body.index(" … ")

    for limit in range(gap_start, gap_start + 4):
        tool = search_knowledge_base(
            analyst_pipeline=pipeline,
            max_context_chars=limit + len(CONTEXT_TRUNCATION_MARKER),
        )
        message = tool.invoke(
            {
                "name": tool.name,
                "id": "test-cap",
                "type": "tool_call",
                "args": {"queries": queries, "topic_policy": "broad"},
            }
        )
        assert message.content == full[:limit].rstrip() + CONTEXT_TRUNCATION_MARKER
        source = message.artifact["sources"][0]
        assert source["source_id"] == "note:parent"
        assert source["excerpt"] == full[span.start : limit].strip()
        assert WITNESS not in source["excerpt"]


def test_redaction_covers_sensitive_literal_cut_by_window_start():
    private = "SYNTHETICPRIVATE"
    text = LEAD + "a" * (1546 - len(LEAD)) + private
    text += "b" * (1983 - len(text)) + WITNESS + "c" * 1000
    policy = TransferPolicy(
        json.dumps(
            {"version": "wp3d-transfer-redaction-v1", "values": [private]}
        ).encode()
    )
    pipeline = _pipeline(text, 1983, 2017)
    spans = []

    with bind_transfer_policy(policy):
        context = pipeline.search(["calibrated reset"], spans=spans)
    body, _ = _body(context, spans)
    assert body.split(" … ")[1].startswith("*" * 10 + "b")
    assert "TICPRIVATE" not in body
    assert WITNESS in body


def test_relation_only_source_retains_hidden_provenance_without_a_passage_body():
    text = LEAD + "a" * 1700 + WITNESS + "b" * 150
    start = text.index(WITNESS)
    pipeline = _pipeline(text, start, start + len(WITNESS))
    source = pipeline._search_one("calibrated reset")["sources"][0]
    source.metadata.raw["postprocess_chunk_summary"] = "A bounded summary."
    relation = RelationCandidate(
        "r", "Copper", "PERMITS", "Reset", 0.8, 1, evidence_chunk_ids=["parent"]
    )
    spans = []

    block = pipeline._format_query_result(
        "calibrated reset", [], [relation], 7000, relation_sources=[source], spans=spans
    )
    assert "Evidence chunk: parent; Summary: A bounded summary." in block
    assert WITNESS not in block
    assert len(spans) == 1 and spans[0].source is None
    assert not admitted_evidence(block, spans, len(block)).sources[0].excerpt
