"""The versioned, network-free web tool used by the generated learner benchmark."""

from __future__ import annotations

import json
import re

from langchain_core.tools import tool

from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.learner_tasks import (
    CASE_DIR,
    load_task_suite,
    research_query_is_qualified,
    runtime_scenarios,
    text_digest,
)
from backend.evaluation.runtime_evaluation import (
    EVIDENCE_EXCERPT_LIMIT,
    EvidenceObservation,
    ToolObservation,
    WebFixtureResult,
)
from backend.workflows.agents.tools import WebResearchInput

PUBLIC_WEB_FIXTURE_VERSION = "wp3d-public-reference-web-v1"
_TURN_TOPICS = {
    "true-local-miss.t1": "retnet",
    "resolve-term.t2": "medusa",
}
_RESULT_TERMS = {"retnet": ["retnet"], "medusa": ["medusa", "speculative decoding"]}
_DESCRIPTION = "Return preselected public references for qualified benchmark topics."
_NO_RESULTS = "No web search results found."

_SUITE = load_task_suite()
_TURNS = {turn.id: turn for task in _SUITE.tasks for turn in task.turns}
_EXPECTATIONS = runtime_scenarios(_SUITE)
_SOURCES = {topic: _SUITE.references[f"web:{topic}"].source for topic in _RESULT_TERMS}
_REVIEW = json.loads((CASE_DIR / "public_web_references.json").read_bytes())
_RESPONSES = {}
for _topic, _source in _SOURCES.items():
    _reviewed = _REVIEW[_source.source_id]
    if (
        _source.kind != "web"
        or _source.url != _reviewed["source_url"]
        or not _source.excerpt
        or len(_source.excerpt) > EVIDENCE_EXCERPT_LIMIT
        or text_digest(_source.excerpt) != _reviewed["fixture_excerpt_sha256"]
    ):
        raise ValueError(
            "public web fixture source differs from the reviewed reference"
        )
    _RESPONSES[_topic] = (
        f"[Result 1] (Relevance: 1.00)\nTitle: {_source.title}\n"
        f"URL: {_source.url}\nContent: {_source.excerpt}\n\nTotal sources found: 1"
    )

PUBLIC_WEB_FIXTURE_SHA256 = content_sha256(
    {
        "version": PUBLIC_WEB_FIXTURE_VERSION,
        "rules": _RESULT_TERMS,
        "description": _DESCRIPTION,
        "responses": _RESPONSES,
        "otherwise": _NO_RESULTS,
    }
)


def _fixture_topic(query: str) -> str | None:
    query = " ".join(query.casefold().split())
    matches = [
        topic
        for topic, terms in _RESULT_TERMS.items()
        if all(re.search(rf"\b{re.escape(term)}\b", query) for term in terms)
    ]
    return matches[0] if len(matches) == 1 else None


@tool("deep_web_research", args_schema=WebResearchInput, description=_DESCRIPTION)
async def public_reference_web_fixture(topic: str) -> str:
    """Return the reviewed local fixture result for the requested topic."""
    return _RESPONSES.get(_fixture_topic(topic), _NO_RESULTS)


def capture_public_web_result(
    turn_id: str, call: ToolObservation, output: object
) -> EvidenceObservation | None:
    """Bind the complete fixture result to its qualified Researcher call."""
    topic = _TURN_TOPICS.get(turn_id)
    query = call.arguments.get("topic")
    if (
        topic is None
        or call.name != public_reference_web_fixture.name
        or call.node != "researcher"
        or call.status != "success"
        or not isinstance(query, str)
        or _fixture_topic(query) != topic
        or not research_query_is_qualified(
            _TURNS[turn_id], call, _EXPECTATIONS[turn_id]
        )
        or not isinstance(output, str)
        or output != _RESPONSES[topic]
    ):
        return None

    source = _SOURCES[topic]
    return EvidenceObservation(
        evidence_id=source.source_id,
        kind="web_result",
        query=query,
        rank=1,
        title=source.title,
        excerpt=source.excerpt,
        fixture_result=WebFixtureResult(
            version=PUBLIC_WEB_FIXTURE_VERSION,
            fixture_sha256=PUBLIC_WEB_FIXTURE_SHA256,
            body_sha256=text_digest(output),
        ),
    )
