from collections.abc import Sequence
from typing import Annotated, Any, Literal, get_args

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field

from backend.workflows.presentation import ResponseEvidence


class ResearchResult(BaseModel):
    """Structured output from web research containing findings with source attribution."""

    key_findings: str = Field(
        description="Synthesized summary of the most relevant information found on the web, focusing on what's missing from the knowledge base"
    )
    sources: list[dict[str, str]] = Field(
        description="List of sources consulted, each with 'title', 'url', and 'type' (e.g., 'documentation', 'academic', 'blog', 'news')"
    )
    confidence_level: Literal["high", "medium", "low"] = Field(
        description="Confidence in the research findings based on source quality and consistency"
    )
    status: Literal["success", "partial_match", "no_relevant_info"] = Field(
        description="Status of the research operation"
    )
    gap_analysis: str | None = Field(
        default=None,
        description="Brief note on what information was NOT found despite searching",
    )


class RoutingDecision(BaseModel):
    """Determines the next agent to act."""

    model_config = ConfigDict(extra="forbid", strict=True)

    request_scope: Literal["in_scope", "out_of_scope", "ambiguous"] = Field(
        description="Whether the latest request is within the assistant's broad technical scope"
    )
    next_step: Literal[
        "retriever", "researcher", "analyst", "mentor", "visualizer", "__end__"
    ] = Field(description="The target worker node")
    reasoning: str = Field(description="Short justification for the routing choice")


RetrievalLimitation = Literal[
    "lookup_failed", "local_only_miss", "graph_unavailable", "clarification_required"
]


class State(BaseModel):
    """Graph workflow state configuration."""

    messages: Annotated[Sequence[BaseMessage], add_messages] = Field(
        default_factory=list,
        description="The full history of the conversation between user and agents.",
    )
    context: str = Field(
        default="",
        description="The grounding context retrieved from the knowledge base.",
    )
    context_evidence: ResponseEvidence | None = None
    session_summary: str = Field(
        default="",
        description="Compact summary of older browser-session messages, injected only when useful.",
    )
    visual_artifacts: Annotated[list[dict[str, Any]], lambda _old, new: new] = Field(
        default_factory=list,
        description="Versioned structured graph payloads produced during this turn",
    )
    next_step: Literal[
        "retriever", "researcher", "analyst", "mentor", "visualizer", "__end__"
    ] = Field(
        default="retriever",
        description="The next node the Orchestrator has decided to activate",
    )
    user_score: float | None = Field(
        default=None,
        description="The quantitative evaluation of the user's latest answer",
    )
    retriever_empty: bool = Field(
        default=False,
        description="True when a completed text lookup found inadequate evidence.",
    )
    sources_exhausted: bool = Field(
        default=False,
        description="True when both Retriever and Researcher failed this turn (terminal signal for Orchestrator).",
    )
    request_scope: Literal["unclassified", "in_scope", "out_of_scope", "ambiguous"] = (
        Field(
            default="unclassified",
            description="Scope classification for the current user turn.",
        )
    )
    routing_validated: bool = Field(
        default=False,
        description="Whether the current turn has a validated routing decision.",
    )
    retrieval_status: Literal[
        "not_run",
        "adequate",
        "no_tool_call",
        "invalid_model_output",
        "tool_error",
        "no_results",
        "below_threshold",
        "topic_mismatch",
    ] = Field(
        default="not_run",
        description="Deterministic assessment of this turn's local lookup.",
    )
    retrieval_limitation: RetrievalLimitation | None = None

    @classmethod
    def get_literal_values(cls, field_name: str) -> tuple[Any, ...]:
        """Returns the allowed values for a Literal field."""
        if field_name not in cls.model_fields:
            raise AttributeError(f"'{cls.__name__}' has no field '{field_name}'")

        annotation = cls.model_fields[field_name].annotation
        return get_args(annotation)
