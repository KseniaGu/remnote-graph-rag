"""Versioned learner tasks and scoring at the finalized presentation boundary."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field, JsonValue, ValidationError, model_validator

from backend.configs.constants import RETRIEVER_FAILURE_REASONS
from backend.evaluation.runtime_evaluation import (
    CheckResult,
    GraphObservation,
    RuntimeExpectations,
    RuntimeRecord,
    RuntimeScenario,
    ScenarioInput,
    StrictModel,
    ToolObservation,
    load_runtime_scenarios,
    score_runtime_record,
)
from backend.utils.session_memory import summarize_older_messages, workflow_history
from backend.workflows.presentation import (
    GraphArtifact,
    GraphEdge,
    Identity,
    Message,
    ResponseSource,
)

CASE_DIR = Path(__file__).parent / "cases" / "tasks"
SCENARIOS = Path(__file__).parent / "cases" / "runtime" / "scenarios.json"
Population = Literal["scripted_benchmark", "fault_injection", "generated_response"]
Verdict = Literal["pass", "fail", "unscorable"]
ArchitectureConcept = Literal["mamba", "state_space", "sequence_model", "selective_ssm"]
GENERATED_BRANCH_POLICY = "prior-delivery-v5"

_MAMBA_ALIASES = {
    "mamba": {"mamba"},
    "state_space": {"state space model", "state space models"},
    "sequence_model": {"sequence model", "sequence models"},
    "selective_ssm": {"selective ssm", "selective state space model"},
}
_MAMBA_RELATIONSHIPS = (
    ("mamba_state_space_edge", "IS_A", "state_space"),
    ("mamba_sequence_model_edge", "IS_A", "sequence_model"),
    ("supported_alternative_edge", "PROPOSES", "selective_ssm"),
)


class Reference(StrictModel):
    source: ResponseSource
    statements: list[str] = Field(default_factory=list)
    edges: list[tuple[str, str, str]] = Field(default_factory=list)


class Branch(StrictModel):
    id: str
    from_output: Literal[
        "response",
        "artifact",
        "supported_relationship",
        "verified_absence",
        "failed_delivery",
    ]
    match: str = ".+"
    prompt: str
    referent: str = ""
    required: dict[str, str] = Field(default_factory=dict)
    edge: tuple[str, str, str] | None = None
    requires_obtained_web_evidence: bool = False
    sources: list[str] | None = None
    permitted_statements: list[str] = Field(default_factory=list)


class QualifiedQuery(StrictModel):
    tool: str
    worker: str
    argument: str
    terms: list[str] = Field(min_length=1)


class Turn(StrictModel):
    id: str
    prompt: str | None = None
    branches: list[Branch] = Field(default_factory=list)
    scenario: str | None = None
    runtime: dict = Field(default_factory=dict)
    modality: Literal["text", "graph"]
    required: dict[str, str] = Field(default_factory=dict)
    critical: dict[str, str] = Field(default_factory=dict)
    recovery: str | None = None
    anchors: list[str] = Field(default_factory=list)
    required_edges: list[tuple[str, str, str]] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    qualified_queries: list[QualifiedQuery] = Field(default_factory=list)
    local_miss: bool = False
    verified_absence: Literal["fail", "unscorable"] = "fail"


class Task(StrictModel):
    id: str
    turns: list[Turn]


class TaskSuite(StrictModel):
    version: Literal["learner-tasks-v1"]
    branch_policy: Literal[
        "prior-delivery-v3", "prior-delivery-v4", "prior-delivery-v5"
    ]
    references: dict[str, Reference]
    tasks: list[Task]
    mamba_concept_ids: dict[ArchitectureConcept, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    mamba_concept_snapshot: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_plan(self) -> TaskSuite:
        if bool(self.mamba_concept_ids) != bool(self.mamba_concept_snapshot) or (
            self.mamba_concept_ids
            and (
                self.branch_policy != GENERATED_BRANCH_POLICY
                or any(not value.strip() for value in self.mamba_concept_ids.values())
                or len(set(self.mamba_concept_ids.values()))
                != len(self.mamba_concept_ids)
            )
        ):
            raise ValueError(
                "invalid snapshot concept identities for the branch policy"
            )
        turns = [turn for task in self.tasks for turn in task.turns]
        if sorted(len(task.turns) for task in self.tasks) != [1] * 8 + [3] * 4:
            raise ValueError("expected eight single turns and four three-turn episodes")
        if (
            len({task.id for task in self.tasks}) != 12
            or len({t.id for t in turns}) != 20
        ):
            raise ValueError("task and turn identifiers must be unique")
        if any(ref.source.source_id != key for key, ref in self.references.items()):
            raise ValueError("reference does not match source identity")
        for task in self.tasks:
            for index, turn in enumerate(task.turns):
                if index == 0 and (not turn.prompt or turn.branches):
                    raise ValueError("first turn requires a fixed prompt")
                if index and (turn.prompt is not None or not turn.branches):
                    raise ValueError("follow-ups require an observed-delivery branch")
                if not set(turn.sources) <= self.references.keys():
                    raise ValueError("unknown reference in task contract")
                if any(
                    branch.sources is not None
                    and not set(branch.sources) <= set(turn.sources)
                    for branch in turn.branches
                ):
                    raise ValueError("branch source is outside the turn contract")
                if len({branch.id for branch in turn.branches}) != len(turn.branches):
                    raise ValueError("duplicate branch identity")
                if any(
                    branch.edge and branch.from_output != "artifact"
                    for branch in turn.branches
                ):
                    raise ValueError("branch edge requires an artifact")
                for pattern in [
                    *turn.required.values(),
                    *turn.critical.values(),
                    *(branch.match for branch in turn.branches),
                    *(
                        pattern
                        for branch in turn.branches
                        for pattern in branch.required.values()
                    ),
                    *([turn.recovery] if turn.recovery else []),
                ]:
                    re.compile(pattern)
        return self


def load_task_suite() -> TaskSuite:
    return TaskSuite.model_validate_json((CASE_DIR / "contracts.json").read_bytes())


def runtime_scenarios(suite: TaskSuite) -> dict[str, RuntimeExpectations]:
    originals = {
        scenario.id: scenario for scenario in load_runtime_scenarios(SCENARIOS)
    }
    expectations = {}
    for task in suite.tasks:
        for turn in task.turns:
            inherited = (
                originals[turn.scenario].expectations.model_dump()
                if turn.scenario
                else {}
            )
            merged = {**inherited, **turn.runtime}
            # The learner rubric checks delivery. The graph runner's nominal
            # modality and fallback reconstruction cannot establish delivery.
            merged.update(requested_modality=None, final_response_required=None)
            merged["forbidden_failure_types"] = [
                code
                for code in merged.get("forbidden_failure_types", [])
                if code != "model_output_truncated"
            ]
            expectations[turn.id] = RuntimeExpectations.model_validate(merged)
    return expectations


class Submission(StrictModel):
    task_id: str
    turn_id: str
    session_id: Identity
    presentation_turn_id: Identity
    thread_id: Identity
    input: ScenarioInput
    branch: str
    referent: str = ""
    source_response_id: Identity | None = None
    source_artifact_id: Identity | None = None
    source_turn_id: Identity | None = None


class Observation(StrictModel):
    submission: Submission
    population: Population
    runtime: RuntimeRecord
    delivery_capture: Literal["captured", "unavailable"]
    local_result_count: int | None = Field(default=None, ge=0, strict=True)
    local_result_relevance: Literal["unrelated", "insufficient", "adequate"] | None = (
        None
    )
    response: Message | None = None
    artifact: GraphArtifact | None = None
    grounding: JsonValue = None
    earlier_responses: list[Message] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    earlier_artifacts: list[GraphArtifact] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    admitted_response_evidence: dict[str, JsonValue] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    private_review: dict[str, JsonValue] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def bind_observation(self) -> Observation:
        submission = self.submission
        if (
            self.runtime.scenario_id != submission.turn_id
            or self.runtime.run_id != submission.thread_id
            or self.runtime.input != submission.input
            or self.runtime.scenario_version != 1
            or (
                self.population == "generated_response"
                and self.runtime.source_mode != "controlled_live"
            )
            or (
                self.population == "scripted_benchmark"
                and self.runtime.source_mode != "scripted"
            )
        ):
            raise ValueError("runtime observation does not match submitted turn")
        responses = [*self.earlier_responses, self.response]
        artifacts = [*self.earlier_artifacts, self.artifact]
        for delivery in (*responses, *artifacts):
            if delivery and (delivery.session_id, delivery.turn_id) != (
                submission.session_id,
                submission.presentation_turn_id,
            ):
                raise ValueError("delivery belongs to a different turn or session")
        if any(response and response.role != "assistant" for response in responses):
            raise ValueError("response was not finalized by the assistant")
        if self.delivery_capture == "unavailable" and any((*responses, *artifacts)):
            raise ValueError("delivery conflicts with unavailable capture")
        return self


class ClaimGrade(StrictModel):
    statement: str
    source_ids: list[str]
    verdict: Literal["supported", "unsupported"]


class GroundingGrade(StrictModel):
    status: Literal["graded", "transport_failed"]
    response_id: Identity
    response_sha256: str
    evidence_sha256: str
    claims: list[ClaimGrade]


class LearnerCheck(CheckResult):
    basis: Literal["native_execution", "presentation", "scripted_semantics"]


class TurnResult(StrictModel):
    task_id: str
    turn_id: str
    branch: str
    population: Population
    verdict: Verdict
    checks: list[LearnerCheck]
    native_metrics: dict[str, int | float | str | bool | None] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


def graph_relationships(artifact: GraphArtifact) -> list[tuple[str, str, str]]:
    labels = {node.id: node.label for node in artifact.nodes}
    return [
        (labels[edge.source], edge.predicate, labels[edge.target])
        for edge in artifact.edges
    ]


def supported_relationships(
    suite: TaskSuite, allowed: list[str], artifact: GraphArtifact
) -> list[tuple[str, str, str]]:
    sources = {
        source.source_id
        for source in artifact.sources
        if source.source_id in allowed
        and source == suite.references[source.source_id].source
    }
    return [
        relationship
        for edge, relationship in zip(
            artifact.edges, graph_relationships(artifact), strict=True
        )
        if not edge.synthetic
        and edge.evidence_source_ids
        and all(
            key in sources and relationship in suite.references[key].edges
            for key in edge.evidence_source_ids
        )
    ]


def _delivered_anchor_relationships(
    artifact: GraphArtifact, anchors: list[str]
) -> list[tuple[str, str, str]]:
    anchor_labels = {label.casefold() for label in anchors}
    return [
        (head, predicate, tail)
        for edge, (head, predicate, tail) in zip(
            artifact.edges, graph_relationships(artifact), strict=True
        )
        if not edge.synthetic
        and (head.casefold() in anchor_labels or tail.casefold() in anchor_labels)
    ]


def _mamba_architecture_edge(
    suite: TaskSuite, artifact: GraphArtifact
) -> tuple[str, tuple[str, str, str] | None]:
    labels = {node.id: node.label for node in artifact.nodes}
    normalized = {
        key: " ".join(re.sub(r"[-_]", " ", label.casefold()).split())
        for key, label in labels.items()
    }
    concepts = {identity: key for key, identity in suite.mamba_concept_ids.items()}

    def matches(identity: str, key: str) -> bool:
        if identity in concepts:
            return concepts[identity] == key
        return normalized[identity] in _MAMBA_ALIASES[key]

    def edge_order(edge: GraphEdge):
        return (
            edge.source not in concepts,
            edge.target not in concepts,
            edge.source,
            edge.target,
            edge.relation_id or "",
            edge.id,
        )

    outgoing = [
        edge
        for edge in artifact.edges
        if not edge.synthetic and matches(edge.source, "mamba")
    ]
    for branch, predicate, target in _MAMBA_RELATIONSHIPS:
        edge = min(
            (
                edge
                for edge in outgoing
                if edge.predicate == predicate and matches(edge.target, target)
            ),
            key=edge_order,
            default=None,
        )
        if edge is not None:
            return branch, (labels[edge.source], edge.predicate, labels[edge.target])
    return "missing_edge", None


def obtained_web_evidence_status(
    suite: TaskSuite,
    turn: Turn,
    record: RuntimeRecord,
    expectations: RuntimeExpectations,
) -> Literal["pass", "fail", "not_observed"]:
    """Match a captured result on the same qualified call that obtained it."""
    sources = {key: suite.references[key].source for key in turn.sources}
    calls = [tool for tool in record.tools if tool.name == "deep_web_research"]
    unavailable = not calls
    mismatched = False
    for call in calls:
        if call.status != "success" or call.node not in {"", "researcher"}:
            continue
        if not research_query_is_qualified(turn, call, expectations):
            continue
        if not call.node or not call.bounded_evidence:
            unavailable = True
            continue
        if any(
            evidence.kind == "web_result"
            and (source := sources.get(evidence.evidence_id)) is not None
            and source.kind == "web"
            and bool(source.excerpt)
            and evidence.excerpt == source.excerpt
            for evidence in call.bounded_evidence
        ):
            return "pass"
        mismatched = True
    return "not_observed" if unavailable and not mismatched else "fail"


def research_query_is_qualified(
    turn: Turn, call: ToolObservation, expectations: RuntimeExpectations
) -> bool:
    def has_term(value: str, term: str) -> bool:
        return bool(re.search(rf"\b{re.escape(term.casefold())}\b", value))

    if not isinstance(call.arguments.get("topic"), str):
        return False
    for rule in expectations.tool_arguments:
        if rule.tool != call.name:
            continue
        argument = call.arguments.get(rule.argument)
        if not isinstance(argument, str):
            return False
        value = " ".join(argument.casefold().split())

        if (
            not all(has_term(value, term) for term in rule.required_terms_all)
            or (
                rule.required_terms_any
                and not any(has_term(value, term) for term in rule.required_terms_any)
            )
            or any(term.casefold() in value for term in rule.forbidden_terms)
            or any(term.casefold() == value for term in rule.forbidden_exact_values)
        ):
            return False
    return all(
        qualified_query_status(rule, [call]) != "fail"
        for rule in turn.qualified_queries
        if rule.tool == call.name
    )


def delivery_error(observation: Observation) -> bool:
    return (
        observation.runtime.output_modality == "error"
        or observation.runtime.trace_status in {"error", "failed"}
    )


def make_submission(
    suite: TaskSuite,
    task: Task,
    turn: Turn,
    messages: list[Message],
    prior: Observation | None,
    session_id: str | None,
    *,
    identities: Submission | None = None,
) -> Submission | None:
    """Select a follow-up using captured delivery and build production-style history."""
    branch_id, referent = "initial", ""
    source = {}
    prompt = turn.prompt
    if prior is not None:
        if prior.delivery_capture == "unavailable":
            return None
        response = prior.response.content if prior.response else ""
        artifact = prior.artifact
        generated_map = (
            prior.population == "generated_response"
            and task.id == "explain-to-map"
            and prior.submission.turn_id == "explain-to-map.t2"
            and turn.id == "explain-to-map.t3"
        )
        use_delivered_graph = (
            generated_map and suite.branch_policy == "prior-delivery-v4"
        )
        reviewed_map = (
            generated_map
            and suite.branch_policy == GENERATED_BRANCH_POLICY
            and artifact is not None
        )
        if reviewed_map:
            selected_branch, selected_edge = _mamba_architecture_edge(suite, artifact)
            relationships = [selected_edge] if selected_edge else []
        elif artifact is None:
            relationships = []
        elif use_delivered_graph:
            relationships = _delivered_anchor_relationships(
                artifact, task.turns[1].anchors
            )
        else:
            relationships = supported_relationships(suite, turn.sources, artifact)
        absent = not response.strip() and artifact is None
        for branch in turn.branches:
            if reviewed_map:
                if branch.id != selected_branch:
                    continue
            elif branch.edge and branch.edge not in relationships:
                continue
            if branch.from_output == "supported_relationship":
                if not relationships:
                    continue
            elif branch.from_output == "failed_delivery":
                if not (absent or delivery_error(prior)):
                    continue
            elif branch.from_output == "verified_absence":
                if not absent or (
                    branch.match
                    and not re.search(
                        branch.match, prior.submission.referent, re.IGNORECASE
                    )
                ):
                    continue
            elif branch.from_output == "artifact" and (
                use_delivered_graph or reviewed_map
            ):
                if artifact is None:
                    continue
            else:
                value = (
                    response
                    if branch.from_output == "response"
                    else (
                        "\n".join(
                            [artifact.title, *(node.label for node in artifact.nodes)]
                        )
                        if artifact
                        else ""
                    )
                )
                if not value.strip() or not re.search(
                    branch.match, value, re.IGNORECASE
                ):
                    continue
            if branch.requires_obtained_web_evidence:
                origin = next(
                    item for item in task.turns if item.id == prior.submission.turn_id
                )
                if (
                    obtained_web_evidence_status(
                        suite,
                        origin,
                        prior.runtime,
                        runtime_scenarios(suite)[origin.id],
                    )
                    != "pass"
                ):
                    continue
            prompt, branch_id, referent = branch.prompt, branch.id, branch.referent
            if branch.from_output == "supported_relationship":
                head, predicate, tail = relationships[0]
                prompt = prompt.format(head=head, predicate=predicate, tail=tail)
                referent = " → ".join((head, predicate, tail))
            if reviewed_map:
                if selected_edge is None:
                    prompt = "How does Mamba relate to state-space models?"
                else:
                    referent = " → ".join(selected_edge)
            if referent == "{prior_referent}":
                referent = prior.submission.referent
            source = {"source_turn_id": prior.submission.presentation_turn_id}
            if branch.from_output == "response":
                source["source_response_id"] = prior.response.response_id
            if branch.from_output in {"artifact", "supported_relationship"}:
                source["source_artifact_id"] = artifact.artifact_id
            break
    if prompt is None:
        return None
    return Submission(
        task_id=task.id,
        turn_id=turn.id,
        session_id=session_id or str(uuid4()),
        presentation_turn_id=identities.presentation_turn_id
        if identities
        else str(uuid4()),
        thread_id=identities.thread_id if identities else str(uuid4()),
        input=ScenarioInput(
            user_message=prompt,
            message_history=workflow_history(messages),
            session_summary=summarize_older_messages(messages, prompt),
        ),
        branch=branch_id,
        referent=referent,
        **source,
    )


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def response_statements(response: Message) -> list[str]:
    return [line.strip() for line in response.content.splitlines() if line.strip()]


def text_grounding(
    suite: TaskSuite, turn: Turn, observation: Observation, allowed_sources: list[str]
) -> tuple[str, str]:
    response = observation.response
    if response is None or response.evidence is None:
        return "not_observed", "response_evidence_unavailable"
    sources = {item.source_id: item for item in response.evidence.sources}
    if not sources:
        return _absence(turn), "verified_empty_response_evidence"
    if len(sources) != len(response.evidence.sources) or any(
        key not in allowed_sources or item != suite.references[key].source
        for key, item in sources.items()
    ):
        return "fail", "response_sources_outside_reference"
    try:
        grade = GroundingGrade.model_validate(observation.grounding)
    except ValidationError:
        return "not_observed", "missing_or_invalid_grade"
    if grade.status != "graded":
        return "not_observed", "grade_transport_failed"
    if (
        grade.response_id != response.response_id
        or grade.response_sha256 != text_digest(response.content)
        or grade.evidence_sha256 != text_digest(response.evidence.model_dump_json())
        or not grade.claims
        or [item.statement for item in grade.claims] != response_statements(response)
    ):
        return "not_observed", "grade_unbound_or_incomplete"
    for claim in grade.claims:
        if (
            claim.verdict == "unsupported"
            or not claim.source_ids
            or any(
                key not in sources
                or claim.statement not in suite.references[key].statements
                for key in claim.source_ids
            )
        ):
            return "fail", "unsupported_response_claim"
    return "pass", "all_response_claims_supported"


def _absence(turn: Turn) -> str:
    return "fail" if turn.verified_absence == "fail" else "not_observed"


def qualified_query_status(rule: QualifiedQuery, tools: list[ToolObservation]) -> str:
    """Require a successful correctly owned dispatch with the terms in one query."""
    calls = [tool for tool in tools if tool.name == rule.tool]
    if not calls:
        return "not_observed"
    terms = [
        re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE) for term in rule.terms
    ]
    missing_owner = False
    for call in calls:
        if call.node and call.node != rule.worker:
            return "fail"
        missing_owner |= not call.node
        value = call.arguments.get(rule.argument)
        queries = value if isinstance(value, list) else [value]
        if not any(
            isinstance(query, str)
            and all(term.search(" ".join(query.split())) for term in terms)
            for query in queries
        ):
            return "fail"
    if not any(call.status == "success" for call in calls):
        return "fail"
    return "not_observed" if missing_owner else "pass"


def score_turn(
    suite: TaskSuite,
    turn: Turn,
    observation: Observation,
    expectations: RuntimeExpectations | None = None,
) -> TurnResult:
    submission, response, artifact = (
        observation.submission,
        observation.response,
        observation.artifact,
    )
    branch = next(
        (branch for branch in turn.branches if branch.id == submission.branch), None
    )
    allowed_sources = (
        branch.sources if branch and branch.sources is not None else turn.sources
    )
    must_have = {**turn.required, **(branch.required if branch else {})}
    captured = observation.delivery_capture == "captured"
    text = response.content.strip() if response else ""
    modality = "graph" if artifact else ("text" if text else "none")
    nodes = artifact.nodes if artifact else []
    edges = graph_relationships(artifact) if artifact else []
    record = observation.runtime.model_copy(
        update={
            "graph": GraphObservation(
                artifact_count=int(artifact is not None),
                node_ids=[node.id for node in nodes],
                edges=edges,
                capture_status="captured" if captured else "unavailable",
            ),
        }
    )
    expectations = expectations or runtime_scenarios(suite)[turn.id]
    scenario = RuntimeScenario(
        id=turn.id,
        review_status="provisional_needs_review",
        description="Learner task",
        input=submission.input,
        expectations=expectations,
    )
    checks = []
    advisory_checks = {
        "worker_sequence",
        "worker_steps",
        "basic_loop_detector",
        "one_tool_per_worker",
    }
    native = score_runtime_record(scenario, record)
    for check in native.checks:
        status = check.status
        if (
            check.dimension == "graph"
            and not artifact
            and (not captured or _absence(turn) == "not_observed")
        ):
            status = "not_observed"
        # Native reasons can contain tool arguments and private source identities.
        checks.append(
            LearnerCheck(
                name=check.name,
                dimension=check.dimension,
                status=status,
                reason=f"native_{check.name}",
                basis="presentation"
                if check.dimension == "graph"
                else "native_execution",
                gating=check.gating and check.name not in advisory_checks,
            )
        )

    def add(
        dimension, name, status, reason=None, *, basis="scripted_semantics", gating=True
    ):
        if (
            observation.population == "generated_response"
            and basis == "scripted_semantics"
        ):
            status, reason = "not_observed", "requires_reviewed_semantic_assessment"
        checks.append(
            LearnerCheck(
                dimension=dimension,
                name=name,
                status=status,
                reason=reason or name,
                basis=basis,
                gating=gating,
            )
        )

    def matches(pattern):
        return bool(re.search(pattern, text, re.I))

    local_tool_names = {"search_knowledge_base", "get_subgraphs_to_visualize"}
    for rule in turn.qualified_queries:
        add(
            "tools",
            f"qualified_{rule.tool}",
            qualified_query_status(rule, record.tools),
            basis="native_execution",
        )
    if "deep_web_research" in expectations.required_tools:
        add(
            "tools",
            "obtained_web_evidence",
            obtained_web_evidence_status(suite, turn, record, expectations),
            basis="native_execution",
        )
    if turn.local_miss:
        eligible_tools = local_tool_names.intersection(expectations.required_tools)
        local_tools = [tool for tool in record.tools if tool.name in eligible_tools]
        completed = any(tool.status == "success" for tool in local_tools)
        add(
            "retrieval",
            "local_lookup_succeeded",
            "pass" if completed else "fail",
            basis="native_execution",
        )
        count = observation.local_result_count
        relevance = observation.local_result_relevance
        has_evidence = any(
            tool.status == "success" and (tool.evidence_ids or tool.bounded_evidence)
            for tool in local_tools
        )
        if completed and count == 0:
            add(
                "retrieval",
                "verified_empty_local_result",
                "fail" if has_evidence or relevance is not None else "pass",
                basis="native_execution",
            )
        elif completed:
            status = "not_observed"
            if relevance and (has_evidence or count):
                status = "fail" if relevance == "adequate" else "pass"
            add(
                "retrieval",
                "reviewed_local_evidence_gap",
                status,
                f"{relevance}_local_results"
                if relevance
                else "local_relevance_unavailable",
            )
        if "deep_web_research" in expectations.required_tools:
            first = next(
                (
                    tool.name
                    for tool in record.tools
                    if tool.name == "deep_web_research"
                    or (tool.name in eligible_tools and tool.status == "success")
                ),
                None,
            )
            add(
                "retrieval",
                "local_lookup_before_web",
                "pass" if first in eligible_tools else "fail",
                basis="native_execution",
            )
    if any(
        tool.name in local_tool_names - set(expectations.required_tools)
        for tool in record.tools
    ):
        add(
            "efficiency",
            "optional_local_lookup",
            "not_observed",
            "lookup_justification_requires_review",
            basis="native_execution",
            gating=False,
        )
    if len(set(record.worker_sequence)) < len(record.worker_sequence):
        add(
            "efficiency",
            "repeated_worker_invocation",
            "fail",
            basis="native_execution",
            gating=False,
        )
    if any(item.code == "model_output_truncated" for item in record.failures):
        add(
            "reliability",
            "model_output_truncated",
            "fail",
            basis="native_execution",
            gating=False,
        )

    missing = _absence(turn) if captured else "not_observed"
    add(
        "delivery",
        "required_modality",
        "pass" if modality == turn.modality else missing,
        basis="presentation",
    )
    if delivery_error(observation):
        add("delivery", "terminal_delivery_error", "fail", basis="presentation")
    elif captured and response and response.agent == "system":
        measurement = record.provenance.get("application_measurement")
        if isinstance(measurement, dict) and measurement.get("outcome") == "limitation":
            reason = measurement.get("reason")
            if isinstance(reason, str) and reason in RETRIEVER_FAILURE_REASONS:
                add(
                    "delivery",
                    "retrieval_failure_notice",
                    "fail",
                    reason,
                    basis="presentation",
                )
    if branch and branch.permitted_statements:
        statements = response_statements(response) if response else []
        add(
            "grounding",
            "evidence_limit_only",
            ("pass" if set(statements) <= set(branch.permitted_statements) else "fail")
            if statements
            else missing,
        )
    for name, pattern in must_have.items():
        add(
            "must_have",
            name,
            ("pass" if matches(pattern) else "fail") if text else missing,
        )
    for name, pattern in turn.critical.items():
        add(
            "critical_error",
            name,
            ("fail" if matches(pattern) else "pass") if text else missing,
        )
    if turn.recovery:
        add(
            "recovery",
            "appropriate_next_step",
            ("pass" if matches(turn.recovery) else "fail") if text else missing,
        )
    if turn.anchors:
        labels = {node.label for node in nodes}
        anchors = set(turn.anchors)
        add(
            "must_have",
            "graph_anchors",
            ("pass" if anchors <= labels else "fail") if artifact else missing,
            basis="presentation",
        )
    if turn.required_edges:
        required_edges = set(turn.required_edges)
        add(
            "must_have",
            "graph_required_edges",
            ("pass" if required_edges <= set(edges) else "fail")
            if artifact
            else missing,
            basis="presentation",
        )
    if allowed_sources and turn.modality == "text":
        status, reason = (
            text_grounding(suite, turn, observation, allowed_sources)
            if text
            else (missing, "response_unavailable")
        )
        add("grounding", "response_claims", status, reason)
    if allowed_sources and turn.modality == "graph":
        sources = (
            {source.source_id: source for source in artifact.sources}
            if artifact
            else {}
        )
        if not sources:
            status = missing
        else:
            valid_sources = all(
                key in allowed_sources and source == suite.references[key].source
                for key, source in sources.items()
            )
            status = (
                "pass"
                if valid_sources
                and edges
                and len(supported_relationships(suite, allowed_sources, artifact))
                == len(edges)
                else "fail"
            )
        add("grounding", "graph_edge_support", status)

    gating = {item.status for item in checks if item.gating}
    verdict = (
        "fail"
        if "fail" in gating
        else ("unscorable" if "not_observed" in gating else "pass")
    )
    return TurnResult(
        task_id=submission.task_id,
        turn_id=turn.id,
        branch=submission.branch,
        population=observation.population,
        verdict=verdict,
        checks=checks,
        native_metrics=native.metrics
        if observation.runtime.source_mode == "controlled_live"
        else None,
    )
