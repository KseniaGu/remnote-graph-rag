"""Rehearse the joint Groq role wiring through the socket-denied Reflex submit."""

import asyncio
import json
import os
from contextlib import aclosing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.tools import StructuredTool
from pydantic import SecretStr
from test_application_delivery import fixture_setup
from test_workflow_reliability import (
    AMBIGUITY_CASES,
    CASES,
    FOLLOW_UP,
    GRAPH,
    NOTE,
    QUERY,
    TEXT,
    WEB,
    Case,
    Replay,
    selected_calls,
)

from app.state import AppState
from backend.configs.chat_limits import ChatLimitsSettings
from backend.configs.enums import ModelRoleType
from backend.configs.models import ModelSettings, with_groq_control_roles
from backend.configs.search import KnowledgeGraphSearchSettings
from backend.evaluation.application_delivery import (
    prepare_guarded_reflex_workflow,
    prepared_application_controls,
    run_reflex_task_benchmark,
)
from backend.evaluation.evaluation_reporting import (
    FIXED_ROUTE_EVIDENCE_POLICY,
    content_sha256,
    registered_task_execution,
)
from backend.evaluation.groq_application import (
    GROQ_MODEL,
    GROQ_URL,
    NVIDIA_MODEL,
    NVIDIA_PROVIDER,
    PANEL_FREE_ATTEMPTS,
    PANEL_PAID_ATTEMPTS,
    PANEL_PAID_MAX_USD,
    PANEL_TRIAL_MAX_USD,
    PANEL_TRIALS,
    EvaluationGuardExceeded,
    EvaluationGuardUnavailable,
    GroqApplicationGuard,
)
from backend.evaluation.learner_tasks import (
    GENERATED_BRANCH_POLICY,
    Task,
    Turn,
    load_task_suite,
)
from backend.evaluation.request_guard import EvaluationGuard
from backend.evaluation.task_benchmark import OBSERVATIONS, TaskRun
from backend.utils.chat_limits import ChatLimitService, bind_evaluation_budget
from backend.utils.chat_observations import SubmitObservation
from backend.utils.evaluation_transfer import TransferPolicy
from backend.workflows.agents.factory import AgentsFactory
from backend.workflows.agents.schemas import RoutingDecision
from backend.workflows.agents.tools import (
    WebResearchInput,
    get_subgraphs_to_visualize,
    search_knowledge_base,
)
from backend.workflows.learner import LearnerWorkflow
from scripts import run_wp3d_baseline as app
from scripts import wp4_final_panel
from scripts.wp3d_quota_metadata import _key

LOCAL_ANSWER = "Attention assigns weights to relevant context. A query compares with keys, and those weights control how the corresponding values are combined."
MENTOR = "What does the attention weight tell you?"
POLICY = TransferPolicy(
    b'{"version":"wp3d-transfer-redaction-v1","values":["fixture-denied-source"]}'
)
FIXTURE_CASES = {case.name: case for case in (*CASES, *AMBIGUITY_CASES)}
EPISODES = (
    ("explain-to-map", (FIXTURE_CASES["local_text"], FIXTURE_CASES["graph_valid"])),
    (
        "stuck-quiz",
        (
            Case("quiz", "Quiz me on attention.", route="mentor"),
            Case("continue", "I'm stuck.", route="mentor", scope="ambiguous"),
        ),
    ),
    *(
        (name, (FIXTURE_CASES[name],))
        for name in (
            "clarify-ambiguity",
            "blank_length",
            "malformed",
            "genuine_miss",
            "local_only_miss",
        )
    ),
    ("invalid-route", (Case("invalid-route", route="invalid"),)),
    ("interrupted", (replace(FIXTURE_CASES["local_text"], name="interrupted"),)),
)
EXPECTED = (
    ("answer", [TEXT]),
    ("graph", [GRAPH]),
    ("answer", []),
    ("answer", []),
    ("limitation", []),
    ("limitation", []),
    ("limitation", []),
    ("answer", [TEXT, WEB]),
    ("no_results", [TEXT]),
    ("error", []),
    ("error", [TEXT]),
)


def descriptor_key(label):
    reader, writer = os.pipe()
    with os.fdopen(writer, "wb") as stream:
        stream.write(f"synthetic-{label}-credential\n".encode())
    return SecretStr(_key(reader))


def digest(text):
    return sha256(text.encode()).hexdigest()


def reference_models(key):
    defaults = ModelSettings(_env_file=None)

    def pin(settings):
        return settings.model_copy(update={"model_name": NVIDIA_MODEL, "api_key": key})

    return defaults.model_copy(
        update={
            **{
                name: pin(getattr(defaults, name))
                for name in (
                    "orchestrator",
                    "retriever",
                    "mentor",
                    "analyst",
                )
            },
            "researcher": defaults.researcher.model_copy(
                update={
                    "with_tools": pin(defaults.researcher.with_tools),
                    "structured": pin(defaults.researcher.structured),
                }
            ),
        }
    )


def suite_for(episodes):
    base = load_task_suite()
    ids = {name for name, _ in episodes}
    replacements = [
        Task(
            id=name,
            turns=[
                Turn(
                    id=f"{name}.t{i}",
                    prompt=case.question,
                    modality=case.modality,
                )
                for i, case in enumerate(cases, 1)
            ],
        )
        for name, cases in episodes
    ]
    return base.model_copy(
        update={
            "tasks": [
                *replacements,
                *(task for task in base.tasks if task.id not in ids),
            ]
        }
    )


def sse(payload):
    return f"data: {json.dumps(payload)}\n\n".encode()


def completion(
    identity, content="", *, args=None, finish="stop", stream=False, cost=None
):
    message = {"role": "assistant", "content": content}
    if args:
        message["tool_calls"] = [
            {
                "id": f"call-{i}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            for i, (name, arguments) in enumerate(args)
        ]
        finish = "tool_calls"
    usage = {
        "prompt_tokens": 1120,
        "completion_tokens": 125,
        "total_tokens": 1245,
        "completion_tokens_details": {"reasoning_tokens": 51},
    }
    if cost is not None:
        usage["cost"] = cost
    if stream:
        for index, call in enumerate(message.get("tool_calls", [])):
            call["index"] = index
        chunk = {**identity, "object": "chat.completion.chunk"}
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse(
                {
                    **chunk,
                    "choices": [
                        {"index": 0, "delta": message, "finish_reason": finish}
                    ],
                }
            )
            + sse({**chunk, "choices": [], "usage": usage})
            + b"data: [DONE]\n\n",
        )
    return httpx.Response(
        200,
        json={
            **identity,
            "object": "chat.completion",
            "usage": usage,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        },
    )


class AnalystStream(httpx.AsyncByteStream):
    def __init__(self, identity, useful, interruption=None):
        self.identity = identity
        self.useful = useful
        self.interruption = interruption

    async def __aiter__(self):
        def event(delta, finish=None, **extra):
            payload = {
                **self.identity,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                **extra,
            }
            return sse(payload)

        yield event({"role": "assistant", "reasoning": "Synthetic hidden reasoning."})
        await asyncio.sleep(0.01)
        first, rest = LOCAL_ANSWER.split(". ", 1)
        yield event({"content": first + ". "})
        await asyncio.wait_for(self.useful.wait(), timeout=3)
        if self.interruption == "transport":
            raise RuntimeError("synthetic response interrupted mid-stream")
        if self.interruption == "choice_error":
            yield event(
                {}, "error", error={"code": 502, "message": "synthetic failure"}
            )
        else:
            yield event({"content": rest})
            yield event(
                {},
                "stop",
                usage={
                    "prompt_tokens": 1120,
                    "completion_tokens": 125,
                    "total_tokens": 1245,
                    "cost": 0,
                },
            )
        yield b"data: [DONE]\n\n"


def install_fixtures(monkeypatch, replay):
    text = search_knowledge_base(retriever=object()).model_copy(
        update={
            "func": replay.text,
            "coroutine": replay.text_async,
        }
    )
    graph = get_subgraphs_to_visualize(
        visualizer_pipeline=object(), structured=True
    ).model_copy(update={"func": replay.graph, "coroutine": None})
    monkeypatch.setattr(LearnerWorkflow, "_build_kb_search_tool", lambda _: text)
    monkeypatch.setattr(LearnerWorkflow, "_build_visualizer_tool", lambda _: graph)
    return StructuredTool.from_function(
        replay.web,
        name=WEB,
        description="Deterministic offline fixture.",
        args_schema=WebResearchInput,
    )


def run_arm(
    root,
    monkeypatch,
    *,
    mixed,
    episodes=EPISODES,
    fault=None,
    paid_attempts=30,
    ceiling=Decimal(".10"),
    panel=False,
    final_binding=None,
):
    root.mkdir(mode=0o700)
    replay = Replay.__new__(Replay)
    web = install_fixtures(monkeypatch, replay)
    cases = {
        f"{name}.t{i}": case
        for name, turns in episodes
        for i, case in enumerate(turns, 1)
    }
    suite = suite_for(episodes)
    if panel:
        suite = suite.model_copy(update={"branch_policy": GENERATED_BRANCH_POLICY})
        (root / "index_manifest.json").write_text("{}")

    settings = KnowledgeGraphSearchSettings(
        _env_file=None,
        analyst_retrieval_mode="legacy_vector_context",
        visualizer_retrieval_mode="optimized",
    )
    limits = ChatLimitService(
        ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )
    paths = SimpleNamespace(
        prompts_dir=Path("backend/llm/prompts").resolve(),
        local_storage_dir=root,
    )
    index = SimpleNamespace(
        kg_search_settings=settings,
        path_settings=paths,
        storage_context=SimpleNamespace(
            docstore=SimpleNamespace(get_document=lambda *args, **kwargs: None)
        ),
    )
    or_key, groq_key = descriptor_key("router"), descriptor_key("groq")
    models = reference_models(or_key)
    active = None
    wire = []
    dispatches = {}
    presentation = {}
    useful = None

    def before_submit(submit):
        nonlocal active, useful
        active = submit.turn_id
        replay.case = cases[active]
        replay.dispatched = dispatches[active] = []
        presentation[active] = []
        useful = asyncio.Event()

    original_useful = SubmitObservation.useful

    def observe_useful(self, now, *, answer=False, graph=False):
        original_useful(self, now, answer=answer, graph=graph)
        if not (answer or graph):
            useful.set()

    consume = AppState._consume_workflow

    async def observe_presentation(state, request, admission, events, *args):
        async def watch():
            async with aclosing(events):
                async for event in events:
                    if event.type.value in {"token", "response", "error", "complete"}:
                        presentation[active].append((event.type.value, event.data))
                    yield event

        return await consume(state, request, admission, watch(), *args)

    def reply(request):
        body = json.loads(request.content)
        groq = str(request.url) == GROQ_URL
        if groq:
            assert (
                request.headers["authorization"]
                == "Bearer " + groq_key.get_secret_value()
            )
            assert body["stream"] is False
            match = [
                json.loads(path.read_bytes())
                for path in (root / "paid").glob("*.reserved.json")
            ]
            assert any(
                row["body_sha256"] == sha256(request.content).hexdigest()
                for row in match
            )
            assert all(value == 120 for value in request.extensions["timeout"].values())
            if fault == "interrupted_settlement":
                raise httpx.ReadError("fixture interrupted after dispatch")
            if fault == "redirect":
                return httpx.Response(
                    307, headers={"location": "https://unexpected.test/"}
                )
            if fault == "missing_usage":
                return httpx.Response(
                    200, json={"id": "missing-usage", "model": body["model"]}
                )
        else:
            assert request.url.host == "openrouter.ai"
            assert (
                request.headers["authorization"]
                == "Bearer " + or_key.get_secret_value()
            )
            assert body["provider"]["only"] == [NVIDIA_PROVIDER]
            assert body["provider"]["allow_fallbacks"] is False
        fmt = body.get("response_format", {}).get("json_schema", {}).get("name")
        tools = tuple(entry["function"]["name"] for entry in body.get("tools", []))
        user = body["messages"][-1]["content"]
        if fmt == "RoutingDecision":
            role = "orchestrator"
        elif tools == (TEXT, GRAPH):
            role = "retriever"
        elif tools == (WEB,):
            role = "researcher_with_tools"
        elif fmt == "ResearchResult" or "Here are the search results:" in user:
            role = "researcher_structured"
        elif replay.case.route == "mentor":
            role = "mentor"
        else:
            role = "analyst"
        wire.append((active, role, groq, body))
        assert groq == (mixed and role in {"orchestrator", "retriever"})
        common = {"id": f"fixture-{len(wire)}", "model": body["model"], "created": 1}
        if not groq:
            common.update(provider=NVIDIA_PROVIDER, system_fingerprint="fixture-nvidia")
            if fault == "nvidia_retry" and sum(not row[2] for row in wire) == 1:
                return httpx.Response(
                    503, json={"error": {"message": "synthetic unavailability"}}
                )
            if fault == "wrong_nvidia_response":
                common["provider"] = "unexpected-upstream"
        elif fault == "wrong_response_model":
            common["model"] = "unexpected-model"
        respond = partial(
            completion,
            common,
            stream=body.get("stream", False),
            cost=0.0001 if groq and fault == "nvidia_retry" else None,
        )
        if role == "orchestrator":
            decision = (
                '{"request_scope":"in_scope"}'
                if replay.case.route == "invalid"
                else json.dumps(
                    {
                        "request_scope": replay.case.scope,
                        "next_step": replay.case.route,
                        "reasoning": "Fixture decision.",
                    }
                )
            )
            return respond(decision)
        if role == "retriever":
            msg = selected_calls(replay.case)
            args = [(row["name"], json.dumps(row["args"])) for row in msg.tool_calls]
            args.extend((row["name"], row["args"]) for row in msg.invalid_tool_calls)
            return respond(
                args=args,
                finish=msg.response_metadata.get("finish_reason", "stop"),
            )
        if role == "mentor":
            return respond(MENTOR)
        if role == "researcher_with_tools":
            return respond(args=[(WEB, json.dumps({"topic": QUERY}))])
        if role == "researcher_structured":
            result = replay.research_result().model_dump_json()
            return respond(args=[("ResearchResult", result)])
        assert body["stream"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=AnalystStream(
                common,
                useful,
                "transport"
                if replay.case.name == "interrupted"
                else fault
                if fault == "choice_error"
                else None,
            ),
        )

    transport = httpx.MockTransport(reply)
    monkeypatch.setattr(httpx, "HTTPTransport", lambda **_: transport)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **_: transport)
    with monkeypatch.context() as scoped:
        scoped.setattr(SubmitObservation, "useful", observe_useful)
        scoped.setattr(AppState, "_consume_workflow", observe_presentation)
        if fault == "conflicting_route":
            normalize = LearnerWorkflow._normalize_routing_decision

            def conflict(response, **kwargs):
                assert isinstance(response["parsed"], RoutingDecision)
                assert (
                    json.loads(response["raw"].content)
                    == response["parsed"].model_dump()
                )
                response["parsed"] = response["parsed"].model_copy(
                    update={"next_step": "mentor"}
                )
                return normalize(response, **kwargs)

            scoped.setattr(
                LearnerWorkflow, "_normalize_routing_decision", staticmethod(conflict)
            )
        if fault == "wrong_destination":
            clients = GroqApplicationGuard.qualification_clients

            def change_destination(guard, settings, key):
                sync, client = clients(guard, settings, key)
                if settings.provider == "groq":

                    async def retarget(request):
                        request.url = httpx.URL(
                            "https://unexpected.test/chat/completions"
                        )

                    client.event_hooks["request"].insert(0, retarget)
                return sync, client

            scoped.setattr(
                GroqApplicationGuard, "qualification_clients", change_destination
            )
        if fault == "wrong_nvidia_request_params":
            clients = GroqApplicationGuard.qualification_clients

            def change_sampling(guard, settings, key):
                sync, client = clients(guard, settings, key)
                if settings.provider == "openrouter":

                    async def mutate(request):
                        body = json.loads(request.content)
                        body["top_p"] = 0.123
                        request._content = json.dumps(body).encode()

                    client.event_hooks["request"].insert(0, mutate)
                return sync, client

            scoped.setattr(
                GroqApplicationGuard, "qualification_clients", change_sampling
            )
        quota = {
            "observed_at": datetime.now(UTC).isoformat(),
            "provider": "openrouter",
            "model": NVIDIA_MODEL,
            "remaining_requests": 60,
            "demo_reserve": 20,
            "daily_batch_limit": 40,
        }
        free_path = root / "free.json"
        if mixed:
            models = with_groq_control_roles(models, groq_key)
            approved = {
                (task.id, turn.id): digest(turn.prompt)
                for task in suite.tasks
                if task.id in {name for name, _ in episodes}
                for turn in task.turns
            }
            if fault == "unapproved_submit":
                approved = {
                    name: digest("Different approved prompt.") for name in approved
                }
            if final_binding:
                official, selection = app.suite_selection(list(app.FINAL_PANEL_TASKS))
                approved = {
                    (task.id, turn.id): None
                    for task in official.tasks
                    if task.id in selection["tasks"]
                    for turn in task.turns
                }
            guard = GroqApplicationGuard(
                free_path,
                quota=quota,
                max_attempts=PANEL_FREE_ATTEMPTS if final_binding else 40,
                paid_path=root / "paid",
                paid_attempts=paid_attempts,
                paid_ceiling=ceiling,
                transport=transport,
                panel_grant_sha256=(
                    final_binding[1]
                    if final_binding
                    else digest("fixture panel grant")
                    if panel
                    else None
                ),
                panel_trial=final_binding[0] if final_binding else None,
                expires_at=datetime.now(UTC) + timedelta(minutes=10),
                approved_turns=approved,
                transfer_policy_sha256=POLICY.sha256,
                groq_key_sha256=digest(groq_key.get_secret_value()),
                openrouter_key_sha256=digest(or_key.get_secret_value()),
            )
        else:
            guard = EvaluationGuard(
                free_path, quota=quota, max_attempts=40, fixed_provider=NVIDIA_PROVIDER
            )
        if fault == "wrong_model":
            models.retriever.model_name = "unexpected-model"
        if fault == "wrong_role":
            models.retriever.role = ModelRoleType.analyst
        output = root / "application"
        setup = fixture_setup().model_copy(
            update={
                "task_ids": [name for name, _ in episodes],
                "approved_review_turn_ids": [],
            }
        )

        def prepare(_):
            return prepare_guarded_reflex_workflow(
                limits,
                models_settings=models,
                path_settings=paths,
                storage_settings=None,
                indexer=index,
                web_fixture=web,
                web_fixture_sha256=digest("web-fixture"),
            )

        with guard, bind_evaluation_budget(guard):
            if panel:
                wrapper = prepare(limits)
                controls = prepared_application_controls(wrapper, split_settings=True)
                pinned = content_sha256(
                    ["openrouter", NVIDIA_MODEL, NVIDIA_PROVIDER, None]
                )
                groq = content_sha256(["groq", GROQ_MODEL, GROQ_URL])
                baseline = {
                    "role_serving": {
                        role: {"configured_sha256": value, "observed_sha256": None}
                        for role, value in {
                            "orchestrator": groq,
                            "retriever": groq,
                            "analyst": pinned,
                            "mentor": pinned,
                            "researcher_with_tools": pinned,
                            "researcher_structured": pinned,
                        }.items()
                    },
                    "panel_grant_sha256": guard.panel_grant_sha256,
                    "transfer_policy_sha256": POLICY.sha256,
                    "serving_evidence_policy": FIXED_ROUTE_EVIDENCE_POLICY,
                }
                if final_binding:
                    bindings = wp4_final_panel.role_bindings(wrapper, controls)
                    assert bindings["role_serving"] == baseline["role_serving"]
                    assert (
                        bindings["roles"]["retriever"]["max_completion_tokens"] == 512
                    )
                    assert (
                        bindings["roles"]["orchestrator"]["max_completion_tokens"]
                        == 2048
                    )
                    assert bindings["roles"]["analyst"]["reasoning_settings"] == {
                        "effort": "low"
                    }
                for field in ("model_admission", "retrieval_configuration"):
                    baseline[field] = controls.pop(field)
                setup = setup.model_copy(
                    update={
                        **controls,
                        "synthetic_application": False,
                        "comparison_fixture": fault != "unmarked_fixture",
                        "approved_review_turn_ids": list(cases),
                        "retrieval_diagnostic_turn_ids": [],
                        "baseline_controls": baseline,
                    }
                )
            run_reflex_task_benchmark(
                output,
                setup=setup,
                prepare_workflow=(lambda _: wrapper) if panel else prepare,
                limits=limits,
                private_scratch=root if panel else None,
                retrieval_settings=settings,
                get_document=lambda _: None,
                authorized=True,
                suite=suite,
                before_submit=before_submit,
                transfer_policy=POLICY if mixed and fault != "wrong_policy" else None,
            )
    return (
        TaskRun.model_validate_json((output / OBSERVATIONS).read_bytes()),
        guard,
        wire,
        dispatches,
        presentation,
    )


def test_matched_joint_application(tmp_path, monkeypatch):
    matched = []
    for mixed in (False, True):
        records, guard, wire, dispatches, presentation = run_arm(
            tmp_path / str(mixed), monkeypatch, mixed=mixed
        )
        rows = []
        for record, (outcome, tools) in zip(
            records.observations, EXPECTED, strict=True
        ):
            measurement = record.runtime.provenance["application_measurement"]
            assert measurement["outcome"] == outcome, record.submission.turn_id
            assert dispatches[record.submission.turn_id] == tools
            assert measurement["offsets"]["terminal_delivery"] is not None
            if outcome in {"answer", "graph"}:
                assert (
                    measurement["offsets"]["first_useful_output"]
                    <= measurement["offsets"]["terminal_delivery"]
                )
            rows.append((outcome, tools, record.response and record.response.agent))
        (
            local,
            graph,
            _,
            mentor,
            clarification,
            no_tool,
            invalid_tool,
            fallback,
            denied,
            bad_route,
            interrupted,
        ) = records.observations
        assert local.response.content == LOCAL_ANSWER
        assert (
            local.admitted_response_evidence["sources"][0]["source_id"]
            == NOTE.source_id
        )
        assert graph.artifact.retrieval_queries == [QUERY]
        assert graph.artifact.sources[0].source_id == NOTE.source_id
        assert graph.submission.session_id == local.submission.session_id
        assert graph.submission.input.user_message == FOLLOW_UP
        follow_up = next(
            body
            for turn, role, _, body in wire
            if turn == graph.submission.turn_id and role == "retriever"
        )
        assert "attention" in follow_up["messages"][-1]["content"].lower()
        assert LOCAL_ANSWER in follow_up["messages"][-1]["content"]
        assert mentor.response.agent == "mentor"
        assert MENTOR in str(mentor.submission.input.message_history)
        assert clarification.response.content.endswith("?")
        assert (
            no_tool.runtime.provenance["application_measurement"]["reason"]
            == "no_tool_call"
        )
        assert (
            invalid_tool.runtime.provenance["application_measurement"]["reason"]
            == "invalid_model_output"
        )
        assert fallback.admitted_response_evidence["sources"][0]["kind"] == "web"
        assert denied.response.evidence is None
        assert bad_route.response is None
        assert interrupted.response is None
        assert (
            interrupted.runtime.provenance["application_measurement"]["offsets"][
                "first_useful_output"
            ]
            is not None
        )
        assert local.earlier_responses == []
        analyst_events = presentation[local.submission.turn_id]
        tokens = [data for event, data in analyst_events if event == "token"]
        responses = [data for event, data in analyst_events if event == "response"]
        assert (
            len(tokens) == 2
            and len(responses) == 1
            and analyst_events[-1][0] == "complete"
        )
        assert "".join(token["chunk"] for token in tokens) == LOCAL_ANSWER
        assert {event["response_id"] for event in [*tokens, *responses]} == {
            local.response.response_id
        }
        assert {event["invocation_id"] for event in [*tokens, *responses]} == {
            local.response.invocation_id
        }
        partial_events = presentation[interrupted.submission.turn_id]
        assert [event for event, _ in partial_events] == ["token", "error"]
        partial_measurement = interrupted.runtime.provenance["application_measurement"]
        assert partial_measurement["provider_attempts"] == 3
        assert (
            partial_measurement["offsets"]["first_useful_output"]
            < partial_measurement["offsets"]["terminal_delivery"]
        )
        assert not interrupted.runtime.terminated
        assert guard.attempts == sum(not row[2] for row in wire)
        if mixed:
            assert len(guard.receipts) == sum(row[2] for row in wire) == 18
            assert guard.attempts == 7 and guard.total_attempts == 25
            assert (
                len(guard.provenance()["openrouter_request_sha256"]) == guard.attempts
            )
            assert sum(
                Decimal(row["settled_usd"]) for row in guard.receipts
            ) == Decimal(".0042372")
            assert all(
                row["status"] == "settled"
                and row["cost_source"] == "uncached_tariff_estimate"
                and row["reasoning_tokens"] == 51
                and len(row["body_sha256"]) == 64
                for row in guard.receipts
            )
            assert {row["role"] for row in guard.receipts} == {
                "orchestrator",
                "retriever",
            }
        matched.append(rows)
    assert matched[0] == matched[1]


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_model",
        "wrong_role",
        "wrong_destination",
        "unapproved_submit",
        "wrong_policy",
        "interrupted_settlement",
        "wrong_response_model",
        "wrong_nvidia_response",
        "redirect",
        "missing_usage",
        "attempts",
        "spend",
    ],
)
def test_joint_guard_stops_before_another_dispatch(tmp_path, monkeypatch, fault):
    root = tmp_path / "fault"
    with pytest.raises((EvaluationGuardUnavailable, EvaluationGuardExceeded)):
        run_arm(
            root,
            monkeypatch,
            mixed=True,
            episodes=EPISODES[:1],
            fault=fault,
            paid_attempts=1 if fault == "attempts" else 30,
            ceiling=Decimal(".001") if fault == "spend" else Decimal(".10"),
        )
    paid = root / "paid"
    reserved = [
        json.loads(path.read_bytes()) for path in sorted(paid.glob("*.reserved.json"))
    ]
    settled = list(paid.glob("*.settled.json"))
    if fault in {
        "interrupted_settlement",
        "wrong_response_model",
        "redirect",
        "missing_usage",
    }:
        assert len(reserved) == 1 and not settled
        assert Decimal(reserved[0]["max_usd"]) > 0
    elif fault == "attempts":
        assert len(reserved) == len(settled) == 1
    elif fault == "wrong_nvidia_response":
        assert len(reserved) == len(settled) == 2
    else:
        assert not reserved and not settled
    free = json.loads((root / "free.json").read_bytes())
    assert len(next(iter(free["days"].values()))["reservations"]) == int(
        fault == "wrong_nvidia_response"
    )


def test_conflicting_native_route_never_reaches_retrieval(tmp_path, monkeypatch):
    episodes = (("conflict", (FIXTURE_CASES["local_text"],)),)
    records, guard, wire, dispatches, _ = run_arm(
        tmp_path / "conflict",
        monkeypatch,
        mixed=True,
        episodes=episodes,
        fault="conflicting_route",
    )
    row = records.observations[0]
    assert (
        row.runtime.provenance["application_measurement"]["reason"]
        == "ai_response_invalid"
    )
    assert row.response is None and dispatches[row.submission.turn_id] == []
    assert len(wire) == guard.total_attempts == 1


def test_pinned_workflow_retry_is_charged_to_its_own_lane(tmp_path, monkeypatch):
    episodes = (("retry", (FIXTURE_CASES["local_text"],)),)
    records, guard, wire, _, _ = run_arm(
        tmp_path / "retry",
        monkeypatch,
        mixed=True,
        episodes=episodes,
        fault="nvidia_retry",
    )
    row = records.observations[0]
    assert row.response.content == LOCAL_ANSWER
    assert row.runtime.usage.provider_attempts == guard.total_attempts == len(wire) == 4
    assert guard.attempts == len(guard.receipts) == 2
    assert all(
        receipt["cost_source"] == "provider_reported"
        and receipt["settled_usd"] == "0.0001"
        for receipt in guard.receipts
    )


def test_openrouter_choice_error_does_not_finalize_partial_text(tmp_path, monkeypatch):
    episodes = (("choice-error", (FIXTURE_CASES["local_text"],)),)
    records, guard, _, _, presentation = run_arm(
        tmp_path / "choice-error",
        monkeypatch,
        mixed=True,
        episodes=episodes,
        fault="choice_error",
    )
    row = records.observations[0]
    assert [event for event, _ in presentation[row.submission.turn_id]] == [
        "token",
        "error",
    ]
    assert row.response is None and not row.runtime.terminated
    assert row.runtime.usage.provider_attempts == guard.total_attempts == 3


def test_existing_guard_rejects_mixed_settings(tmp_path):
    key = descriptor_key("unapproved")
    models = with_groq_control_roles(reference_models(key), key)
    quota = {
        "observed_at": datetime.now(UTC).isoformat(),
        "provider": "openrouter",
        "model": NVIDIA_MODEL,
        "remaining_requests": 21,
        "demo_reserve": 20,
        "daily_batch_limit": 1,
    }
    with EvaluationGuard(tmp_path / "free.json", quota=quota, max_attempts=1) as guard:
        with bind_evaluation_budget(guard), pytest.raises(EvaluationGuardUnavailable):
            AgentsFactory.get_llm_by_role(models.orchestrator)
        assert guard.attempts == 0
    with pytest.raises(EvaluationGuardUnavailable):
        AgentsFactory.get_llm_by_role(models.retriever)


def test_socket_denied_final_panel_registration(tmp_path, monkeypatch):
    episodes = (("panel-local", (FIXTURE_CASES["local_text"],)),)
    root = tmp_path / "panel"
    records, guard, wire, _, _ = run_arm(
        root,
        monkeypatch,
        mixed=True,
        episodes=episodes,
        panel=True,
        fault="nvidia_retry",
    )
    output = root / "application"
    manifest, receipt_sha = registered_task_execution(
        output, sha256((output / "runtime_records.jsonl").read_bytes()).hexdigest()
    )
    assert len(receipt_sha) == 64
    assert manifest["comparison_fixture"] is True
    assert manifest["planned_turn_ids"] == ["panel-local.t1"]
    turn = records.observations[0]
    assert turn.population == "generated_response"
    assert turn.response.content == LOCAL_ANSWER
    rows = turn.runtime.provenance["serving_attempts"]
    assert guard.total_attempts == len(rows) == len(wire) == 4
    assert [row["http_status"] for row in rows if row["lane"] == "openrouter"] == [
        503,
        200,
    ]
    paid = turn.runtime.provenance["groq_paid_receipts"]
    assert all(receipt["status"] == "settled" for receipt in paid)
    assert len(paid) == guard.attempts == 2
    assert all(row["body_sha256"] for row in rows if row["lane"] == "openrouter")
    assert all(row["response_id_sha256"] for row in rows if row["http_status"] == 200)


@pytest.mark.parametrize(
    ("fault", "reserved", "settled"),
    [
        ("wrong_destination", 0, 0),
        ("unmarked_fixture", 0, 0),
        ("interrupted_settlement", 1, 0),
        ("wrong_nvidia_request_params", 2, 2),
    ],
)
def test_final_panel_fixture_fails_closed(
    tmp_path, monkeypatch, fault, reserved, settled
):
    root = tmp_path / fault
    with pytest.raises(EvaluationGuardUnavailable):
        run_arm(
            root,
            monkeypatch,
            mixed=True,
            episodes=EPISODES[:1],
            panel=True,
            fault=fault,
        )
    assert len(list((root / "paid").glob("*.reserved.json"))) == reserved
    assert len(list((root / "paid").glob("*.settled.json"))) == settled
    free = json.loads((root / "free.json").read_bytes())
    assert len(next(iter(free["days"].values()))["reservations"]) == 0
    assert not (root / "application" / "manifest.json").exists()


def test_final_panel_release_and_reconciliation(tmp_path, monkeypatch):
    scratch, quota_dir = tmp_path / "scratch", tmp_path / "quota"
    scratch.mkdir(mode=0o700)
    quota_dir.mkdir(mode=0o700)
    key, paid = descriptor_key("router"), descriptor_key("groq")
    key, paid = key.get_secret_value(), paid.get_secret_value()
    now = datetime.now(UTC).replace(hour=12, minute=0, second=0, microsecond=0)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(app, "datetime", Clock)
    plan = {
        "schema_version": app.FINAL_PANEL_PLAN,
        "status": "reviewed",
        "caps": app.CAPS,
        "daily_batch_limit": app.SAME_DAY_ATTEMPTS,
        "descriptive_registration_sha256": app.FINAL_PANEL_DESCRIPTION,
        "recipient_scope_sha256": app.FINAL_PANEL_RECIPIENT,
        "transfer_policy_sha256": POLICY.sha256,
        "workflow_code": {"source_archive_sha256": digest("fixture archive")},
    }
    _, selection = app.suite_selection(list(app.FINAL_PANEL_TASKS))
    plan.update(
        selection=selection,
        capture_turn_ids=selection["turns"],
        diagnostic_turn_ids=list(app.DIAGNOSTIC_TURNS),
    )
    assert app.reviewed_selection(plan)[1:] == (selection, app.FINAL_PANEL_DESCRIPTION)
    with pytest.raises(EvaluationGuardUnavailable):
        app.reviewed_selection(plan | {"capture_turn_ids": selection["turns"][:-1]})

    def save(name, value):
        path = quota_dir / name
        path.write_text(json.dumps(value), encoding="utf-8")
        path.chmod(0o600)
        return path, app.digest(path)

    identity = {
        "key_sha256": digest(key),
        "model": NVIDIA_MODEL,
        "upstream": NVIDIA_PROVIDER,
        "pool_id": "fixture-pool",
        "grant_id": "fixture-grant-01",
    }
    valid_until = (now + timedelta(hours=1)).isoformat()
    evidence_path, evidence = save(
        "nvidia.json",
        {
            "identity": identity,
            "endpoint": app.ENDPOINT,
            "transfer_policy_sha256": POLICY.sha256,
            "transfer_scope": "fixture",
            "verified_at": now.isoformat(),
            "valid_until": valid_until,
            **dict.fromkeys(
                (
                    "fixed_free_route_verified",
                    "all_charges_zero",
                    "data_transfer_approved",
                    "retention_and_training_verified",
                    "documented_limits_reviewed",
                    "advertised_capabilities_reviewed",
                    "evaluation_egress_controls_verified",
                ),
                True,
            ),
        },
    )
    groq_path, groq_sha = save(
        "groq.json",
        {
            "key_sha256": digest(paid),
            "model": GROQ_MODEL,
            "endpoint": GROQ_URL,
            "account_plan": "Developer PayGo",
            "project": "fixture-project",
            "verified_at": now.isoformat(),
            "valid_until": valid_until,
            "rates_usd_per_million": ["0.17", "0.36"],
            "available_usd": "4.15",
            "available_attempts": 180,
            "available_tpm": 250000,
            **dict.fromkeys(
                (
                    "global_zdr",
                    "inference_zdr",
                    "batch_disabled",
                    "fine_tuning_and_lora_disabled",
                    "no_metered_extras",
                    "reasoning_billed_as_completion",
                ),
                True,
            ),
        },
    )
    plan["authorization_evidence"] = evidence
    plan_sha = app.content_sha256(plan)
    ledger = tmp_path / "canonical" / "free.json"
    ledger.parent.mkdir(mode=0o700)
    template = {
        "authorization": app.FINAL_PANEL_AUTHORIZATION,
        "trial": 1,
        "plan_sha256": plan_sha,
        "daily_batch_limit": app.SAME_DAY_ATTEMPTS,
        "transfer_policy_sha256": POLICY.sha256,
        "source_archive_sha256": plan["workflow_code"]["source_archive_sha256"],
        "benchmark_freeze_sha256": selection["contract_sha256"],
        "launcher_sha256": app.digest(Path(app.__file__)),
        "scratch": str(scratch),
        "ledger": str(ledger),
        "starts_at": now.isoformat(),
        "ends_at": valid_until,
        "collection_seconds": 1800,
        "grace_seconds": app.GRACE_SECONDS,
        "spend_usd": str(PANEL_TRIAL_MAX_USD),
        "allowed_attempts": PANEL_FREE_ATTEMPTS,
        "identity": identity,
        "demo_reserve": 20,
        "refresh_files": [],
        "evidence_path": str(evidence_path),
        "evidence_sha256": evidence,
        "initial_quota_sha256": None,
    }
    release = {
        "authorization": app.FINAL_PANEL_AUTHORIZATION,
        "plan_sha256": plan_sha,
        "recipient_scope_sha256": app.FINAL_PANEL_RECIPIENT,
        "max_exposure_usd": "4.15",
        "application_transfer_approved": True,
        "trial_template_sha256": [
            app.content_sha256(template | {"trial": trial}) for trial in PANEL_TRIALS
        ],
        "groq_evidence_path": str(groq_path),
        "groq_evidence_sha256": groq_sha,
    }
    final_grant = template | {"initial_quota_sha256": digest("dummy quota receipt")}
    grant_path, grant_sha = save("grant.json", final_grant)
    release_path, release_sha = save("release.json", release)
    args = SimpleNamespace(
        grant=grant_path,
        grant_sha256=grant_sha,
        scratch=scratch,
        panel_release=release_path,
        panel_release_sha256=release_sha,
    )
    assert app.verified_grant(args, plan, plan_sha, selection, key)[0] == final_grant
    assert args.panel_binding == (release_sha, digest(paid))
    wp4_final_panel.verify_descriptor(paid, args.panel_binding[1])
    with pytest.raises(EvaluationGuardUnavailable, match="descriptor"):
        wp4_final_panel.verify_descriptor("other dummy", args.panel_binding[1])
    _, args.panel_release_sha256 = save(
        "release.json", release | {"max_exposure_usd": "4.16"}
    )
    with pytest.raises(EvaluationGuardUnavailable, match="release or trial"):
        app.verified_grant(args, plan, plan_sha, selection, key)
    _, args.panel_release_sha256 = save("release.json", release)
    _, args.grant_sha256 = save("grant.json", final_grant | {"trial": 4})
    with pytest.raises(EvaluationGuardUnavailable, match="release or trial"):
        app.verified_grant(args, plan, plan_sha, selection, key)

    assert PANEL_TRIAL_MAX_USD * len(PANEL_TRIALS) == Decimal("4.14351360")
    assert PANEL_TRIAL_MAX_USD * len(PANEL_TRIALS) <= PANEL_PAID_MAX_USD
    with pytest.raises(EvaluationGuardUnavailable, match="preceding"):
        wp4_final_panel.admission(ledger, 2, release_sha)
    marker = wp4_final_panel.admission(ledger, 1, release_sha)
    app.claim_grant(ledger, marker, release_sha)
    with pytest.raises(EvaluationGuardUnavailable, match="already claimed"):
        wp4_final_panel.admission(ledger, 1, release_sha)

    episodes = (("local-explanation", (FIXTURE_CASES["local_text"],)),)
    options = {
        "mixed": True,
        "panel": True,
        "episodes": episodes,
        "final_binding": (1, grant_sha),
        "ceiling": PANEL_TRIAL_MAX_USD,
        "paid_attempts": PANEL_PAID_ATTEMPTS,
    }
    root = tmp_path / "registered"
    _, guard, _, _, _ = run_arm(root, monkeypatch, **options, fault="nvidia_retry")
    output = root / "application"
    manifest, receipt_sha = registered_task_execution(
        output, sha256((output / "runtime_records.jsonl").read_bytes()).hexdigest()
    )
    assert len(receipt_sha) == 64 and manifest["comparison_fixture"] is True
    assert manifest["baseline_controls"]["panel_grant_sha256"] == grant_sha
    assert guard.attempts == len(guard.receipts) == 2
    assert all(receipt["status"] == "settled" for receipt in guard.receipts)
    app.claim_grant(ledger, f"{marker}-reconciled", release_sha)
    assert wp4_final_panel.admission(ledger, 2, release_sha) == "wp4-final-panel-2"

    root = tmp_path / "uncertain"
    with pytest.raises(EvaluationGuardUnavailable):
        run_arm(root, monkeypatch, **options, fault="interrupted_settlement")
    reserves = list((root / "paid").glob("*.reserved.json"))
    assert len(reserves) == 1
    assert Decimal(json.loads(reserves[0].read_bytes())["max_usd"]) > 0
    assert not list((root / "paid").glob("*.settled.json"))
    assert not (root / "application" / "manifest.json").exists()
