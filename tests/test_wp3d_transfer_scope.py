"""Verify evaluation transfer masking without real credentials or inference."""

import json

import pytest

ADDRESS = "fixture.person@example.invalid"
PRIVATE_PATH = "/home/fixture-user/private/course.md"


def test_exact_mask_survives_wrapping_escaping_and_clipping():
    from backend.utils.evaluation_transfer import (
        TransferPolicy,
        bind_transfer_policy,
        redact,
        redact_prefix,
    )

    policy = TransferPolicy(
        json.dumps(
            {"version": "wp3d-transfer-redaction-v1", "values": [ADDRESS, PRIVATE_PATH]}
        ).encode()
    )
    safe = "ML example: test@example.org, /usr/bin/python, https://arxiv.org/abs/1706.03762"
    with bind_transfer_policy(policy):
        for variant in (
            ADDRESS,
            ADDRESS.replace("@", "%40"),
            ADDRESS.replace("@", "&#64;"),
            ADDRESS.replace("@", "\n @"),
            ADDRESS.replace(".", r"\u002e"),
            PRIVATE_PATH,
            PRIVATE_PATH.replace("/", r"\/"),
        ):
            masked = redact(variant)
            assert len(masked) == len(variant) and masked != variant
        assert redact(safe) == safe
        full = f"prefix {ADDRESS} suffix safe"
        prefix = full[: len("prefix fixture.person@")]
        assert redact_prefix(full, prefix) == "prefix " + "*" * (
            len(prefix) - len("prefix ")
        )
        assert policy.contains({"messages": [{"content": ADDRESS.replace("@", "%40")}]})
    assert redact(ADDRESS) == ADDRESS


@pytest.mark.parametrize("value", ["", "   ", "a", "*", "\x00abcd"])
def test_rejects_invalid_literals(value):
    from backend.utils.evaluation_transfer import TransferPolicy

    with pytest.raises(ValueError, match="transfer policy"):
        TransferPolicy(
            json.dumps(
                {"version": "wp3d-transfer-redaction-v1", "values": [value]}
            ).encode()
        )


def run_transfer_fixture(
    tmp_path,
    monkeypatch,
    policy,
    extra_nodes=(),
    *,
    carry=False,
    residual=False,
    address=ADDRESS,
    private_path=PRIVATE_PATH,
):
    """Run real Reflex, graph, retrieval formatting and SDK code on inert inputs."""
    from datetime import UTC, datetime
    from pathlib import Path
    from types import SimpleNamespace

    import httpx
    from langchain_openrouter import ChatOpenRouter
    from langgraph.graph import END, START
    from llama_index.core.schema import NodeWithScore, TextNode

    from backend.configs.chat_limits import ChatLimitsSettings
    from backend.configs.enums import ModelRoleType
    from backend.configs.models import OpenRouterSettings
    from backend.configs.search import KnowledgeGraphSearchSettings
    from backend.evaluation.application_delivery import (
        prepare_guarded_reflex_workflow,
        prepared_application_controls,
        run_reflex_task_benchmark,
    )
    from backend.evaluation.application_judge_evidence import verify_analyst_input
    from backend.evaluation.evaluation_reporting import (
        FIXED_ROUTE_EVIDENCE_POLICY,
        content_sha256,
    )
    from backend.evaluation.learner_tasks import Observation, text_digest
    from backend.evaluation.request_guard import (
        EvaluationGuard,
    )
    from backend.evaluation.saved_run_report import write_report
    from backend.evaluation.task_benchmark import GeneratedTaskSetup, read_task_run
    from backend.utils.chat_limits import (
        ChatLimitService,
        EvaluationBudgetUnavailable,
        bind_evaluation_budget,
    )
    from backend.workflows.learner import LearnerWorkflow
    from scripts.run_wp3d_baseline import ENDPOINT, MODEL, UPSTREAM, suite_selection

    tmp_path.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_path.chmod(0o700)
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "index_manifest.json").write_text("{}")
    path = SimpleNamespace(
        local_storage_dir=prepared, prompts_dir=Path("backend/llm/prompts").resolve()
    )
    search = KnowledgeGraphSearchSettings(_env_file=None)
    source = TextNode(
        id_="fixture-note",
        text=f"Mamba uses a selective state space model. Example: user@example.org. {address}",
        metadata={
            "chunk_id": "fixture-note",
            "retrieval_enabled": True,
            "note_title": "Mamba lesson",
            "path": ["Course notes", private_path],
        },
    )
    # This preview deliberately ends inside an excluded literal before masking.
    preview = source.model_copy(update={"text": "z" * 486 + address + " Education"})
    nodes = [NodeWithScore(node=source, score=1.0), *extra_nodes]
    indexer = SimpleNamespace(
        kg_search_settings=search,
        path_settings=path,
        get_retriever=lambda _: SimpleNamespace(retrieve=lambda _: nodes),
        storage_context=SimpleNamespace(
            docstore=SimpleNamespace(
                get_document=lambda key, **_: preview if key == source.id_ else None
            ),
        ),
    )

    def build(role, version):
        return OpenRouterSettings(
            _env_file=None,
            model_name=MODEL,
            role=role,
            prompt_version=version,
            api_key="offline-fixture",
        )

    models = SimpleNamespace(
        orchestrator=build(ModelRoleType.orchestrator, {"routing": "v6"}),
        retriever=build(ModelRoleType.retriever, "v7"),
        researcher=SimpleNamespace(
            prompt_version="v1",
            with_tools=build(ModelRoleType.researcher, "v1"),
            structured=build(ModelRoleType.researcher, "v1"),
        ),
        analyst=build(ModelRoleType.analyst, "v6"),
        mentor=build(ModelRoleType.mentor, "v4"),
    )
    limits = ChatLimitService(
        ChatLimitsSettings(
            _env_file=None, shared_quotas_enabled=False, global_active_workflows=1
        )
    )
    suite, _ = suite_selection()
    task = next(task for task in suite.tasks if task.id == "explain-to-map")
    sent = {}
    calls = []
    active = None

    def before_submit(submission):
        nonlocal active
        active = submission.turn_id

    def wire(request):
        payload = json.loads(request.content)
        assert str(request.url) == ENDPOINT
        assert not policy.contains(payload), "excluded value reached the mock transport"
        is_retriever = "tools" in payload
        kind = "retriever" if is_retriever else "analyst"
        calls.append((active, kind))
        sent[active, kind] = payload["messages"]
        message = {
            "role": "assistant",
            "content": "Mamba uses selective state space reasoning.",
        }
        if is_retriever:
            message.update(
                content="",
                tool_calls=[
                    {
                        "id": "offline-retrieval",
                        "type": "function",
                        "function": {
                            "name": "search_knowledge_base",
                            "arguments": json.dumps(
                                {
                                    "queries": ["Mamba"],
                                    "topic_policy": "named",
                                    "required_topics": [["Mamba"]],
                                }
                            ),
                        },
                    }
                ],
            )
        elif carry and active.endswith(".t1"):
            message["content"] += f" {address}"
        return httpx.Response(
            200,
            json={
                "id": f"offline-mock-{len(calls)}",
                "model": MODEL,
                "provider": UPSTREAM,
                "object": "chat.completion",
                "created": 1,
                "system_fingerprint": None,
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                },
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if is_retriever else "stop",
                        "message": message,
                    }
                ],
            },
        )

    def init_nodes(learner):
        learner.workflow.add_node("retriever", learner.retriever_node)
        learner.workflow.add_node("analyst", learner.analyst_node)
        learner.workflow.add_edge(START, "retriever")
        learner.workflow.add_edge("retriever", "analyst")
        learner.workflow.add_edge("analyst", END)

    monkeypatch.setattr(LearnerWorkflow, "_init_nodes", init_nodes)
    monkeypatch.setattr(ChatOpenRouter, "_should_stream", lambda *_a, **_kw: False)
    monkeypatch.setattr(
        httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(wire)
    )
    quota = {
        "observed_at": datetime.now(UTC).isoformat(),
        "provider": "openrouter",
        "model": MODEL,
        "remaining_requests": 140,
        "demo_reserve": 20,
        "daily_batch_limit": 120,
    }
    output = tmp_path / "run"
    with (
        EvaluationGuard(
            tmp_path / "ledger.json",
            quota=quota,
            max_attempts=120,
            fixed_provider=UPSTREAM,
        ) as guard,
        bind_evaluation_budget(guard),
    ):
        wrapper = prepare_guarded_reflex_workflow(
            limits,
            models_settings=models,
            path_settings=path,
            storage_settings=SimpleNamespace(),
            indexer=indexer,
        )
        control = prepared_application_controls(wrapper, split_settings=True)
        baseline = {
            key: control.pop(key)
            for key in ("model_admission", "retrieval_configuration")
        }
        baseline.update(
            serving_evidence_policy=FIXED_ROUTE_EVIDENCE_POLICY,
            transfer_policy_sha256=policy.sha256,
            role_serving={
                role: {
                    "configured_sha256": content_sha256(
                        ["openrouter", MODEL, UPSTREAM, None]
                    ),
                    "observed_sha256": None,
                }
                for role in ("retriever", "analyst")
            },
        )
        if residual:

            async def reinsert(request):
                payload = json.loads(request.content)
                payload["messages"][-1]["content"] += address.replace("@", "%40")
                request._content = json.dumps(payload).encode()

            for _, client in guard._clients:
                client.event_hooks["request"].append(reinsert)

        setup = GeneratedTaskSetup(
            **control,
            comparison_plan_sha256="f" * 64,
            storage_backend="local",
            environment="1" * 64,
            evidence_semantics="2" * 64,
            routing_policy="3" * 64,
            cache_state="warm",
            timing_boundary="reflex_application",
            task_ids=[task.id],
            approved_review_turn_ids=[turn.id for turn in task.turns],
            baseline_controls=baseline,
            comparison_fixture=True,
        )

        def run():
            return run_reflex_task_benchmark(
                output,
                setup=setup,
                prepare_workflow=lambda _: wrapper,
                limits=limits,
                retrieval_settings=search,
                get_document=lambda _: None,
                authorized=True,
                private_scratch=tmp_path,
                suite=suite,
                before_submit=before_submit,
                transfer_policy=policy,
            )

        if residual:
            with pytest.raises(EvaluationBudgetUnavailable, match="transfer policy"):
                run()
            assert not calls and guard.attempts == 1
            assert not read_task_run(output)["registered"]
            return
        result = run()
        assert guard.attempts == len(calls) and guard.attempts > 2
    assert result == read_task_run(output)
    beats = json.loads((output / "task_observations.json").read_bytes())["observations"]
    first, second = map(Observation.model_validate, beats[:2])
    assert (
        first.admitted_response_evidence and first.response and first.response.evidence
    )
    assert not policy.contains(first.admitted_response_evidence)
    [citation] = [
        item for item in first.response.evidence.sources if item.chunk_id == source.id_
    ]
    assert (
        "fixture.person" not in citation.excerpt
        and citation.source_id == "note:fixture-note"
    )
    assert citation.path[0] == "Course notes" and private_path not in citation.path
    if carry:
        assert address not in first.response.content and "*" in first.response.content
        assert any(
            first.response.content == message["content"]
            for message in second.submission.input.message_history
        )
        assert "*" in sent[second.submission.turn_id, "retriever"][1]["content"]
        assert (
            verify_analyst_input(first) is None
        )  # Changed delivery action cannot attest to raw model output.
    else:
        verified = verify_analyst_input(first)
        assert verified is not None
        assert verified.reference["context_sha256"] == text_digest(verified.context)
        assert verified.reference["context_bytes"] == len(verified.context.encode())
        assert "user@example.org" in verified.context and "*" in verified.context
        assert not policy.contains(verified.context)
        model_start = next(
            event["application_payload"]["value"]["messages"][0]
            for event in first.private_review["events"]
            if event["kind"] == "on_chat_model_start" and event["stage"] == "analyst"
        )
        assert sent[first.submission.turn_id, "analyst"] == [
            message
            | {"role": "user" if message["role"] == "human" else message["role"]}
            for message in model_start
        ]
    report = tmp_path / "report"
    write_report([output], report)
    for name in ("comparison.json", "comparison.md"):
        assert not policy.contains((report / name).read_text())
    assert (
        json.loads((output / "manifest.json").read_bytes())["baseline_controls"][
            "transfer_policy_sha256"
        ]
        == policy.sha256
    )
    return verified.context if not carry else None


@pytest.mark.parametrize("mode", ["capture", "history", "residual"])
def test_transfer_is_bound_to_real_mocked_application(tmp_path, monkeypatch, mode):
    from backend.utils.evaluation_transfer import TransferPolicy

    policy = TransferPolicy(
        json.dumps(
            {"version": "wp3d-transfer-redaction-v1", "values": [ADDRESS, PRIVATE_PATH]}
        ).encode()
    )
    run_transfer_fixture(
        tmp_path,
        monkeypatch,
        policy,
        carry=mode == "history",
        residual=mode == "residual",
    )
