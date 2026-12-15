"""WP1A saved-output experiment. Run as a module from the repository root."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import sys
import threading
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures.json")
FIXTURE_SHA = "197ae2869cd06b99edee4757e02f7e83d3c804e463f0ffaaafa8ddd62ef2acb0"
OUTPUT = ROOT / "data/evaluation/wp1a"
HOST = "host.docker.internal"
PORT = 11434
ORIGIN = f"http://{HOST}:{PORT}"
MODEL = "qwen3.5:9b"
OPTIONS = {"num_ctx": 4096, "num_predict": 512, "temperature": 0, "seed": 42}
KEEP_ALIVE = "2m"
ATTEMPT_LIMIT = 36
TIME_LIMIT = 1800
CALL_TIMEOUT = 90
VERSIONS = {name: version(name) for name in ("deepeval", "openevals", "agentevals")}
METADATA = (
    "model",
    "done",
    "done_reason",
    "total_duration",
    "load_duration",
    "prompt_eval_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
)


class Stop(RuntimeError):
    """The experiment cannot safely dispatch another generation."""


def fixtures():
    contents = FIXTURES.read_bytes()
    if hashlib.sha256(contents).hexdigest() != FIXTURE_SHA:
        raise Stop("frozen fixture hash mismatch")
    return json.loads(contents)


class Ledger:
    """Serialize runs and durably record a reservation before every dispatch."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            self.file.seek(0)
            self.rows = [json.loads(line) for line in self.file]
            return self
        except BaseException:
            self.file.close()
            raise

    def __exit__(self, *_):
        self.file.close()

    def append(self, event, **fields):
        row = {"event": event, "utc": datetime.now(UTC).isoformat(), **fields}
        self.file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())
        self.rows.append(row)

    def spending(self):
        attempts = [row for row in self.rows if row["event"] == "dispatch"]
        outcomes = [row for row in self.rows if row["event"] == "response"]
        ids = [row["attempt"] for row in attempts]
        finished = [row["attempt"] for row in outcomes]
        if ids != list(range(1, len(ids) + 1)) or finished != ids[: len(finished)]:
            raise Stop("ledger reservations and outcomes are inconsistent")
        # An unpaired reservation remains spent for its full allotted duration.
        elapsed = sum(row["charged_seconds"] for row in outcomes)
        elapsed += sum(row["wall_limit"] for row in attempts[len(finished) :])
        return attempts, outcomes, elapsed

    def reserve(self, ceiling, **fields):
        attempts, outcomes, elapsed = self.spending()
        if len(attempts) != len(outcomes):
            raise Stop("unfinished dispatch requires host reconciliation")
        if any(row["stop"] for row in outcomes):
            raise Stop("a previous dispatch requires reconciliation or a resource stop")
        if len(attempts) >= min(ceiling, ATTEMPT_LIMIT) or elapsed >= TIME_LIMIT:
            raise Stop("shared or phase dispatch/time limit reached")
        wall_limit = min(CALL_TIMEOUT, TIME_LIMIT - elapsed)
        attempt = len(attempts) + 1
        self.append("dispatch", attempt=attempt, wall_limit=wall_limit, **fields)
        return attempt, wall_limit

    def require_new_phase(self, phase):
        if any(row["event"] == "phase" and row["phase"] == phase for row in self.rows):
            raise Stop(
                "phase already started; review the ledger before any further inference"
            )


class Network:
    """Allow Python network access only inside the exact Ollama wire boundary."""

    def __init__(self, live):
        self.addresses = (
            {
                entry[4]
                for entry in socket.getaddrinfo(
                    HOST, PORT, socket.AF_INET, socket.SOCK_STREAM
                )
            }
            if live
            else set()
        )
        if live and len(self.addresses) != 1:
            raise Stop("approved Ollama hostname did not resolve to one IPv4 address")
        self.active_thread = None
        sys.addaudithook(self.audit)

    def audit(self, event, args):
        if event == "socket.connect":
            if (
                self.active_thread != threading.get_ident()
                or args[0].family != socket.AF_INET
                or args[1] not in self.addresses
            ):
                raise PermissionError("WP1A denied socket connection")
        elif event.startswith("socket.") and event in {
            "socket.getaddrinfo",
            "socket.gethostbyname",
            "socket.gethostbyaddr",
            "socket.getnameinfo",
            "socket.sendto",
            "socket.sendmsg",
            "socket.bind",
        }:
            raise PermissionError("WP1A denied unapproved network operation")
        elif event in {"subprocess.Popen", "os.system", "os.posix_spawn", "os.exec"}:
            raise PermissionError("WP1A denied child process")

    def request(self, method, path, payload=None, *, wall=8, on_send=None):
        from http.client import HTTPConnection

        approved = {
            ("GET", "/api/version"),
            ("GET", "/api/tags"),
            ("GET", "/api/ps"),
            ("POST", "/api/show"),
            ("POST", "/api/generate"),
        }
        if (method, path) not in approved or not self.addresses:
            raise PermissionError("WP1A denied HTTP destination")
        if payload is not None and payload.get("model") != MODEL:
            raise PermissionError("WP1A denied unapproved model")
        if self.active_thread is not None:
            raise Stop("concurrent HTTP requests denied")

        def deadline(*_):
            raise TimeoutError("HTTP wall deadline reached")

        address = next(iter(self.addresses))
        conn = HTTPConnection(HOST, PORT, timeout=min(5, wall))
        alarm = signal.signal(signal.SIGALRM, deadline)
        signal.setitimer(signal.ITIMER_REAL, wall)
        self.active_thread = threading.get_ident()
        try:
            conn.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            conn.sock.settimeout(min(5, wall))
            conn.sock.connect(address)
            conn.sock.settimeout(wall)
            if on_send is not None:
                on_send()
            conn.request(
                method,
                path,
                None if payload is None else json.dumps(payload),
                headers={"Content-Type": "application/json", "Connection": "close"},
            )
            response = conn.getresponse()
            data = response.read(2_000_001)
            if response.status != 200 or len(data) > 2_000_000:
                raise Stop(
                    f"Ollama HTTP status {response.status} or oversized response"
                )
            value = json.loads(data)
            if not isinstance(value, dict):
                raise Stop("Ollama returned a non-object response")
            return value
        finally:
            conn.close()
            self.active_thread = None
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, alarm)


def check_network_barrier(network):
    external = ("192.0.2.1", 443)
    for address in (external, *network.addresses):
        with socket.socket() as probe:
            try:
                probe.connect(address)
            except PermissionError as exc:
                if "WP1A denied" not in str(exc):
                    raise
            else:
                raise Stop("socket barrier did not block a framework connection")
    import httpx

    try:
        with httpx.Client(trust_env=False, follow_redirects=False) as client:
            client.get("http://192.0.2.1/")
    except (PermissionError, httpx.ConnectError) as exc:
        if "WP1A denied" not in str(exc):
            raise
    else:
        raise Stop("framework HTTP client bypassed the socket barrier")
    try:
        network.request(
            "POST", "https://example.invalid/default-judge", {"model": MODEL}
        )
    except PermissionError:
        return
    raise Stop("default/external judge destination was accepted")


def configure_environment():
    # Retain only execution and diagnostic variables. No provider credentials or proxies.
    for key in list(os.environ):
        if key not in {"PATH", "LANG", "LC_ALL", "TZ", "TERM", "PYTHONPATH"}:
            del os.environ[key]
    os.environ.update(
        {
            "DEEPEVAL_DISABLE_DOTENV": "1",
            "DEEPEVAL_TELEMETRY_OPT_OUT": "1",
            "DEEPEVAL_TELEMETRY_ENABLED": "0",
            "DEEPEVAL_RETRY_MAX_ATTEMPTS": "1",
            "ENABLE_DEEPEVAL_CACHE": "0",
            "CONFIDENT_TRACING_ENABLED": "false",
            "LANGSMITH_TRACING": "false",
            "LANGSMITH_TRACING_V2": "false",
            "LANGCHAIN_TRACING_V2": "false",
            "OTEL_SDK_DISABLED": "true",
            "DO_NOT_TRACK": "1",
        }
    )


class Judge:
    def __init__(self, ledger, transport, ceiling, model_info, loaded):
        self.ledger = ledger
        self.transport = transport
        self.ceiling = ceiling
        self.model_info = model_info
        self.loaded = loaded
        self.serial = threading.Lock()
        self.identity = None
        self.uncertain = False
        self.started = False

    def generate(self, prompt, schema, validate):
        if not self.serial.acquire(blocking=False):
            raise Stop("concurrent generation denied")
        try:
            return self._generate(prompt, schema, validate)
        finally:
            self.serial.release()

    def _generate(self, prompt, schema, validate):
        # The model is a GGUF Qwen byte-level BPE. Raw removes chat-template and
        # system prompt overhead. Reserve eight tokens for possible specials.
        prompt_bound = len(prompt.encode("utf-8")) + 8
        if not prompt or prompt_bound + OPTIONS["num_predict"] > OPTIONS["num_ctx"]:
            raise Stop(
                f"rendered prompt ineligible at conservative bound {prompt_bound}"
            )
        cold = not self.loaded()
        payload = {
            "model": MODEL,
            "prompt": prompt,
            "format": schema,
            "stream": False,
            "think": False,
            "raw": True,
            "keep_alive": KEEP_ALIVE,
            "options": OPTIONS,
        }
        attempt, wall = self.ledger.reserve(
            self.ceiling,
            **self.identity,
            **self.model_info,
            cold=cold,
            options=OPTIONS,
            think=False,
            raw=True,
            prompt_bound=prompt_bound,
            prompt=prompt,
            response_schema=schema,
        )
        self.started = True
        started = time.monotonic()
        response = {}
        status = "error"
        schema_status = "unavailable"
        error = None
        stop = False
        http_started = False

        def mark_send():
            nonlocal http_started
            http_started = True

        try:
            response = self.transport(
                "POST",
                "/api/generate",
                payload,
                wall=wall,
                on_send=mark_send,
            )
            if (
                response.get("done") is not True
                or response.get("done_reason") != "stop"
                or response.get("thinking")
                or response.get("model") != MODEL
            ):
                raise Stop("unexpected model, finish status, or enabled thinking")
            if (response.get("prompt_eval_count") or 0) > prompt_bound:
                raise Stop("server prompt count exceeded verified bound")
            schema_status = "invalid"
            parsed = validate(response["response"])
            schema_status = "valid"
            status = "success"
            return parsed
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            if not response:
                self.uncertain = stop = True
            elif isinstance(exc, Stop):
                stop = True
            raise
        finally:
            elapsed = time.monotonic() - started
            last = next(
                (
                    row
                    for row in reversed(self.ledger.rows)
                    if row["event"] == "response"
                ),
                {},
            )
            slow = elapsed > 60 and last.get("elapsed_seconds", 0) > 60
            self.ledger.append(
                "response",
                attempt=attempt,
                status=status,
                elapsed_seconds=elapsed,
                charged_seconds=max(wall, elapsed) if self.uncertain else elapsed,
                schema=schema_status,
                error=error,
                stop=stop or slow,
                http_started=http_started,
                stop_reason="two consecutive calls over 60 s"
                if slow
                else error
                if stop
                else None,
                raw_response=response.get("response"),
                thinking_present=bool(response.get("thinking")),
                ollama={key: response.get(key) for key in METADATA},
            )
            if slow:
                raise Stop("two consecutive calls over 60 s")


def deep_judge(wire):
    from deepeval.models import DeepEvalBaseLLM

    class LocalJudge(DeepEvalBaseLLM):
        def load_model(self):
            return None

        def get_model_name(self):
            return MODEL

        def supports_log_probs(self):
            return False

        def generate(self, prompt, *, schema=None):
            if schema is None or not isinstance(prompt, str):
                raise Stop("unstructured or multimodal judge call denied")
            return wire.generate(
                prompt,
                schema.model_json_schema(),
                lambda raw: schema.model_validate_json(raw, strict=True),
            )

        def generate_with_schema(self, prompt, *, schema=None):
            return self.generate(prompt, schema=schema)

        async def a_generate(self, *_args, **_kwargs):
            raise Stop("asynchronous judge call denied")

    return LocalJudge(MODEL)


def open_judge(wire):
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.runnables import RunnableLambda
    from pydantic import BaseModel, ConfigDict

    class Decision(BaseModel):
        model_config = ConfigDict(strict=True, extra="forbid")
        score: bool
        reasoning: str

    class LocalChat(BaseChatModel):
        @property
        def _llm_type(self):
            return "wp1a-structured-ollama"

        def _generate(self, *_args, **_kwargs):
            raise Stop("unstructured judge call denied")

        def with_structured_output(self, schema, **_kwargs):
            if not isinstance(schema, dict) or set(schema.get("required", [])) != {
                "score",
                "reasoning",
            }:
                raise Stop("unexpected OpenEvals response schema")

            def invoke(messages):
                if len(messages) != 1 or messages[0]["role"] != "user":
                    raise Stop("unexpected OpenEvals prompt shape")
                return wire.generate(
                    messages[0]["content"],
                    schema,
                    lambda raw: Decision.model_validate_json(raw).model_dump(),
                )

            return RunnableLambda(invoke)

    return LocalChat(cache=False, callbacks=[])


def jobs(cases):
    for variant in cases["grounding"]["variants"]:
        yield "grounding", "deepeval", "FaithfulnessMetric", variant
    for variant in cases["completeness"]["variants"]:
        yield "completeness", "deepeval", "GEval", variant
        yield "completeness", "openevals", "matched_boolean", variant
    for variant in cases["conversation"]["variants"]:
        yield "conversation", "deepeval", "TurnRelevancyMetric", variant


def rate(lane, name, case, variant, wire):
    from deepeval.metrics import FaithfulnessMetric, GEval, TurnRelevancyMetric
    from deepeval.test_case import (
        ConversationalTestCase,
        LLMTestCase,
        SingleTurnParams,
        Turn,
    )
    from openevals.llm import create_llm_as_judge

    if lane != "conversation" and not case.get("evidence"):
        raise Stop("admitted evidence missing")

    if lane == "completeness":
        criteria = "\n".join(case["steps"])
        facts = "\n".join(case["facts"])
        if name == "matched_boolean":
            evaluate = create_llm_as_judge(
                judge=open_judge(wire),
                feedback_key="completeness",
                continuous=False,
                use_reasoning=True,
                prompt=(
                    "Question: {inputs}\nAdmitted evidence: {evidence}\n"
                    "Required facts: {reference_outputs}\nAnswer: {outputs}\n"
                    + criteria
                    + "\nReturn true for a pass and false otherwise."
                ),
            )
            row = evaluate(
                inputs=case["question"],
                evidence="\n".join(case["evidence"]),
                reference_outputs=facts,
                outputs=variant["output"],
            )
            return row["score"], row["score"], row["comment"], {}

    judge = deep_judge(wire)
    common = {"model": judge, "async_mode": False, "threshold": 1}
    if lane == "conversation":
        turns = [
            Turn(role="user", content=case["question"]),
            Turn(role="assistant", content=case["reply"]),
            Turn(role="user", content=case["followup"]),
            Turn(role="assistant", content=variant["output"]),
        ]
        test_case = ConversationalTestCase(turns=turns)
        metric = TurnRelevancyMetric(eval_mode="llm", **common)
    else:
        test_case = LLMTestCase(
            input=case["question"],
            actual_output=variant["output"],
            retrieval_context=case["evidence"],
            expected_output=facts if lane == "completeness" else None,
        )
        if lane == "grounding":
            metric = FaithfulnessMetric(
                eval_mode="llm",
                penalize_ambiguous_claims=False,
                **common,
            )
        else:
            metric = GEval(
                name="Completeness",
                evaluation_steps=case["steps"] + ["Use 10 for pass and 0 otherwise."],
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT,
                    SingleTurnParams.RETRIEVAL_CONTEXT,
                ],
                **common,
            )
    # G-Eval only exposes the custom LLM pathway in 4.3.6.
    effective_mode = "llm" if name == "GEval" else metric.eval_mode
    if metric.model is not judge or effective_mode != "llm":
        raise Stop("DeepEval substituted the selected judge or mode")
    if getattr(metric, "system_one_model", None) is not None:
        raise Stop("System One initialization denied")
    score = metric.measure(test_case, _show_indicator=False)
    details = {}
    if lane in {"grounding", "conversation"}:
        verdicts = metric.verdicts
        if not verdicts or any(verdict is None for verdict in verdicts):
            raise Stop("metric omitted a claim or turn verdict")
        details["verdicts"] = [verdict.model_dump(mode="json") for verdict in verdicts]
        if lane == "grounding":
            if not metric.truths or len(metric.claims) != len(verdicts):
                raise Stop("metric did not assess every extracted claim")
            details.update(truths=metric.truths, claims=metric.claims)
    return score >= 1, score, metric.reason, details


def run_job(job, cases, wire):
    lane, framework, name, variant = job
    expected_key = "turn_relevance" if lane == "conversation" else lane
    identity = {
        "case": variant["id"],
        "framework": framework,
        "version": VERSIONS[framework],
        "metric": name,
        "mode": "llm",
        "fixture_sha256": FIXTURE_SHA,
        "rubric_version": cases["version"],
    }
    wire.identity = identity
    started = time.monotonic()
    count = len(wire.ledger.spending()[0])
    result = {"verdict": None, "score": None, "reason": None}
    try:
        verdict, score, reason, details = rate(lane, name, cases[lane], variant, wire)
        if type(verdict) is not bool:
            raise Stop("unexpected verdict type")
        result.update(verdict=verdict, score=score, reason=reason, details=details)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result.update(
        **identity,
        **wire.model_info,
        expected=variant["expected"][expected_key],
        elapsed_seconds=time.monotonic() - started,
        attempts=list(range(count + 1, len(wire.ledger.spending()[0]) + 1)),
    )
    wire.ledger.append("metric", **result)
    return result


def native_controls(cases, wire):
    from deepeval.metrics import ToolCorrectnessMetric
    from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams

    from backend.evaluation.retrieval_benchmark import (
        ActualEvidence,
        BenchmarkCase,
        ContextRelevanceReview,
        ExpectedEvidence,
        score_case,
    )
    from backend.evaluation.runtime_evaluation import (
        GraphObservation,
        RuntimeRecord,
        RuntimeScenario,
        ToolObservation,
        evaluate_with_agentevals,
        evaluate_with_openevals_judge,
        score_runtime_record,
    )

    agent = cases["agent"]
    tool = agent["allowed_tool"]
    artifact = agent["artifact"]
    scenario = RuntimeScenario(
        id="wp1a-agent",
        review_status="provisional_needs_review",
        description=agent["question"],
        input={"user_message": agent["question"]},
        expectations={
            "allowed_worker_sequences": agent["allowed_routes"],
            "required_tools": [tool["name"]],
            "forbidden_tools": [agent["forbidden_tool"]],
            "tool_arguments": [
                {
                    "tool": tool["name"],
                    "argument": "query",
                    "required_terms_all": tool["arguments"]["query"].split(),
                }
            ],
            "requested_modality": "graph",
            "graph_min_nodes": 2,
            "graph_min_edges": 1,
        },
    )
    results = {}
    for variant in agent["variants"]:
        observed = variant["tool"]
        present = variant["artifact_present"]
        record = RuntimeRecord(
            scenario_id=scenario.id,
            scenario_version=scenario.version,
            run_id=variant["id"],
            input=scenario.input,
            source_mode="offline_trace",
            terminated=True,
            worker_sequence=variant["route"],
            tools=[ToolObservation(**observed, node=variant["route"][-1])],
            final_response=variant["output"],
            output_modality="graph" if present else "text",
            graph=GraphObservation(
                artifact_count=int(present),
                node_ids=artifact["nodes"] if present else [],
                edges=[(artifact["edge"][0], "links", artifact["edge"][1])]
                if present
                else [],
            ),
        )
        native = {
            c.name: c.status for c in score_runtime_record(scenario, record).checks
        }
        trajectory = evaluate_with_agentevals(scenario, record)["score"]
        metric = ToolCorrectnessMetric(
            model=deep_judge(wire),
            eval_mode="llm",
            async_mode=False,
            threshold=1,
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
            should_exact_match=True,
            include_reason=False,
        )
        case = LLMTestCase(
            input=agent["question"],
            actual_output=variant["output"],
            tools_called=[
                ToolCall(name=observed["name"], input_parameters=observed["arguments"])
            ],
            expected_tools=[
                ToolCall(name=tool["name"], input_parameters=tool["arguments"])
            ],
        )
        tool_score = metric.measure(case, _show_indicator=False)
        expected = variant["expected"]
        assert trajectory is expected["route"]
        assert (tool_score == 1) is expected["tool"]
        assert (native["worker_sequence"] == "pass") is expected["route"]
        assert (
            native["required_tools"] == native["forbidden_tools"] == "pass"
        ) is expected["tool"]
        assert native[f"{tool['name']}.query"] == (
            "not_observed" if expected["arguments"] is None else "pass"
        )
        assert (native["artifact_present"] == "pass") is expected["artifact"]
        results[variant["id"]] = {
            "tools": tool_score,
            "trajectory": trajectory,
            "native": native,
        }

    completeness = cases["completeness"]
    evidence = {"1": completeness["evidence"][0], "2": completeness["evidence"][1]}
    bench = BenchmarkCase(
        schema_version="synthetic",
        id="wp1a-context",
        review_status="needs_review",
        mode="analyst",
        queries=[completeness["question"]],
        expected_evidence=ExpectedEvidence(
            required_answer_points=completeness["facts"]
        ),
        # Internal switch to exercise the reviewed-only formula on synthetic mappings.
        context_relevance=ContextRelevanceReview(
            review_status="reviewed",
            storage_snapshot=FIXTURE_SHA,
            labels=dict.fromkeys(evidence, "relevant"),
            answer_point_evidence={
                fact: [evidence_id]
                for fact, evidence_id in zip(
                    completeness["facts"], evidence, strict=True
                )
            },
        ),
    )
    coverage = [
        score_case(
            bench,
            ActualEvidence(source_chunk_ids_ranked=ids, source_excerpts=evidence),
            observed_storage_snapshot=FIXTURE_SHA,
        ).scores["context_recall"]
        for ids in (list(evidence), ["1"])
    ]
    assert coverage == [1.0, 0.5]
    results["required_point_coverage"] = coverage

    scenario.expectations.judge_dimensions = ["claim_faithfulness"]
    record.worker_sequence = ["analyst"]
    record.final_response = completeness["variants"][1]["output"]
    missing = evaluate_with_openevals_judge(
        scenario,
        record,
        "claim_faithfulness",
        judge=None,
        judge_provider="offline",
        judge_model="unreachable",
    )
    assert missing.status == "skipped" and not missing.provider_call_attempted
    results["project_missing_evidence"] = missing.transport_status
    return results


def offline(cases):
    from openevals.llm import create_llm_as_judge

    calls = []
    wire = None
    malformed = False

    def fake(method, path, payload, *, wall, on_send):
        assert method == "POST" and path == "/api/generate"
        assert (
            payload["options"] == OPTIONS
            and not payload["think"]
            and not payload["stream"]
        )
        assert payload["model"] == MODEL and 0 < wall <= CALL_TIMEOUT
        on_send()
        calls.append(payload)
        props = payload["format"]["properties"]
        if "truths" in props:
            value = {"truths": cases["grounding"]["evidence"]}
        elif "claims" in props:
            value = {"claims": ["Synthetic claim."]}
        elif "verdicts" in props:
            verdict = {
                "supported": "yes",
                "contradicted": "no",
                "unsupported": "borderline",
            }
            value = {
                "verdicts": [{"verdict": verdict[wire.identity["case"].split(".")[1]]}]
            }
        elif "verdict" in props:
            value = {"verdict": "no" if "perimeter" in payload["prompt"] else "yes"}
        elif "score" in props:
            complete = wire.identity["case"].endswith(".complete")
            if "reasoning" in props:
                value = {"score": complete, "reasoning": "synthetic decision"}
            else:
                value = {"score": 10 if complete else 0, "reason": "synthetic decision"}
        else:
            assert "reason" in props
            value = {"reason": "synthetic decision"}
        return {
            "model": MODEL,
            "done": True,
            "done_reason": "stop",
            "response": "{broken" if malformed else json.dumps(value),
        }

    with (
        TemporaryDirectory(prefix="wp1a-") as temp,
        Ledger(Path(temp) / "fake.jsonl") as ledger,
    ):
        wire = Judge(ledger, fake, ATTEMPT_LIMIT, {"model_tag": MODEL}, lambda: False)
        decisions = {}
        for job in jobs(cases):
            result = run_job(job, cases, wire)
            assert "error" not in result, result
            decisions[f"{result['case']}/{result['metric']}"] = result["verdict"]
        assert list(decisions.values()) == [
            True,
            False,
            True,
            True,
            True,
            False,
            False,
            True,
            False,
        ]
        before = len(calls)
        controls = native_controls(cases, wire)
        assert len(calls) == before

        job = list(jobs(cases))[4]
        malformed = True
        broken = run_job(job, cases, wire)
        assert len(broken["attempts"]) == 1 and broken["verdict"] is None
        assert ledger.spending()[1][-1]["schema"] == "invalid"
        assert ledger.spending()[1][-1]["raw_response"] == "{broken"
        before = len(calls)
        try:
            rate("grounding", "FaithfulnessMetric", {"evidence": []}, job[3], wire)
        except Stop as exc:
            assert str(exc) == "admitted evidence missing"
        else:
            raise AssertionError("missing evidence accepted")
        wire.ceiling = len(ledger.spending()[0])
        exhausted = run_job(job, cases, wire)
        assert not exhausted["attempts"] and "limit reached" in exhausted["error"]
        wire.ceiling = ATTEMPT_LIMIT
        try:
            wire.generate("x" * OPTIONS["num_ctx"], {}, json.loads)
        except Stop as exc:
            assert "rendered prompt ineligible" in str(exc)
        else:
            raise AssertionError("oversized prompt accepted")
        try:
            create_llm_as_judge(prompt="{inputs}")(inputs="dummy")
        except ValueError as exc:
            assert "model" in str(exc)
        else:
            raise AssertionError("an implicit OpenEvals model was selected")
        assert len(calls) == before
        dispatches, outcomes, _ = ledger.spending()
        assert len(dispatches) == len(outcomes)
        assert all(row["http_started"] for row in outcomes)
        # A phase marker can outlive its metric row if the process exits mid-phase.
        ledger.append("phase", phase="pilot")
        try:
            ledger.require_new_phase("pilot")
        except Stop as exc:
            assert "phase already started" in str(exc)
        else:
            raise AssertionError("interrupted phase could replay")
        print(
            json.dumps(
                {
                    "frozen_sha256": FIXTURE_SHA,
                    "versions": VERSIONS,
                    "fake_decisions": decisions,
                    "deterministic": controls,
                    "fake_dispatches": len(calls),
                    "max_fake_prompt_bound": max(
                        row["prompt_bound"] for row in dispatches
                    ),
                    "checks": [
                        "network denied",
                        "schema validated",
                        "malformed retained",
                        "no retry",
                        "missing evidence",
                        "default judge rejected",
                        "ceiling",
                        "context gate",
                        "interrupted phase cannot replay",
                    ],
                },
                indent=2,
            )
        )


def local(cases, network, phase):
    stages = [
        ("pilot", [0], 6),
        ("grounding", [1, 2], ATTEMPT_LIMIT),
        ("completeness", [3, 4, 5, 6], ATTEMPT_LIMIT),
        ("conversation", [7, 8], ATTEMPT_LIMIT),
    ]
    ordered = list(jobs(cases))
    phase_index = [name for name, _, _ in stages].index(phase)
    _, selected, ceiling = stages[phase_index]
    with Ledger(OUTPUT / "ledger.jsonl") as ledger:
        ledger.require_new_phase(phase)
        attempts, outcomes, spent = ledger.spending()
        if len(attempts) != len(outcomes) or any(row["stop"] for row in outcomes):
            raise Stop(
                "previous reservation requires reconciliation or a resource stop"
            )
        expected_previous = [
            (ordered[i][2], ordered[i][3]["id"])
            for _, indices, _ in stages[:phase_index]
            for i in indices
        ]
        previous = [row for row in ledger.rows if row["event"] == "metric"]
        if [
            (row["metric"], row["case"]) for row in previous
        ] != expected_previous or any(row["verdict"] is None for row in previous):
            raise Stop(
                "previous phase must be complete, and a phase cannot be replayed"
            )
        calls_by_job = (4, 4, 4, 1, 1, 1, 1, 3, 3)
        if outcomes:
            worst_call = max(row["elapsed_seconds"] for row in outcomes)
            forecast = sum(calls_by_job[i] for i in selected)
            ledger.append(
                "forecast",
                phase=phase,
                dispatches=forecast,
                estimate_seconds=forecast * worst_call,
                remaining_attempts=ATTEMPT_LIMIT - len(attempts),
                remaining_seconds=TIME_LIMIT - spent,
            )
            if (
                forecast > ATTEMPT_LIMIT - len(attempts)
                or forecast * worst_call > TIME_LIMIT - spent
            ):
                raise Stop(
                    "next complete phase is unlikely to fit the remaining budget"
                )

        def metadata(method, path, payload=None):
            try:
                result = network.request(method, path, payload)
            except Exception as exc:
                ledger.append("metadata", method=method, path=path, error=str(exc))
                raise
            if path == "/api/show":
                saved = {
                    "capabilities": result.get("capabilities"),
                    "details": result.get("details"),
                    "remote_host": result.get("remote_host"),
                    "remote_model": result.get("remote_model"),
                    "local_blob": bool(local_blob(result)),
                    "tokenizer": result.get("model_info", {}).get(
                        "tokenizer.ggml.model"
                    ),
                }
            else:
                saved = result
            ledger.append("metadata", method=method, path=path, result=saved)
            return result

        def local_blob(show):
            return re.search(
                r"^FROM /[^\n]+/blobs/sha256-[0-9a-f]{64}$",
                show.get("modelfile", ""),
                re.MULTILINE,
            )

        server_version = metadata("GET", "/api/version")["version"]
        tags = metadata("GET", "/api/tags")["models"]
        if metadata("GET", "/api/ps")["models"]:
            raise Stop("a model is already loaded; experiment ownership is unavailable")
        tag = next((tag for tag in tags if tag["name"] == MODEL), None)
        show = metadata("POST", "/api/show", {"model": MODEL})
        if (
            not tag
            or not re.fullmatch("[0-9a-f]{64}", tag.get("digest", ""))
            or tag.get("remote_model")
            or tag.get("remote_host")
            or show.get("remote_model")
            or show.get("remote_host")
            or not local_blob(show)
            or show.get("details", {}).get("format") != "gguf"
            or show.get("model_info", {}).get("tokenizer.ggml.model") != "gpt2"
            or show.get("model_info", {}).get("tokenizer.ggml.pre") != "qwen35"
            or "thinking" not in show.get("capabilities", [])
            or not 0 < tag.get("size", 0) < 12_000_000_000
        ):
            raise Stop(
                "local installed model, context bound, or memory estimate could not be verified"
            )
        model_info = {
            "model_tag": MODEL,
            "model_digest": tag["digest"],
            "quantization": tag["details"]["quantization_level"],
            "server_version": server_version,
        }
        source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if any(
            row["source_sha256"] != source
            or row["versions"] != VERSIONS
            or row["model"] != model_info
            or row["fixture_sha256"] != FIXTURE_SHA
            for row in ledger.rows
            if row["event"] == "phase"
        ):
            raise Stop(
                "live source, fixture, package, or model identity changed since the pilot"
            )
        ledger.append(
            "phase",
            phase=phase,
            source_sha256=source,
            fixture_sha256=FIXTURE_SHA,
            versions=VERSIONS,
            model=model_info,
            ceiling=ceiling,
            wall_limit=TIME_LIMIT,
        )

        def loaded():
            models = metadata("GET", "/api/ps")["models"]
            if any(
                item["name"] != MODEL
                or item["digest"] != tag["digest"]
                or not wire.started
                for item in models
            ):
                raise Stop("unrelated or unowned workload observed in Ollama")
            if any(item.get("size", 0) >= 18_000_000_000 for item in models):
                raise Stop("loaded model size exceeds the host headroom bound")
            return bool(models)

        wire = Judge(ledger, network.request, ceiling, model_info, loaded)
        try:
            for i in selected:
                result = run_job(ordered[i], cases, wire)
                print(json.dumps(result, ensure_ascii=False), flush=True)
                if "error" in result:
                    raise Stop(
                        "metric failed; inspect saved evidence before any further inference"
                    )
        finally:
            if wire.started and not wire.uncertain:
                if loaded():
                    network.request(
                        "POST",
                        "/api/generate",
                        {"model": MODEL, "keep_alive": 0},
                    )
                    ledger.append("unload", model_tag=MODEL)
                released = not loaded()
                ledger.append("release_check", released=released)
                if not released:
                    raise Stop("model release was not verified")
            elif wire.uncertain:
                ledger.append(
                    "release_check", released=None, reason="uncertain in-flight request"
                )


def account():
    path = OUTPUT / "ledger.jsonl"
    if not path.exists():
        print(json.dumps({"dispatches": 0, "metrics": [], "preflight_only": True}))
        return
    with Ledger(path) as ledger:
        attempts, outcomes, spent = ledger.spending()
        metrics = [r for r in ledger.rows if r["event"] == "metric"]
        scored = [r for r in metrics if r["verdict"] is not None]
        print(
            json.dumps(
                {
                    "reservations": len(attempts),
                    "http_dispatches": sum(r["http_started"] for r in outcomes),
                    "uncertain_reservations": len(attempts) - len(outcomes),
                    "charged_seconds": round(spent, 3),
                    "metadata_requests": sum(
                        r["event"] == "metadata" for r in ledger.rows
                    ),
                    "unloads": sum(r["event"] == "unload" for r in ledger.rows),
                    "release_checks": [
                        r for r in ledger.rows if r["event"] == "release_check"
                    ],
                    "correct": sum(r["verdict"] == r["expected"] for r in scored),
                    "scored": len(scored),
                    "eligible": len(list(jobs(fixtures()))),
                    "false_accepts": sum(
                        r["verdict"] and not r["expected"] for r in scored
                    ),
                    "false_rejects": sum(
                        not r["verdict"] and r["expected"] for r in scored
                    ),
                    "metric_errors": len(metrics) - len(scored),
                    "valid_structured": sum(r["schema"] == "valid" for r in outcomes),
                    "structured_dispatched": sum(r["http_started"] for r in outcomes),
                    "metrics": metrics,
                },
                indent=2,
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "offline",
            "pilot",
            "grounding",
            "completeness",
            "conversation",
            "account",
        ),
    )
    args = parser.parse_args()
    configure_environment()
    network = Network(live=args.command not in {"offline", "account"})
    check_network_barrier(network)
    cases = fixtures()
    if args.command == "offline":
        offline(cases)
    elif args.command == "account":
        account()
    else:
        local(cases, network, args.command)


if __name__ == "__main__":
    try:
        main()
    except (Stop, OSError) as exc:
        sys.exit(f"WP1A stopped: {exc}")
