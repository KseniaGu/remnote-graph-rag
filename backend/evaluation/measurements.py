"""Offline measurement helpers for explicitly selected evaluation boundaries."""

import asyncio
from collections.abc import AsyncIterable, Awaitable, Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import median
from time import monotonic
from typing import Literal

# Fixed application-visible inputs. Preserve their exact text across arms.
STREAM_PROMPTS = {
    "short": "Name one purpose of a database index in a single sentence.",
    "long": "Explain database indexes to a beginner. In six paragraphs, cover lookup, "
    "range queries, composite indexes, writes, storage, and when a scan is preferable.",
}


async def measure_fixed_client_stream(
    client, prompt_id: str, *, dispatch_approved: bool = False
) -> dict:
    """Use the selected chat client's existing stream with the fixed probe input."""
    if not dispatch_approved:
        raise ValueError("model-only streaming needs separate dispatch authorization")
    prompt = STREAM_PROMPTS[prompt_id]

    def text(chunk):
        return "".join(
            block.get("text", "")
            for block in chunk.content_blocks
            if block.get("type") == "text"
        )

    from backend.utils.chat_limits import (
        EvaluationBudgetUnavailable,
        current_evaluation_budget,
    )

    budget = current_evaluation_budget()
    if budget is None:
        return await measure_model_stream(
            lambda: client.astream(prompt), visible_text=text
        )

    from backend.evaluation.runtime_live import (
        _observe_openrouter_stream,
        _raise_capacity_stop,
    )

    transport = client.client.sdk_configuration.async_client
    if not any(transport is asynchronous for _, asynchronous in budget._clients):
        raise EvaluationBudgetUnavailable(
            "stream probe requires a registered guarded client"
        )

    async def observe(response):
        if (
            response.status_code == 200
            and "text/event-stream" in response.headers.get("content-type", "").lower()
        ):
            _observe_openrouter_stream(response, None, {}, stop_on_capacity=True)

    hooks = transport.event_hooks["response"]
    hooks.append(observe)
    try:
        return await measure_model_stream(
            lambda: client.astream(prompt), visible_text=text
        )
    except Exception as exc:
        _raise_capacity_stop(exc)
        raise
    finally:
        hooks.remove(observe)


async def measure_model_stream(
    dispatch: Callable[[], AsyncIterable],
    *,
    visible_text: Callable[[object], str],
    one_token_per_content_event: bool = False,
    clock=monotonic,
) -> dict:
    """Measure one client stream. The caller owns dispatch authorization and limits."""
    started = clock()
    offsets = []
    async for event in dispatch():
        received = clock() - started
        if visible_text(event):
            offsets.append(received)
    elapsed = clock() - started
    count = len(offsets)
    return {
        "boundary": "model_client_dispatch_to_visible_content",
        "unit": "seconds",
        "elapsed": elapsed,
        "content_events": count,
        "first_content_chunk": offsets[0] if count else None,
        "inter_content_chunk_gaps": [
            later - earlier for earlier, later in pairwise(offsets)
        ],
        "visible_tokens": count if one_token_per_content_event else None,
        "ttft": offsets[0] if one_token_per_content_event and count else None,
        "tpot": (offsets[-1] - offsets[0]) / (count - 1)
        if one_token_per_content_event and count >= 2
        else None,
        "token_timing_unavailable": (
            "token_boundaries_unverified"
            if not one_token_per_content_event
            else "fewer_than_two_visible_tokens"
            if count < 2
            else None
        ),
    }


@dataclass(frozen=True)
class LoadTurn:
    outcome: Literal["completed", "rejected", "timeout", "failed"]
    admitted: bool
    output_tokens: int | None = None


async def measure_load(
    cases: Sequence[str],
    submit: Callable[[str], Awaitable[LoadTurn]],
    *,
    concurrency: int,
    timeout_seconds: float,
    clock=monotonic,
) -> dict:
    """Measure a fixed offered workload, preserving case order and usage coverage."""
    if concurrency < 1 or timeout_seconds <= 0 or not cases:
        raise ValueError(
            "a nonempty workload and positive concurrency and timeout are required"
        )
    slots = asyncio.Semaphore(concurrency)
    started = clock()

    async def run(case):
        async with slots:
            dispatch = clock() - started
            try:
                async with asyncio.timeout(timeout_seconds):
                    turn = await submit(case)
                outcome, admitted, tokens = (
                    turn.outcome,
                    turn.admitted,
                    turn.output_tokens,
                )
            except TimeoutError:
                outcome, admitted, tokens = "timeout", None, None
            terminal = clock() - started
            return {
                "case": case,
                "dispatch_offset": dispatch,
                "terminal_offset": terminal,
                "outcome": outcome,
                "admitted": admitted,
                "output_tokens": tokens,
            }

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(run(case)) for case in cases]
    rows = [task.result() for task in tasks]
    elapsed = clock() - started
    counts = {
        outcome: sum(row["outcome"] == outcome for row in rows)
        for outcome in ("completed", "rejected", "timeout", "failed")
    }
    known_admission = sum(row["admitted"] is not None for row in rows)
    admitted = sum(row["admitted"] is True for row in rows)
    known_output = [
        row["output_tokens"] for row in rows if row["output_tokens"] is not None
    ]
    timings = sorted(row["terminal_offset"] - row["dispatch_offset"] for row in rows)
    return {
        "boundary": "bounded_submit_workload",
        "unit": "seconds",
        "elapsed": elapsed,
        "concurrency": concurrency,
        "offered": len(cases),
        "admitted": admitted,
        "admission_observed": known_admission,
        "counts": counts,
        "offered_per_second": len(cases) / elapsed if elapsed else None,
        "admitted_per_second": admitted / elapsed
        if elapsed and known_admission == len(cases)
        else None,
        "completed_per_second": counts["completed"] / elapsed if elapsed else None,
        "output_token_observations": len(known_output),
        "output_tokens_per_second": sum(known_output) / elapsed
        if elapsed and len(known_output) == len(cases)
        else None,
        "submit_latency_seconds": {
            "count": len(timings),
            "median": median(timings),
            "range": [timings[0], timings[-1]],
        },
        "observations": rows,
    }


def unavailable_engine_measurement() -> dict:
    """Engine timing requires separately observed server-native measurements."""
    return {
        "boundary": "inference_engine",
        "unit": "seconds",
        "fields": {
            key: {"value": None, "reason": "engine_native_signal_unavailable"}
            for key in (
                "queue",
                "prefill",
                "decode",
                "cache",
                "inter_token_latency",
                "gpu_utilization",
            )
        },
    }
