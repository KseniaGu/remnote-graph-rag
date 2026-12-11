"""Exercise one real G-Eval render with a fixed local reply and no transport."""

import json
import os
from importlib.metadata import version

from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.semantic_pilot import MAX_INPUT, _json, _steps_request


def main():
    if version("deepeval") != "4.3.6":
        raise ValueError("select the cached WP1A DeepEval 4.3.6 environment")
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

    from deepeval.metrics import GEval
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    request = _steps_request(
        "relevance",
        {
            "question": "Which color was requested?",
            "history": [
                {"role": "user", "content": "Please select a blue marker."},
                {"role": "assistant", "content": "I will use blue."},
            ],
            "answer": "You requested blue.",
        },
    )
    calls = []

    # Same fixed-step, schema-only, no-logprobs interface as the measured WP1A adapter.
    class OfflineJudge(DeepEvalBaseLLM):
        def load_model(self):
            return None

        def get_model_name(self):
            return "wp3d-local-reply-fixture"

        def supports_log_probs(self):
            return False

        def generate(self, prompt, *, schema=None):
            if calls or schema is None or not isinstance(prompt, str):
                raise ValueError("expected one structured G-Eval generation")
            wire_schema = schema.model_json_schema()
            if set(wire_schema["required"]) != {"score", "reason"}:
                raise ValueError("G-Eval response schema drifted")
            bound = len(prompt.encode()) + len(_json(wire_schema).encode()) + 512
            if bound > MAX_INPUT:
                raise ValueError("G-Eval render exceeds mock input envelope")
            raw = '{"score":10,"reason":"It identifies blue, the color requested in the prior turn."}'
            calls.append(
                {
                    "prompt_sha256": content_sha256(prompt),
                    "schema_sha256": content_sha256(wire_schema),
                    "rendered_byte_bound": bound,
                    "raw": raw,
                }
            )
            return schema.model_validate_json(raw, strict=True)

        def generate_with_schema(self, prompt, *, schema=None):
            return self.generate(prompt, schema=schema)

        async def a_generate(self, *_args, **_kwargs):
            raise ValueError("asynchronous judge calls are unavailable in this probe")

    judge = OfflineJudge("wp3d-local-reply-fixture")
    metric = GEval(
        name="Conversational relevance",
        evaluation_steps=request["steps"],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=judge,
        async_mode=False,
        threshold=1,
        strict_mode=False,
    )
    if metric.model is not judge or getattr(metric, "system_one_model", None):
        raise ValueError("G-Eval substituted the offline fixture model")
    test_case = LLMTestCase(
        input=_json(
            {key: value for key, value in request["input"].items() if key != "answer"}
        ),
        actual_output=request["input"]["answer"],
    )
    score = metric.measure(test_case, _show_indicator=False)
    if len(calls) != 1 or score != 1.0 or not metric.reason:
        raise ValueError(
            "G-Eval replay did not produce one normalized structured grade"
        )
    print(
        json.dumps(
            {
                "method": request["method"],
                "framework": "deepeval==4.3.6",
                "fixture_dispatches": len(calls),
                "hosted_dispatches": 0,
                "call": calls[0],
                "score": score,
                "reason": metric.reason,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
