"""Render one pinned fixed-step G-Eval call through a supplied schema boundary."""

import os
from importlib.metadata import version
from math import isclose

from backend.evaluation.semantic_scoring import NUMERIC_SCHEMA

DEEPEVAL_VERSION = "4.3.6"
METHOD_IDENTITY = f"deepeval-{DEEPEVAL_VERSION}-fractional-fixed-v2"


def measure_geval(request, serialize, generate):
    """Return the untouched score and reason after one actual G-Eval evaluation."""
    if version("deepeval") != DEEPEVAL_VERSION:
        raise ValueError("select the cached DeepEval 4.3.6 environment")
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
    from deepeval.metrics.g_eval.g_eval import GEvalTemplate
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    class FractionalTemplate(GEvalTemplate):
        @staticmethod
        def generate_evaluation_results(**kwargs):
            prompt = GEvalTemplate.generate_evaluation_results(**kwargs)
            expected = '- `"score"`: an integer between'
            # The pinned library's wire type is float while its stock prompt says integer.
            if expected not in prompt:
                raise ValueError("pinned G-Eval score template changed")
            return prompt.replace(
                expected,
                '- `"score"`: a finite number, which may be fractional, between',
                1,
            )

    result = None
    used = False

    class GuardedEvaluator(DeepEvalBaseLLM):
        def load_model(self):
            return None

        def get_model_name(self):
            return METHOD_IDENTITY

        def supports_log_probs(self):
            return False

        def generate(self, prompt, *, schema=None):
            nonlocal result, used
            if used or schema is None or not isinstance(prompt, str):
                raise ValueError("expected exactly one structured G-Eval generation")
            expected = {"score", "reason"}
            if set(schema.model_json_schema().get("required", [])) != expected:
                raise ValueError("pinned G-Eval result schema changed")
            used = True
            result = generate(
                {
                    "messages": [{"role": "user", "content": prompt}],
                    "schema": NUMERIC_SCHEMA,
                }
            )
            return schema.model_validate(result, strict=True)

        def generate_with_schema(self, prompt, *, schema=None):
            return self.generate(prompt, schema=schema)

        async def a_generate(self, *_args, **_kwargs):
            raise ValueError("asynchronous G-Eval calls are outside this pilot")

    model = GuardedEvaluator(METHOD_IDENTITY)
    metric = GEval(
        name=request["method"],
        evaluation_steps=request["steps"],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=model,
        evaluation_template=FractionalTemplate,
        async_mode=False,
        strict_mode=False,
    )
    if metric.model is not model or getattr(metric, "system_one_model", None):
        raise ValueError("G-Eval substituted the guarded custom model")
    fields = dict(request["input"])
    actual = fields.pop("answer", None)
    if actual is None:
        actual = serialize(fields.pop("graph"))
    score = metric.measure(
        LLMTestCase(input=serialize(fields), actual_output=actual),
        _show_indicator=False,
    )
    if (
        result is None
        or metric.reason != result["reason"]
        or not isclose(score, result["score"] / 10, rel_tol=0, abs_tol=1e-15)
    ):
        raise ValueError(
            "G-Eval changed the structured explanation or normalized score"
        )
    return result
