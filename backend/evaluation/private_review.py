"""Allowlisted application-side evidence for an explicitly selected review turn."""

import json
import os
import re
from hashlib import sha256

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from backend.evaluation.runtime_evaluation import SECRET_KEY_PARTS
from backend.utils.evaluation_transfer import transfer_policy_active

PRIVATE_REVIEW_MAX_BYTES = 128_000
_MAX_DIAGNOSTIC_BYTES = 48_000
_MAX_DIAGNOSTIC_ENVELOPE_BYTES = 80_000
_MAX_DIAGNOSTIC_EVENTS = 192
_SECRET = re.compile(r"(?i)\b(?:sk-[a-z0-9_-]{8,}|bearer\s+[a-z0-9._+-]{8,})")
_SENSITIVE_KEYS = {"reasoning", "thinking", "reasoning_content", "chain_of_thought"}
_SETTINGS = {
    "model_name",
    "provider",
    "prompt_version",
    "temperature",
    "max_tokens",
    "top_p",
    "request_timeout",
    "reasoning",
}


_ROLE_NAMES = (
    "orchestrator",
    "retriever",
    "researcher",
    "analyst",
    "mentor",
    "visualizer",
)
_RUNNABLE_ROLES = (
    *(role for role in _ROLE_NAMES if role != "researcher"),
    "researcher_with_tools",
    "researcher_structured",
)


def _bindings(runnable):
    """Inspect the loaded runnable bindings without calling the model."""
    pending, seen, result = [runnable], set(), []
    while pending:
        item = pending.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        kwargs = getattr(item, "kwargs", None)
        if isinstance(kwargs, dict):
            bound = {
                key: kwargs[key]
                for key in ("tools", "tool_choice", "response_format", "provider")
                if key in kwargs
            }
            if bound:
                result.append(bound)
        pending.append(getattr(item, "bound", None))
        for name in ("steps", "steps__"):
            steps = getattr(item, name, None)
            if isinstance(steps, dict):
                pending.extend(steps.values())
            elif isinstance(steps, (tuple, list)):
                pending.extend(steps)
    return result


def effective_role_configuration(workflow):
    """Return the loaded prompt templates, model parameters, and tool definitions."""
    prompts = getattr(workflow, "prompts", None) or {}
    settings = getattr(workflow, "models_settings", None)
    models = {}
    for role in _ROLE_NAMES:
        model = getattr(settings, role, None)
        variants = (
            {
                f"{role}_{mode}": getattr(model, mode, None)
                for mode in ("with_tools", "structured")
            }
            if role == "researcher"
            else {role: model}
        )
        for name, variant in variants.items():
            if not hasattr(variant, "model_dump"):
                continue
            fields = variant.model_dump(mode="json", include=_SETTINGS)
            reasoning = fields.pop("reasoning", None)
            if isinstance(reasoning, dict):
                reasoning = {
                    key: value
                    for key, value in reasoning.items()
                    if key in {"effort", "max_tokens", "exclude", "enabled"}
                }
            fields["reasoning_settings"] = reasoning
            models[name] = fields
    tools = getattr(workflow, "tools", None) or {}
    return (
        {role.name: prompt for role, prompt in prompts.items()},
        models,
        [convert_to_openai_tool(tool) for tool in tools.values()],
    )


def _review_value(value):
    if isinstance(value, BaseMessage):
        result = {"role": value.type, "content": value.content}
        if getattr(value, "tool_calls", None):
            result["tool_calls"] = value.tool_calls
        if isinstance(value, ToolMessage) and value.artifact is not None:
            result["artifact"] = value.artifact
        if isinstance(result["content"], list):
            result["content"] = [
                block
                for block in result["content"]
                if isinstance(block, str)
                or (
                    isinstance(block, dict)
                    and block.get("type") in {"text", "tool_call", "tool_result"}
                )
            ]
            if len(result["content"]) != len(value.content):
                result["non_visible_blocks_omitted"] = True
        return result
    if isinstance(value, (tuple, list)):
        return [_review_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _review_value(item) for key, item in value.items()}
    return value


def _sensitive(value):
    if isinstance(value, dict):
        keys = [key.casefold() for key in value]
        return (
            bool(_SENSITIVE_KEYS.intersection(keys))
            or any(part in key for key in keys for part in SECRET_KEY_PARTS)
            or any(_sensitive(item) for item in value.values())
        )
    if isinstance(value, list):
        return any(_sensitive(item) for item in value)
    if isinstance(value, str):
        return bool(
            _SECRET.search(value)
            or re.search(
                r'(?i)"(?:reasoning|thinking|reasoning_content|authorization|api_key|password|access_token|secret)"\s*:',
                value,
            )
        )
    return False


class ApplicationReview:
    """Retain exact selected fields within a bounded local application record."""

    def __init__(self):
        self.data = {
            "schema_version": "application-case-review-v1",
            "boundary": "reflex_application_and_langchain_callbacks",
            "provider_template": {"availability": "unavailable"},
            "events": [],
        }
        self.bytes_left = PRIVATE_REVIEW_MAX_BYTES
        self.finalized_bytes_left = PRIVATE_REVIEW_MAX_BYTES
        self.diagnostic_bytes_left = _MAX_DIAGNOSTIC_BYTES
        self.diagnostic_envelope_bytes_left = _MAX_DIAGNOSTIC_ENVELOPE_BYTES
        self.diagnostics = []
        self.diagnostic_event_limit = False
        self.secrets = [
            value
            for key, value in os.environ.items()
            if len(value) >= 8
            and any(
                token in key.lower() for token in ("key", "token", "secret", "password")
            )
        ]

    def field(
        self, value, *, diagnostic=False, finalized=False, diagnostic_envelope=False
    ):
        if value is None:
            return {"availability": "unavailable"}
        try:
            projected = _review_value(value)
            encoded = json.dumps(projected, ensure_ascii=False, allow_nan=False)
            if _sensitive(projected) or any(
                secret in encoded for secret in self.secrets
            ):
                return {"availability": "omitted_sensitive"}
            size = len(encoded.encode())
            budget = (
                "diagnostic_envelope_bytes_left"
                if diagnostic_envelope
                else "finalized_bytes_left"
                if finalized
                else "diagnostic_bytes_left"
                if diagnostic
                else "bytes_left"
            )
            remaining = getattr(self, budget)
            if size > remaining:
                return {"availability": "omitted_size_limit"}
            setattr(self, budget, remaining - size)
            return {"availability": "captured", "value": projected}
        except (TypeError, ValueError, RecursionError, AttributeError):
            return {"availability": "unavailable"}

    def observe_retrieval(self, identity, payload):
        if len(self.diagnostics) >= _MAX_DIAGNOSTIC_EVENTS:
            self.diagnostic_event_limit = True
            return
        self.diagnostics.append(
            {
                **identity,
                "result": (
                    {"availability": "capture_failed"}
                    if payload is None
                    else self.field(payload, diagnostic=True)
                ),
            }
        )

    def finish_retrieval(self, *, enabled, snapshot, separate_budget=False):
        if not enabled:
            self.data["retrieval_diagnostics"] = {"availability": "disabled"}
            return
        self.data["retrieval_diagnostics"] = self.field(
            {
                "storage_snapshot": snapshot,
                "event_limit_reached": self.diagnostic_event_limit,
                "events": self.diagnostics,
                "toolwide_records_have_no_query_ordinal": True,
            },
            diagnostic_envelope=separate_budget,
        )

    def configure(self, workflow):
        try:
            prompts, models, tools = effective_role_configuration(workflow)
        except (TypeError, ValueError, AttributeError):
            prompts = models = tools = None
        self.data["effective_prompts"] = self.field(prompts or None)
        if (
            transfer_policy_active()
            and prompts
            and self.data["effective_prompts"]["availability"] == "omitted_sensitive"
        ):
            # A different role's schema can contain a sensitive field name.
            self.data["effective_analyst_prompt"] = self.field(prompts.get("analyst"))
        self.data["effective_model_settings"] = self.field(models or None)
        self.data["application_tool_definitions"] = self.field(tools or None)
        self.data["role_bindings"] = {
            role: self.field(_bindings(getattr(workflow, role, None)) or None)
            for role in _RUNNABLE_ROLES
        }

    def retain_response_binding(self, response_id, message_id, invocation, content):
        bindings = self.data.setdefault("response_bindings", {})
        if len(bindings) < 16:
            bindings[response_id] = self.field(
                {
                    "message_id": message_id,
                    "stage_invocation": invocation,
                    "answer_sha256": sha256(content.encode()).hexdigest(),
                }
            )

    def observe(self, event):
        kind, data = event.get("event"), event.get("data")
        if not isinstance(data, dict):
            return
        if kind in {
            "on_chat_model_start",
            "on_chat_model_end",
            "on_tool_start",
            "on_tool_end",
        }:
            payload = data.get("input" if kind.endswith("start") else "output")
        elif kind == "on_chain_end" and isinstance(data.get("output"), dict):
            output = data["output"]
            payload = {
                key: output[key]
                for key in ("next_step", "request_scope", "retrieval_status", "context")
                if key in output
            }
            if not payload:
                return
        else:
            return
        if len(self.data["events"]) == 256:
            self.data["event_limit_reached"] = True
            return
        self.data["events"].append(
            {
                "kind": kind,
                "invocation": event.get("run_id"),
                "name": event.get("name"),
                "stage": event.get("metadata", {}).get("langgraph_node"),
                "parent_invocations": event.get("parent_ids", []),
                **(
                    {"message_id": getattr(payload, "id", None)}
                    if kind == "on_chat_model_end"
                    else {}
                ),
                "application_payload": self.field(payload),
            }
        )
