"""Verify an Analyst's exact saved context against finalized application delivery."""

import json
from dataclasses import dataclass
from string import Formatter

from backend.evaluation.evaluation_reporting import content_sha256
from backend.evaluation.learner_tasks import Observation, text_digest

APPLICATION_TEXT_DIMENSIONS = {"claim_faithfulness", "analyst_usefulness"}


@dataclass(frozen=True)
class VerifiedAnalystInput:
    reference: dict
    context: str

    def judge_item(self):
        return {
            "evidence_id": f"analyst-context:{self.reference['context_sha256']}",
            "kind": "tool_output",
            "excerpt": self.context,
            "source_ids": self.reference["source_ids"],
            "coverage": "complete_context_as_supplied",
        }


class AnalystCaptureUnavailable(ValueError):
    """A required exact review field was omitted by the private capture boundary."""


def _captured(field):
    if field.get("availability") == "omitted_size_limit":
        raise AnalystCaptureUnavailable("private_capture_size_limit")
    if field.get("availability") == "capture_failed":
        raise AnalystCaptureUnavailable("response_binding_capture_failed")
    return field.get("value") if field.get("availability") == "captured" else None


def _one(values):
    items = list(values)
    if len(items) != 1:
        raise ValueError("expected one contributing capture")
    return items[0]


def _matches_analyst_answer(raw, answer):
    text = raw.strip()
    if text.startswith("```"):
        text = text[text.index("\n") + 1 :] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[: text.rfind("```")]
    return text.strip() == answer


def verify_analyst_input(observation: Observation) -> VerifiedAnalystInput | None:
    """Derive a private reference from matching tool, model and presentation events."""
    response, record = observation.response, observation.runtime
    if (
        observation.population != "generated_response"
        or observation.delivery_capture != "captured"
        or response is None
        or response.agent != "analyst"
        or observation.artifact is not None
        or observation.earlier_artifacts
        or record.output_modality != "text"
        or record.trace_status != "success"
        or not record.terminated
        or record.final_response != response.content
        or record.worker_sequence[-1:] != ["analyst"]
        or record.provenance.get("timing_boundary") != "reflex_application"
        or observation.private_review is None
    ):
        return None

    review = observation.private_review
    submission = observation.submission
    admitted = observation.admitted_response_evidence
    try:
        if (
            not admitted
            or _captured(review["submission"]) != submission.model_dump(mode="json")
            or _captured(review["admitted_evidence"])[response.response_id] != admitted
            or _captured(review["rendered_responses"])[-1]
            != response.model_dump(mode="json")
        ):
            return None
        source_ids = [source["source_id"] for source in admitted["sources"]]
        if (
            not source_ids
            or not all(source_ids)
            or len(set(source_ids)) != len(source_ids)
        ):
            return None

        binding = _captured(review["response_bindings"][response.response_id])
        stage = binding["stage_invocation"]
        message = binding["message_id"]
        if (
            not stage
            or not message
            or binding["answer_sha256"] != text_digest(response.content)
        ):
            return None
        events = review["events"]
        model_end = _one(
            event
            for event in events
            if event["kind"] == "on_chat_model_end"
            and event["stage"] == "analyst"
            and stage in event["parent_invocations"]
            and event["message_id"] == message
        )
        invocation = model_end["invocation"]
        model_output = _captured(model_end["application_payload"])
        if (
            not invocation
            or model_output["role"] != "ai"
            or not _matches_analyst_answer(model_output["content"], response.content)
        ):
            return None
        position, model_start = _one(
            (position, event)
            for position, event in enumerate(events)
            if event["kind"] == "on_chat_model_start"
            and event["stage"] == "analyst"
            and stage in event["parent_invocations"]
            and event["invocation"] == invocation
        )
        if position >= events.index(model_end):
            return None
        model_input = _captured(model_start["application_payload"])
        user_template, system_template = (
            _captured(review["effective_analyst_prompt"])
            if "effective_analyst_prompt" in review
            else _captured(review["effective_prompts"])["analyst"]
        )
        if {field for _, field, _, _ in Formatter().parse(user_template) if field} != {
            "context",
            "input_text",
        }:
            return None

        # The latest retriever boundary must match both the actual tool result and
        # the actual Analyst input. Previews and heuristic runtime snippets are excluded.
        retrieval_position, retrieval = next(
            (index, events[index])
            for index in range(position - 1, -1, -1)
            if events[index]["kind"] == "on_chain_end"
            and events[index]["name"] == events[index]["stage"] == "retriever"
        )
        context = _captured(retrieval["application_payload"])["context"]
        if not context:
            return None
        tool_context = json.loads(context)
        if (
            list(tool_context) != ["search_knowledge_base"]
            or not tool_context["search_knowledge_base"].strip()
        ):
            return None
        tool_events = [
            event
            for event in events[:retrieval_position]
            if event["kind"] == "on_tool_end"
            and event["name"] == "search_knowledge_base"
            and retrieval["invocation"] in event["parent_invocations"]
        ]
        tool_event = _one(tool_events)
        tool_payload = _captured(tool_event["application_payload"])
        if not tool_event["invocation"] or (
            tool_payload["role"] != "tool"
            or tool_payload["content"] != tool_context["search_knowledge_base"]
            or tool_payload["artifact"] != admitted
        ):
            return None
        question = submission.input.user_message
        if model_input != {
            "messages": [
                [
                    {
                        "role": "system",
                        "content": system_template["system_instruction"],
                    },
                    {
                        "role": "human",
                        "content": user_template.format(
                            context=context, input_text=question
                        ),
                    },
                ]
            ]
        }:
            return None
    except AnalystCaptureUnavailable:
        raise
    except (AttributeError, IndexError, KeyError, StopIteration, TypeError, ValueError):
        return None

    verified = VerifiedAnalystInput(
        reference={
            "availability": "verified",
            "policy": "exact_analyst_context_v1",
            "response_id": response.response_id,
            "model_invocation": invocation,
            "retrieval_invocation": tool_event["invocation"],
            "source_ids": source_ids,
            "question_sha256": text_digest(question),
            "answer_sha256": text_digest(response.content),
            "model_input_sha256": content_sha256(model_input),
            "model_output_sha256": content_sha256(model_output),
            "context_sha256": text_digest(context),
            "context_bytes": len(context.encode()),
        },
        context=context,
    )
    verified.reference["judge_evidence_sha256"] = content_sha256(verified.judge_item())
    return verified
