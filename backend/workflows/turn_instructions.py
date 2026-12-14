"""Recognize explicit source and visualization instructions in the current turn."""

import re
from collections.abc import Sequence

from langchain_core.messages import BaseMessage

_QUOTED = re.compile(
    r"""(?m)^[ \t]*>.*$|```[\s\S]*?```|`[^`\n]*`|"[^"\n]*"|“[^”\n]*”|"""
    r"‘(?:[^’\n]|(?<=\w)’(?=\w))*’|(?<!\w)'(?:[^'\n]|(?<=\w)'(?=\w))*'(?!\w)"
)
_CLAUSE_BOUNDARY = r"(?:^|[.!?;\n])"
_PLEASE = r"\s*(?:please\s+)?"
_POLITE_QUESTION = r"(?:can|could|would) you\s+"
_REQUEST_HEAD = _PLEASE + rf"(?:{_POLITE_QUESTION})?(?:please\s+)?"
_LOCAL_SOURCES = r"(?:(?:my |the )?local (?:notes|knowledge base|sources)|my notes|the knowledge base)"
_LOCAL_ACTION = r"(?:use|search|check|consult)"
_EXCLUSIVE_SOURCE = rf"(?:only {_LOCAL_SOURCES}|{_LOCAL_SOURCES} only)"
_WEB_LOOKUP = (
    r"(?:search|look up|look it up|browse|research)\s+"
    r"(?:(?:on |using )?the (?:web|internet)|online)\b"
)
_NO_WEB = re.compile(
    rf"(?:{_REQUEST_HEAD}(?:do not|don't|never) |{_PLEASE}{_POLITE_QUESTION}(?:please\s+)?not )"
    rf"(?:{_WEB_LOOKUP}|use (?:the web|the internet|web search|online sources)\b)"
    rf"|{_REQUEST_HEAD}(?:avoid|no) (?:web|online|internet) (?:search|lookup|research)\b"
)
_LOCAL_ONLY = re.compile(
    _REQUEST_HEAD
    + rf"(?:{_LOCAL_ACTION} {_EXCLUSIVE_SOURCE}|only {_LOCAL_ACTION} {_LOCAL_SOURCES}|"
    rf"{_LOCAL_SOURCES} only|keep (?:it|this) local)\b"
)
_QUALIFIER = r"if (?:possible|you can)"
_QUALIFIED_INTRO = re.compile(rf"\b({_QUALIFIER})\s*,")
_CONDITIONAL = re.compile(rf"\b{_QUALIFIER}\b")
# A comma or conjunction starts a separate instruction when it introduces a
# source directive. Other coordinated text stays part of the same request.
_COORDINATED_BOUNDARY = (
    r"(?:,\s*(?:(?:and|but|otherwise)\s+)?|\s+(?:and|but|otherwise)\s+)"
)
_SOURCE_CLAUSES = re.compile(
    rf"[.!?;\n]+|{_COORDINATED_BOUNDARY}"
    rf"(?={_REQUEST_HEAD}(?:only\s+)?(?:{_LOCAL_ACTION}|do not|don't|not|never|avoid|no|keep)\b)"
)
_GRAPH_ACTION = (
    r"(?:visuali[sz]e\b|"
    r"(?:draw|create|generate|show(?: me)?) (?:a |the )?"
    r"(?:grounded |concept |knowledge )?(?:map|graph|visuali[sz]ation)(?![-\w]))"
)
_GRAPH_REQUEST = re.compile(_CLAUSE_BOUNDARY + _REQUEST_HEAD + _GRAPH_ACTION)
_NO_GRAPH = re.compile(
    _CLAUSE_BOUNDARY + rf"\s*(?:please\s+)?(?:do not|don't) {_GRAPH_ACTION}"
)
_SOURCE_ATTACHMENT = re.compile(rf"\b(?:using|from) {_EXCLUSIVE_SOURCE}\s*$")
_ATTACHMENT_REQUEST = re.compile(
    _REQUEST_HEAD
    + rf"(?:(?:explain|answer|respond|compare)\b(?!\s+(?:if|why|whether)\b)|{_GRAPH_ACTION})"
)
_FOLLOWING_REQUEST = re.compile(
    rf"{_COORDINATED_BOUNDARY}(?={_ATTACHMENT_REQUEST.pattern})"
)
_EMBEDDED_MENTION = re.compile(r"\b(?:of|about|for|by|when|whether|without)\s*$")


def _restricts_sources(text: str) -> bool:
    # Keep an introductory qualifier with the directive after its comma.
    for clause in _SOURCE_CLAUSES.split(_QUALIFIED_INTRO.sub(r"\1 ", text)):
        qualifier = _CONDITIONAL.search(clause)
        directive = _NO_WEB.match(clause) or _LOCAL_ONLY.match(clause)
        # A qualifier after a separate request does not qualify this directive.
        if directive and (
            not qualifier
            or _FOLLOWING_REQUEST.search(clause, directive.end(), qualifier.start())
        ):
            return True
        if qualifier:
            continue

        attachment = _SOURCE_ATTACHMENT.search(clause)
        if attachment:
            request = clause[: attachment.start()]
            if not request.strip() or (
                _ATTACHMENT_REQUEST.match(request)
                and ":" not in request
                and not _EMBEDDED_MENTION.search(request)
            ):
                return True
    return False


def explicit_turn_instructions(messages: Sequence[BaseMessage]) -> tuple[bool, bool]:
    """Return whether the latest human message requests a graph and restricts sources."""
    content = next(
        (message.content for message in reversed(messages) if message.type == "human"),
        "",
    )
    if not isinstance(content, str):
        return False, False
    # Keep a placeholder so a quoted phrase cannot join words across its boundary.
    text = _QUOTED.sub(" \ufffc ", content).casefold().replace("’", "'")
    graph = bool(_GRAPH_REQUEST.search(text) and not _NO_GRAPH.search(text))
    return graph, _restricts_sources(text)
