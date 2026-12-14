import re

from backend.utils.evaluation_transfer import redact

PASSAGE_GAP = " … "
MIN_PASSAGE_EXCERPT_CHARS = 160
_BREAK_LOOKBACK = 32
_SENTENCE_OR_LINE_BREAK = re.compile(r"\n|(?<=[.!?]) ")
_WORD_BREAK = re.compile(r" ")


def passage_excerpt(
    cleaned_parent: str,
    body_start: int,
    passage_start: int,
    passage_end: int,
    limit: int,
) -> str:
    """Render a short lead and the winning passage in cleaned-parent coordinates."""
    text = redact(cleaned_parent)[body_start:]
    passage_start = max(0, passage_start - body_start)
    passage_end -= body_start
    lead_end = limit // 4
    window_size = limit - lead_end - len(PASSAGE_GAP)
    center = (passage_start + passage_end) // 2
    start = min(max(0, center - window_size // 2), len(text) - window_size)
    end = start + window_size

    if start <= lead_end:
        end = _readable_break(
            text,
            max(limit - _BREAK_LOOKBACK, min(limit, passage_end)),
            limit,
            prefer_right=True,
        )
        return text[:end].rstrip().replace("\n", " ")

    lead_end = _readable_break(
        text, lead_end - _BREAK_LOOKBACK, lead_end, prefer_right=True
    )
    start = _readable_break(
        text,
        start,
        min(start + _BREAK_LOOKBACK, max(start, passage_start)),
        prefer_right=False,
    )
    if end < len(text):
        end = _readable_break(
            text,
            max(end - _BREAK_LOOKBACK, min(end, passage_end)),
            end,
            prefer_right=True,
        )
    return (text[:lead_end].rstrip() + PASSAGE_GAP + text[start:end].strip()).replace(
        "\n", " "
    )


def _readable_break(text: str, start: int, end: int, *, prefer_right: bool) -> int:
    for pattern in (_SENTENCE_OR_LINE_BREAK, _WORD_BREAK):
        breaks = [match.start() for match in pattern.finditer(text, start, end)]
        if breaks:
            return breaks[-1] if prefer_right else breaks[0]
    return end if prefer_right else start
