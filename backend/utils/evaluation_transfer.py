"""Exact, length-preserving text substitutions for an approved evaluation scope."""

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256

_VERSION = "wp3d-transfer-redaction-v1"
_POLICY = ContextVar("evaluation_transfer_policy", default=None)
_WRAP = r"(?:[ \t]{0,8}(?:\r?\n|\\r\\n|\\n)[ \t]{0,8})?"
_CLIP_SUFFIX = " ...[truncated]"


def _literal_pattern(value):
    # Only encodings of approved literals are matched. This is not an address scanner.
    parts = []
    for char in value:
        forms = {
            re.escape(char),
            re.escape(f"&#{ord(char)};"),
            re.escape(f"&#x{ord(char):x};"),
        }
        if ord(char) <= 0xFFFF:
            forms.add(re.escape(f"\\u{ord(char):04x}"))
        forms.add(re.escape("".join(f"%{byte:02x}" for byte in char.encode())))
        if char in '/\\"':
            forms.add(re.escape("\\" + char))
        parts.append("(?:" + "|".join(sorted(forms)) + ")")
    return _WRAP.join(parts)


class TransferPolicy:
    """Load one versioned private list and retain only its digest for provenance."""

    def __init__(self, payload: bytes):
        try:
            if len(payload) > 16_384:
                raise ValueError

            def unique_keys(items):
                fields = dict(items)
                if len(fields) != len(items):
                    raise ValueError
                return fields

            row = json.loads(payload, object_pairs_hook=unique_keys)
            if (
                set(row) != {"version", "values"}
                or row["version"] != _VERSION
                or not isinstance(values := row["values"], list)
                or not 1 <= len(values) <= 64
                or any(
                    not isinstance(value, str)
                    or not 4 <= len(value) <= 1024
                    or value != value.strip()
                    or not value.isprintable()
                    or not any(char.isalnum() for char in value)
                    for value in values
                )
                or len(set(values)) != len(values)
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError, RecursionError):
            raise ValueError("invalid evaluation transfer policy") from None

        self.sha256 = sha256(payload).hexdigest()
        self._pattern = re.compile(
            "|".join(
                _literal_pattern(value)
                for value in sorted(values, key=len, reverse=True)
            ),
            re.IGNORECASE,
        )

    def redact(self, text):
        return self._pattern.sub(
            lambda match: "".join(char if char in "\r\n" else "*" for char in match[0]),
            text,
        )

    def contains(self, value):
        if isinstance(value, str):
            return self._pattern.search(value) is not None
        if isinstance(value, dict):
            return any(
                self.contains(key) or self.contains(item) for key, item in value.items()
            )
        return isinstance(value, list) and any(self.contains(item) for item in value)


@contextmanager
def bind_transfer_policy(policy):
    token = _POLICY.set(policy)
    try:
        yield
    finally:
        _POLICY.reset(token)


def current_transfer_policy():
    return _POLICY.get()


def transfer_policy_active():
    return current_transfer_policy() is not None


def redact(text):
    policy = _POLICY.get()
    return policy.redact(text) if policy is not None and text is not None else text


def redact_prefix(full, prefix):
    """Mask the original text before returning an already selected display prefix."""
    return redact(full)[: len(prefix)]


def redact_clipped(full, clipped):
    if full == clipped:
        return redact(full)
    prefix = clipped.removesuffix(_CLIP_SUFFIX)
    return redact_prefix(full, prefix) + clipped[len(prefix) :]
