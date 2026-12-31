"""Sanitize diagnostics before including them in feedback or attempt logs."""

import json
import os
import re

MAX_DIAGNOSTIC_CHARS = 4096
_TRUNCATED = " [truncated]"
_CREDENTIAL_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|AUTH", re.I)
_BEARER = re.compile(r"\bbearer[ \t]+[^\s,;]+", re.I)
_CREDENTIAL_PAIR = re.compile(
    r"""(\b[\w-]*(?:api[ _-]?key|token|secret|password|credential)[\w-]*["']?[ \t]*[:=])"""
    r"[^\r\n]*",
    re.I,
)
_GOOGLE_KEY = re.compile(r"AIza[0-9A-Za-z_-]{35}")


def _replace_literal(message: str, value: str, replacement: str) -> str:
    if not value:
        return message
    variants = {value, repr(value)[1:-1], json.dumps(value)[1:-1]}
    for variant in sorted(variants, key=lambda text: (-len(text), text)):
        message = message.replace(variant, replacement)
    return message


def omit_candidate_source(message: str, source: str) -> str:
    """Remove verbatim or escaped copies of candidate source from a diagnostic."""
    return _replace_literal(message, source.strip(), "[candidate source omitted]")


def bounded_diagnostic(message: str, *, secret: str = "", source: str = "") -> str:
    """Redact credentials and echoed source before bounding printable text."""
    if not message:
        return ""
    message = omit_candidate_source(message, source)
    credentials = {value for name, value in os.environ.items() if _CREDENTIAL_NAME.search(name)}
    credentials.add(secret)
    for value in sorted(credentials, key=lambda text: (-len(text), text)):
        message = _replace_literal(message, value, "[redacted]")
    message = _BEARER.sub("Bearer [redacted]", message)
    message = _CREDENTIAL_PAIR.sub(r"\1 [redacted]", message)
    message = _GOOGLE_KEY.sub("[redacted]", message)
    message = "".join(char if char.isprintable() else " " for char in message).strip()
    if len(message) > MAX_DIAGNOSTIC_CHARS:
        return message[: MAX_DIAGNOSTIC_CHARS - len(_TRUNCATED)] + _TRUNCATED
    return message
