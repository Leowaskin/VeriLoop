"""Generate candidate source with Gemini or deterministic offline fixtures."""

import inspect
import json
import math
import os
import re
import time
from typing import Protocol

from google import genai
from google.genai import errors, types

from . import hard_fakes, medium_fakes
from .checker import CallResult, CheckResult
from .diagnostics import bounded_diagnostic
from .specs import JsonValue, Spec

DEFAULT_MODEL = "gemini-3.5-flash-lite"
_RETRY_CODES = {429, 500, 503}
_CONFIG_CODES = {400, 401, 403, 404, 412}
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\r\n]*)$")
_RULES = (
    "Implement the supplied signature as a Python function and return only Python source. "
    "Use no I/O. If imports are necessary, use only math, re, collections, itertools, or string."
)


class GeneratorError(RuntimeError):
    """Gemini did not provide candidate source for this spec."""

    def __init__(self, message: str = "", *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.http_status = http_status


class GeneratorConfigurationError(GeneratorError):
    """Gemini credentials or configuration require a user correction."""


class Generator(Protocol):
    """Generate and repair candidate source using only the spec and feedback."""

    name: str
    model: str | None

    def generate(self, spec: Spec) -> str:
        """Return an initial candidate."""

    def repair(self, spec: Spec, previous_code: str, failure: CheckResult) -> str:
        """Return a candidate revised in response to the first failed check."""


def redact_secret(value: JsonValue, secret: str) -> JsonValue:
    """Remove the API key from text and structured values before display or logging."""
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[redacted]")
    if isinstance(value, list):
        return [redact_secret(item, secret) for item in value]
    if isinstance(value, dict):
        return {key.replace(secret, "[redacted]"): redact_secret(item, secret)
                for key, item in value.items()}
    return value


def extract_code(text: str) -> str:
    """Prefer a Python Markdown fence, then an unlabelled fence or plain source."""
    blocks: list[tuple[str, str]] = []
    lines = iter(text.splitlines())
    for line in lines:
        match = _FENCE.fullmatch(line)
        if not match:
            continue
        marker, label = match.groups()
        end = re.compile(rf"^ {{0,3}}{marker[0]}{{{len(marker)},}}[ \t]*$")
        code = []
        for line in lines:
            if end.fullmatch(line):
                break
            code.append(line)
        blocks.append((label.strip().lower(), "\n".join(code).strip("\n")))
    for labels in ({"python", "python3", "py"}, {""}):
        for label, code in blocks:
            if label in labels:
                return code
    return text.strip("\n")


def _spec_payload(spec: Spec) -> dict[str, JsonValue]:
    return {
        "signature": spec.signature,
        "description": spec.description,
        "requires": list(spec.requires),
        "ensures": list(spec.ensures),
        "examples": [
            {"input": example.input, "raises": example.raises}
            if example.raises else {"input": example.input, "expected": example.expected}
            for example in spec.examples
        ],
    }


def _call_payload(call: CallResult, *, secret: str = "") -> dict[str, JsonValue]:
    if call.exception:
        result: dict[str, JsonValue] = {"exception": call.exception}
        if call.exception_message:
            result["message"] = bounded_diagnostic(call.exception_message, secret=secret)
    elif isinstance(call.value, float) and not math.isfinite(call.value):
        result = {"nonfinite_float": str(call.value)}
    else:
        result = {"value": call.value}
    if call.inputs_changed:
        result["inputs_changed"] = True
    return result


def _repair_payload(
    spec: Spec, previous_code: str, failure: CheckResult, *, secret: str = ""
) -> dict[str, JsonValue]:
    observed: dict[str, JsonValue] = {"status": failure.status}
    if failure.actual is not None:
        observed.update(_call_payload(failure.actual, secret=secret))
    if failure.message:
        observed["diagnostic"] = bounded_diagnostic(
            failure.message, secret=secret, source=previous_code
        )
    return {
        "spec": _spec_payload(spec),
        "previous_code": previous_code,
        "counterexample": {
            "input": failure.counterexample,
            "expected": _call_payload(failure.expected, secret=secret) if failure.expected is not None else None,
            "actual": observed,
        },
    }


class GeminiGenerator:
    """Use the Gemini Developer API with a key from the environment."""

    name = "gemini"

    def __init__(self) -> None:
        self._key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not self._key:
            raise GeneratorConfigurationError("Set GEMINI_API_KEY to run live Gemini generation.")
        self.model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip()
        if not re.fullmatch(r"(?:models/)?[a-zA-Z0-9][a-zA-Z0-9._-]*", self.model):
            raise GeneratorConfigurationError("Set GEMINI_MODEL to a valid Gemini model name.")
        if self._key in self.model:
            raise GeneratorConfigurationError("GEMINI_MODEL must contain a model name.")
        try:
            self._client = genai.Client(
                api_key=self._key,
                vertexai=False,
                http_options=types.HttpOptions(
                    timeout=60_000, retry_options=types.HttpRetryOptions(attempts=1)
                ),
            )
        except (ValueError, TypeError):
            raise GeneratorConfigurationError("Could not configure the Gemini client.") from None

    def close(self) -> None:
        """Close the SDK client."""
        self._client.close()

    def generate(self, spec: Spec) -> str:
        """Ask Gemini for the first candidate."""
        return self._request(_spec_payload(spec))

    def repair(self, spec: Spec, previous_code: str, failure: CheckResult) -> str:
        """Ask Gemini to revise the source using the observed failed call."""
        return self._request(_repair_payload(spec, previous_code, failure, secret=self._key))

    def _request(self, data: dict[str, JsonValue]) -> str:
        prompt = _RULES + "\n\n" + json.dumps(redact_secret(data, self._key), allow_nan=False)
        for attempt in range(3):
            try:
                response = self._client.models.generate_content(model=self.model, contents=prompt)
                text = response.text
            except errors.APIError as error:
                code = error.code
                if code in _CONFIG_CODES:
                    raise GeneratorConfigurationError(
                        f"Gemini rejected the key or model configuration (HTTP {code}). "
                        "Check GEMINI_API_KEY and GEMINI_MODEL.", http_status=code
                    ) from None
                if code in _RETRY_CODES and attempt < 2:
                    time.sleep(0.5 * 2**attempt)
                    continue
                raise GeneratorError(
                    f"Gemini request failed (HTTP {code})." if isinstance(code, int)
                    else "Gemini request failed.",
                    http_status=code if isinstance(code, int) else None,
                ) from None
            except Exception:
                # SDK transport or response errors may contain credentials or request data.
                raise GeneratorError("Gemini could not complete the request.") from None
            if not text or not text.strip():
                raise GeneratorError("Gemini returned no candidate text.")
            source = extract_code(text)
            if self._key in source:
                raise GeneratorError("Gemini returned a candidate containing a credential.")
            return source
        raise AssertionError("Gemini request attempts exhausted without a result.")


_FAKE_BODIES = {
    "chunk": "if n <= 0:\n    raise ValueError('n must be positive')\n"
             "return [xs[i:i + n] for i in range(0, len(xs), n)]",
    "clamp": "return min(max(x, lo), hi)",
    "count_vowels": "return sum(s.count(c) for c in 'aeiouAEIOU')",
    "dedupe_preserve_order": "result = []\nfor x in xs:\n    if x not in result:\n"
                             "        result.append(x)\nreturn result",
    "flatten_once": "result = []\nfor x in nested:\n    if isinstance(x, list):\n"
                    "        result.extend(x)\n    else:\n        result.append(x)\nreturn result",
    "is_palindrome": "text = ''.join(filter(str.isalnum, s)).casefold()\n"
                     "return text == text[::-1]",
    "reverse_words": "return ' '.join(s.split()[::-1])",
    "safe_divide": "return None if b == 0 else a / b",
    "sum_positive": "return sum(x for x in xs if x > 0)",
    "title_case_name": "import re\n"
                       """return " ".join(re.sub(r"[^-'’]+", lambda m: m[0].capitalize(), w) for w in s.split())""",
}


_REFERENCE_FIXTURES = {
    "bank_ledger": hard_fakes.bank_ledger,
    "evaluate_rpn": hard_fakes.evaluate_rpn,
    "grid_shortest_path": hard_fakes.grid_shortest_path,
    "json_deep_merge": hard_fakes.json_deep_merge,
    "lru_cache_sim": hard_fakes.lru_cache_sim,
    "parse_semver_compare": hard_fakes.parse_semver_compare,
    "token_bucket_sim": hard_fakes.token_bucket_sim,
    "word_wrap": hard_fakes.word_wrap,
    "binary_search_leftmost": medium_fakes.binary_search_leftmost,
    "csv_row_parse": medium_fakes.csv_row_parse,
    "dedupe_case_insensitive": medium_fakes.dedupe_case_insensitive,
    "format_bytes": medium_fakes.format_bytes,
    "group_by_key": medium_fakes.group_by_key,
    "merge_intervals": medium_fakes.merge_intervals,
    "parse_duration": medium_fakes.parse_duration,
    "rate_limit_allows": medium_fakes.rate_limit_allows,
    "roman_to_int": medium_fakes.roman_to_int,
    "schedule_conflicts": medium_fakes.schedule_conflicts,
    "top_k_frequent": medium_fakes.top_k_frequent,
    "validate_password": medium_fakes.validate_password,
}


class FakeGenerator:
    """Return repeatable source fixtures without credentials or network access."""

    name = "fake"
    model = None

    def generate(self, spec: Spec) -> str:
        """Start dedupe with a candidate that incorrectly preserves duplicates."""
        if spec.id == "dedupe_preserve_order":
            return _function(spec, "return xs")
        return _fixture_source(spec)

    def repair(self, spec: Spec, previous_code: str, failure: CheckResult) -> str:
        """Use the correct fixture after the checker identifies a failed input."""
        if spec.id == "dedupe_preserve_order" and failure.counterexample is None:
            return previous_code
        return _fixture_source(spec)


def _function(spec: Spec, body: str) -> str:
    return f"def {spec.signature}:\n" + "\n".join(f"    {line}" for line in body.splitlines())


def _fixture_source(spec: Spec) -> str:
    if spec.id in _REFERENCE_FIXTURES:
        return inspect.getsource(_REFERENCE_FIXTURES[spec.id])
    return _function(spec, _FAKE_BODIES[spec.id])
