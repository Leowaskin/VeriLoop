"""Run a spec through generation and repair and record each attempt."""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypeAlias
from uuid import uuid4

from .checker import CheckResult, Status, check_candidate
from .diagnostics import bounded_diagnostic, omit_candidate_source
from .generator import Generator, GeneratorConfigurationError, GeneratorError, redact_secret
from .sandbox import RunnerFactory
from .specs import JsonValue, Spec

Outcome: TypeAlias = Literal["pass", "fail", "timeout", "syntax_error", "api_error"]
DEFAULT_LOG = Path("runs.jsonl")


@dataclass(frozen=True)
class Attempt:
    """The event emitted for a verification attempt or an interrupted request."""

    run_id: str
    spec_id: str
    attempt: int
    is_final: bool
    generator: str
    model: str | None
    outcome: Outcome
    counterexample: list[JsonValue] | None
    duration_ms: int
    timestamp: str
    code_hash: str | None
    check_status: Status | None
    message: str
    api_status: int | None = None


def run_spec(
    spec: Spec,
    generator: Generator,
    make_runner: RunnerFactory,
    *,
    rounds: int,
    record: Callable[[Attempt], None],
) -> Outcome:
    """Check attempt zero, then repair within the budget and stop on the first pass."""
    if rounds < 0:
        raise ValueError("rounds must be non-negative")

    run_id = uuid4().hex
    previous_source = ""
    failure: CheckResult | None = None
    for index in range(rounds + 1):
        started = time.monotonic()
        result: CheckResult | None = None
        provider_error: GeneratorError | None = None
        code_hash = None
        try:
            source = (
                generator.generate(spec)
                if failure is None else generator.repair(spec, previous_source, failure)
            )
        except GeneratorError as error:
            provider_error = error
            outcome: Outcome = "api_error"
            message = str(error)
        else:
            result = check_candidate(spec, make_runner(source, spec.function_name))
            code_hash = hashlib.sha256(source.encode("utf-8", errors="surrogatepass")).hexdigest()
            outcome = _outcome(result.status)
            message = omit_candidate_source(result.message, source)
            previous_source, failure = source, result

        final = provider_error is None and (outcome == "pass" or index == rounds)
        record(Attempt(
            run_id=run_id,
            spec_id=spec.id,
            attempt=index,
            is_final=final,
            generator=generator.name,
            model=generator.model,
            outcome=outcome,
            counterexample=result.counterexample if result is not None else None,
            duration_ms=round((time.monotonic() - started) * 1000),
            timestamp=datetime.now(UTC).isoformat(),
            code_hash=code_hash,
            check_status=result.status if result is not None else None,
            message=message,
            api_status=provider_error.http_status if provider_error is not None else None,
        ))
        if isinstance(provider_error, GeneratorConfigurationError):
            raise provider_error
        if final or provider_error is not None:
            return outcome
    raise AssertionError("Repair budget ended without a terminal outcome.")


def append_attempt(path: Path, attempt: Attempt, *, secret: str = "") -> None:
    """Append one JSONL event with a bounded diagnostic and the source hash."""
    entry = asdict(attempt)
    entry["diagnostic"] = bounded_diagnostic(entry.pop("message"), secret=secret)
    if entry["api_status"] is None:
        del entry["api_status"]
    line = json.dumps(redact_secret(entry, secret), ensure_ascii=True, allow_nan=False)
    with path.open("a", encoding="utf-8") as log:
        log.write(line + "\n")


def _outcome(status: Status) -> Outcome:
    if status in ("pass", "timeout", "syntax_error"):
        return status
    return "fail"
