"""Score candidate call results against examples and trusted Python checks."""

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Literal, TypeAlias

from hypothesis import given, settings
from hypothesis.errors import FlakyFailure

from .hard import FLOAT_ABS_TOLERANCES
from .properties import CHECKERS, STRATEGIES
from .specs import JsonValue, Spec, SpecError

Status: TypeAlias = Literal[
    "pass",
    "syntax_error",
    "missing_function",
    "contract_fail",
    "property_fail",
    "example_fail",
    "timeout",
    "sandbox_violation",
]
FailureStatus: TypeAlias = Literal["syntax_error", "missing_function", "timeout", "sandbox_violation"]


@dataclass(frozen=True)
class CallResult:
    """The observed return value or exception from one candidate call."""

    value: JsonValue = None
    exception: str | None = None
    inputs_changed: bool = False
    exception_message: str | None = None


@dataclass(frozen=True)
class CheckResult:
    """The verdict and positional input for the first failing check, if any."""

    status: Status
    counterexample: list[JsonValue] | None = None
    message: str = ""
    expected: CallResult | None = None
    actual: CallResult | None = None


CandidateRunner: TypeAlias = Callable[[list[JsonValue]], CallResult]


class RunnerFailure(Exception):
    """A candidate could not be called because execution failed."""

    def __init__(self, status: FailureStatus, message: str) -> None:
        """Store the execution status and diagnostic from the runner."""
        super().__init__(message)
        self.status = status


class _CaseFailure(Exception):
    def __init__(self, result: CheckResult) -> None:
        super().__init__(result.message)
        self.result = result


def same_value(
    left: JsonValue, right: JsonValue, *, float_abs_tolerance: float | None = None
) -> bool:
    """Compare JSON types strictly, with optional absolute tolerance for floats."""
    if type(left) is not type(right):
        return False
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            same_value(a, b, float_abs_tolerance=float_abs_tolerance) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            same_value(value, right[key], float_abs_tolerance=float_abs_tolerance)
            for key, value in left.items()
        )
    if isinstance(left, float) and isinstance(right, float):
        if float_abs_tolerance is not None:
            return math.isclose(left, right, rel_tol=0.0, abs_tol=float_abs_tolerance)
        if left == right == 0.0:
            return math.copysign(1, left) == math.copysign(1, right)
    return left == right


def check_candidate(spec: Spec, run: CandidateRunner) -> CheckResult:
    """Check examples first, then run reproducible properties through the supplied runner."""
    oracle = CHECKERS.get(spec.id)
    if oracle is None:
        raise SpecError(f"no registered checker for spec {spec.id!r}")

    matches = partial(same_value, float_abs_tolerance=FLOAT_ABS_TOLERANCES.get(spec.id))
    for example in spec.examples:
        expected = CallResult(value=example.expected, exception=example.raises)
        failure = _compare_call(run, example.input, expected, "example_fail", matches)
        if failure is not None:
            return failure

    runner_failure: CheckResult | None = None
    first_failure: CheckResult | None = None

    @settings(derandomize=True, database=None, deadline=None, report_multiple_bugs=False)
    @given(arguments=STRATEGIES[spec.id])
    def check_property(arguments: list[JsonValue]) -> None:
        nonlocal runner_failure, first_failure
        if runner_failure is not None:
            raise _CaseFailure(runner_failure)

        try:
            expected = CallResult(value=oracle(*arguments))
        except (ArithmeticError, ValueError, KeyError) as error:
            expected = CallResult(exception=type(error).__name__)

        failure = _compare_call(run, arguments, expected, "property_fail", matches)
        if failure is None:
            return
        if failure.status in ("syntax_error", "missing_function", "timeout", "sandbox_violation"):
            runner_failure = failure
        if first_failure is None:
            first_failure = failure
        raise _CaseFailure(failure)

    try:
        check_property()
    except _CaseFailure as error:
        return error.result
    except FlakyFailure:
        if runner_failure is not None:
            return runner_failure
        if first_failure is None:
            raise
        return CheckResult(
            status=first_failure.status,
            counterexample=first_failure.counterexample,
            message="Candidate returned inconsistent results for a failing input.",
            expected=first_failure.expected,
            actual=first_failure.actual,
        )

    return CheckResult(status="pass", message="Examples and generated properties passed.")


def _compare_call(
    run: CandidateRunner,
    arguments: list[JsonValue],
    expected: CallResult,
    failure_status: Literal["example_fail", "property_fail"],
    matches: Callable[[JsonValue, JsonValue], bool],
) -> CheckResult | None:
    try:
        actual = run(deepcopy(arguments))
    except RunnerFailure as error:
        return CheckResult(error.status, arguments, str(error), expected=expected)

    if actual.inputs_changed:
        return CheckResult(
            "contract_fail", arguments, "Candidate modified its inputs.", expected, actual
        )
    if actual.exception != expected.exception or (
        expected.exception is None and not matches(actual.value, expected.value)
    ):
        expected_text = f"raised {expected.exception}" if expected.exception else repr(expected.value)
        actual_text = f"raised {actual.exception}" if actual.exception else repr(actual.value)
        if actual.exception and actual.exception_message:
            actual_text += f" ({actual.exception_message})"
        return CheckResult(
            failure_status, arguments, f"Expected {expected_text}, got {actual_text}.", expected, actual
        )
    return None
