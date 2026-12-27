"""Exercise all built-in checkers with trusted reference and trap callables."""

import json
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from veriloop.checker import (
    CallResult,
    CandidateRunner,
    RunnerFailure,
    check_candidate,
    same_value,
)
from veriloop.properties import CHECKERS, STRATEGIES
from veriloop.specs import JsonValue, SpecError, load_spec, load_specs

SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"


def _run_function(function: Callable[..., JsonValue]) -> CandidateRunner:
    def run(arguments: list[JsonValue]) -> CallResult:
        before = deepcopy(arguments)
        try:
            value = function(*arguments)
        except Exception as error:
            return CallResult(
                exception=type(error).__name__,
                inputs_changed=not same_value(arguments, before),
            )
        return CallResult(value=value, inputs_changed=not same_value(arguments, before))

    return run


def _reference_chunk(xs: list[JsonValue], n: int) -> list[JsonValue]:
    if n <= 0:
        raise ValueError
    chunks: list[list[JsonValue]] = []
    for index, value in enumerate(xs):
        if index % n == 0:
            chunks.append([])
        chunks[-1].append(value)
    return chunks


def _reference_dedupe(xs: list[JsonValue]) -> list[JsonValue]:
    uniques: list[JsonValue] = []
    for value in xs:
        if value not in uniques:
            uniques.append(value)
    return uniques


def _reference_flatten(xs: list[JsonValue]) -> list[JsonValue]:
    result: list[JsonValue] = []
    for value in xs:
        if isinstance(value, list):
            result.extend(value)
        else:
            result.append(value)
    return result


def _reference_palindrome(s: str) -> bool:
    folded = "".join(filter(str.isalnum, s)).casefold()
    return all(left == right for left, right in zip(folded, reversed(folded)))


def _reference_title_case(s: str) -> str:
    return " ".join(
        re.sub(r"[^-'’]+", lambda match: match[0].capitalize(), word)
        for word in s.split()
    )


def _drop_remainder(xs: list[JsonValue], n: int) -> list[JsonValue]:
    chunks = _reference_chunk(xs, n)
    return [part for part in chunks if len(part) == n]


def _dedupe_sorted(xs: list[JsonValue]) -> list[JsonValue]:
    uniques = _reference_dedupe(xs)
    return sorted(uniques, key=repr)


def _flatten_recursively(xs: list[JsonValue]) -> list[JsonValue]:
    result: list[JsonValue] = []
    for value in xs:
        if isinstance(value, list):
            result.extend(_flatten_recursively(value))
        else:
            result.append(value)
    return result


CASES: dict[str, tuple[Callable[..., JsonValue], Callable[..., JsonValue]]] = {
    "chunk": (_reference_chunk, _drop_remainder),
    "clamp": (lambda x, lo, hi: min(max(x, lo), hi), lambda x, lo, hi: max(min(x, lo), hi)),
    "count_vowels": (
        lambda s: sum(s.count(char) for char in "aeiouAEIOU"),
        lambda s: sum(s.count(char) for char in "aeiou"),
    ),
    "dedupe_preserve_order": (_reference_dedupe, _dedupe_sorted),
    "flatten_once": (_reference_flatten, _flatten_recursively),
    "is_palindrome": (_reference_palindrome, lambda s: s.casefold() == s.casefold()[::-1]),
    "reverse_words": (lambda s: " ".join(s.split()[::-1]), lambda s: " ".join(s.split(" ")[::-1])),
    "safe_divide": (lambda a, b: a / b if b else None, lambda a, b: a // b if b else None),
    "sum_positive": (lambda xs: sum(filter(lambda x: x > 0, xs)), lambda xs: sum(xs)),
    "title_case_name": (
        _reference_title_case,
        lambda s: " ".join(
            "-".join(segment.capitalize() for segment in word.split("-")) for word in s.split()
        ),
    ),
}


@pytest.mark.parametrize("spec_id", CASES)
def test_reference_passes(spec_id: str) -> None:
    spec = load_spec(SPEC_DIR / f"{spec_id}.json")
    reference, _ = CASES[spec_id]

    result = check_candidate(spec, _run_function(reference))

    assert result.status == "pass", result
    assert result.counterexample is None


@pytest.mark.parametrize("spec_id", CASES)
def test_generated_property_catches_trap(spec_id: str) -> None:
    spec = replace(load_spec(SPEC_DIR / f"{spec_id}.json"), examples=())
    reference, trap = CASES[spec_id]

    result = check_candidate(spec, _run_function(trap))

    assert result.status == "property_fail", result
    assert isinstance(result.counterexample, list)
    assert len(result.counterexample) == len(spec.parameters)
    expected = _run_function(reference)(deepcopy(result.counterexample))
    actual = _run_function(trap)(deepcopy(result.counterexample))
    assert expected.exception != actual.exception or not same_value(expected.value, actual.value)


def test_default_registry_covers_specs() -> None:
    assert set(load_specs(SPEC_DIR)) == set(CASES) == set(CHECKERS) == set(STRATEGIES)


def test_default_registry_rejects_unknown_spec_id(tmp_path: Path) -> None:
    data = json.loads((SPEC_DIR / "clamp.json").read_text(encoding="utf-8"))
    data["id"] = "unregistered"
    path = tmp_path / "unregistered.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SpecError, match="no registered checker for spec 'unregistered'"):
        load_spec(path)


def test_first_example_failure_uses_positional_input() -> None:
    spec = load_spec(SPEC_DIR / "clamp.json")

    result = check_candidate(spec, _run_function(CASES["clamp"][1]))

    assert result.status == "example_fail"
    assert result.counterexample == [-4, -2, 3]


def test_input_mutation_fails_even_with_the_correct_output() -> None:
    spec = load_spec(SPEC_DIR / "chunk.json")

    def mutating_chunk(xs: list[JsonValue], n: int) -> list[JsonValue]:
        result = _reference_chunk(xs, n)
        xs.clear()
        return result

    result = check_candidate(spec, _run_function(mutating_chunk))

    assert result.status == "contract_fail"
    assert result.counterexample == [[1, 2, 3, 4, 5], 2]
    assert spec.examples[0].input == [[1, 2, 3, 4, 5], 2]


def test_generated_runner_failure_keeps_original_input() -> None:
    spec = replace(load_spec(SPEC_DIR / "clamp.json"), examples=())
    calls = []

    def timed_out(arguments: list[JsonValue]) -> CallResult:
        calls.append(arguments)
        raise RunnerFailure("timeout", "Candidate timed out.")

    result = check_candidate(spec, timed_out)

    assert result.status == "timeout"
    assert calls == [result.counterexample]


def test_generated_failure_is_reproducible() -> None:
    spec = replace(load_spec(SPEC_DIR / "count_vowels.json"), examples=())
    run = _run_function(CASES["count_vowels"][1])

    first = check_candidate(spec, run)

    assert first.status == "property_fail"
    assert check_candidate(spec, run) == first
