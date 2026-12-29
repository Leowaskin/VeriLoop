"""Exercise all built-in checkers with trusted reference and trap callables."""

import json
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from veriloop import hard_fakes as hard
from veriloop import medium_fakes as medium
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


def _merge_without_touching(intervals: list[list[int]]) -> list[list[int]]:
    result = []
    for start, end in sorted(intervals):
        if result and start < result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def _last_match(xs: list[int], target: int) -> int:
    return len(xs) - 1 - xs[::-1].index(target) if target in xs else -1


def _round_down(n: int) -> str:
    if 1024 <= n < 1024**2:
        return f"{n // 1024}.{n * 10 // 1024 % 10} KiB"
    return medium.format_bytes(n)


def _floor_division(tokens: list[str]) -> int:
    result = hard.evaluate_rpn(tokens)
    if len(tokens) == 3 and tokens[-1] == "/":
        return int(tokens[0]) // int(tokens[1])
    return result


def _get_does_not_refresh(capacity: int, operations: list[list]) -> list[int | None]:
    cache: dict[int, int] = {}
    results: list[int | None] = []
    for operation, key, *values in operations:
        if operation == "get":
            results.append(cache.get(key))
        else:
            cache.pop(key, None)
            cache[key] = values[0]
            if len(cache) > capacity:
                del cache[next(iter(cache))]
            results.append(None)
    return results


def _ignores_prerelease(left: str, right: str) -> int:
    hard.parse_semver_compare(left, right)
    return hard.parse_semver_compare(left.partition("-")[0], right.partition("-")[0])


def _splits_long_words(text: str, width: int) -> list[str]:
    if width <= 0:
        raise ValueError
    chunks = (word[start:start + width] for word in text.split()
              for start in range(0, len(word), width))
    return hard.word_wrap(" ".join(chunks), width)


def _allows_overdraft(balances: dict[str, int], entries: list[list]) -> dict:
    current = balances.copy()
    accepted = []
    for action, source, *fields in entries:
        destination = fields[0] if action == "transfer" else source
        amount = fields[-1]
        allowed = source in current and destination in current
        accepted.append(allowed)
        if allowed:
            if action != "deposit":
                current[source] -= amount
            if action != "withdraw":
                current[destination] += amount
    return {"balances": current, "accepted": accepted}


def _walks_through_walls(grid: list[list[int]], start: list[int], goal: list[int]) -> int:
    return hard.grid_shortest_path([[0] * len(row) for row in grid], start, goal)


def _concatenates_lists(left: dict, right: dict) -> dict:
    result = hard.json_deep_merge(left, right)
    for key in left.keys() & right.keys():
        if isinstance(left[key], list) and isinstance(right[key], list):
            result[key] = left[key] + right[key]
    return result


def _uncapped_bucket(capacity: int | float, rate: int | float, requests: list[list]) -> dict:
    tokens = float(capacity)
    previous = 0.0
    allowed = []
    for timestamp, cost in requests:
        tokens += (float(timestamp) - previous) * float(rate)
        previous = float(timestamp)
        accepted = tokens >= float(cost)
        allowed.append(accepted)
        if accepted:
            tokens -= float(cost)
    return {"allowed": allowed, "tokens": tokens}


CASES: dict[str, tuple[Callable[..., JsonValue], Callable[..., JsonValue]]] = {
    "evaluate_rpn": (hard.evaluate_rpn, _floor_division),
    "lru_cache_sim": (hard.lru_cache_sim, _get_does_not_refresh),
    "parse_semver_compare": (hard.parse_semver_compare, _ignores_prerelease),
    "word_wrap": (hard.word_wrap, _splits_long_words),
    "bank_ledger": (hard.bank_ledger, _allows_overdraft),
    "grid_shortest_path": (hard.grid_shortest_path, _walks_through_walls),
    "json_deep_merge": (hard.json_deep_merge, _concatenates_lists),
    "token_bucket_sim": (hard.token_bucket_sim, _uncapped_bucket),
    "merge_intervals": (medium.merge_intervals, _merge_without_touching),
    "parse_duration": (medium.parse_duration, lambda s: medium.parse_duration(s.strip())),
    "rate_limit_allows": (
        medium.rate_limit_allows,
        lambda ts, now, window, limit: sum(now - window <= t <= now for t in ts) < limit,
    ),
    "top_k_frequent": (
        medium.top_k_frequent,
        lambda xs, k: sorted(set(xs), key=lambda x: (-xs.count(x), x))[:max(0, k)],
    ),
    "validate_password": (
        medium.validate_password,
        lambda s: len(s) > 8 and medium.validate_password(s),
    ),
    "csv_row_parse": (medium.csv_row_parse, lambda row: row.split(",")),
    "group_by_key": (
        medium.group_by_key,
        lambda rows, key: {r[key]: [r] for r in rows},
    ),
    "binary_search_leftmost": (medium.binary_search_leftmost, _last_match),
    "roman_to_int": (medium.roman_to_int, lambda s: medium.roman_to_int(s.upper())),
    "format_bytes": (medium.format_bytes, _round_down),
    "dedupe_case_insensitive": (
        medium.dedupe_case_insensitive,
        lambda xs: list(dict.fromkeys(xs)),
    ),
    "schedule_conflicts": (
        medium.schedule_conflicts,
        lambda xs: any(max(a, c) <= min(b, d) for i, (a, b) in enumerate(xs)
                       for c, d in xs[:i] if a < b and c < d),
    ),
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


@pytest.mark.parametrize(
    ("spec_id", "wrong_type"),
    [
        ("binary_search_leftmost", 1.0),
        ("validate_password", 1),
        ("merge_intervals", [[1.0, 7], [8, 8]]),
    ],
)
def test_medium_examples_require_exact_result_types(spec_id: str, wrong_type: JsonValue) -> None:
    spec = load_spec(SPEC_DIR / f"{spec_id}.json")
    first = spec.examples[0]
    assert first.expected == wrong_type
    result = check_candidate(spec, lambda args: CallResult(value=wrong_type))
    assert result.status == "example_fail"
    assert result.counterexample == first.input


@pytest.mark.parametrize(
    ("tokens", "allowed", "status"),
    [
        (5e-10, [True, False, True, False], "pass"),
        (2e-9, [True, False, True, False], "example_fail"),
        (0, [True, False, True, False], "example_fail"),
        (0.0, [1, 0, 1, 0], "example_fail"),
        (0.0, [True, True, True, False], "example_fail"),
    ],
)
def test_bucket_tolerance_only_applies_to_its_float_balance(
    tokens: int | float, allowed: list[int | bool], status: str
) -> None:
    spec = load_spec(SPEC_DIR / "token_bucket_sim.json")
    first = spec.examples[0]

    def run(arguments: list[JsonValue]) -> CallResult:
        if arguments == first.input:
            return CallResult(value={"tokens": tokens, "allowed": allowed})
        return _run_function(hard.token_bucket_sim)(arguments)

    assert check_candidate(spec, run).status == status
