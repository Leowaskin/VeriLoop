"""Trusted results and generated inputs for the built-in specs."""

import re
from collections.abc import Callable

from hypothesis import strategies as st

from . import hard, medium
from .specs import JsonValue

Number = int | float


def _chunk(xs: list[JsonValue], n: int) -> list[JsonValue]:
    if n <= 0:
        raise ValueError("chunk size must be positive")
    return [xs[start : start + n] for start in range(0, len(xs), n)]


def _clamp(x: Number, lo: Number, hi: Number) -> Number:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _count_vowels(s: str) -> int:
    return sum(char in "aeiouAEIOU" for char in s)


def _dedupe(xs: list[JsonValue]) -> list[JsonValue]:
    return [value for index, value in enumerate(xs) if value not in xs[:index]]


def _flatten_once(nested: list[JsonValue]) -> list[JsonValue]:
    return [
        item
        for value in nested
        for item in (value if isinstance(value, list) else [value])
    ]


def _is_palindrome(s: str) -> bool:
    normalized = "".join(char for char in s if char.isalnum()).casefold()
    return normalized == normalized[::-1]


def _reverse_words(s: str) -> str:
    return " ".join(reversed(s.split()))


def _safe_divide(a: Number, b: Number) -> float | None:
    if b == 0:
        return None
    return a / b


def _sum_positive(xs: list[Number]) -> Number:
    return sum(value for value in xs if value > 0)


def _title_case_name(s: str) -> str:
    words = (
        "".join(segment.capitalize() for segment in re.split(r"([-’'])", word))
        for word in s.split()
    )
    return " ".join(words)


CHECKERS: dict[str, Callable[..., JsonValue]] = {
    **hard.CHECKERS,
    **medium.CHECKERS,
    "chunk": _chunk,
    "clamp": _clamp,
    "count_vowels": _count_vowels,
    "dedupe_preserve_order": _dedupe,
    "flatten_once": _flatten_once,
    "is_palindrome": _is_palindrome,
    "reverse_words": _reverse_words,
    "safe_divide": _safe_divide,
    "sum_positive": _sum_positive,
    "title_case_name": _title_case_name,
}


def _ordered_bounds(values: tuple[Number, Number, Number]) -> list[JsonValue]:
    x, first, second = values
    lo, hi = sorted((first, second))
    return [x, lo, hi]


NUMBERS = st.one_of(st.integers(), st.floats(allow_nan=False, allow_infinity=False))
JSON_VALUES = st.recursive(
    st.one_of(st.none(), st.booleans(), NUMBERS, st.text(max_size=12)),
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(max_size=8), children, max_size=4),
    ),
    max_leaves=10,
)
JSON_LISTS = st.lists(JSON_VALUES, max_size=12)
TEXT = st.one_of(
    st.text(max_size=40),
    st.text(alphabet="aAbBxYéß019 -’'!?\t\n\u00a0", max_size=40),
)

STRATEGIES: dict[str, st.SearchStrategy[list[JsonValue]]] = {
    **hard.STRATEGIES,
    **medium.STRATEGIES,
    "chunk": st.tuples(JSON_LISTS, st.integers(min_value=-3, max_value=15)).map(list),
    "clamp": st.tuples(NUMBERS, NUMBERS, NUMBERS).map(_ordered_bounds),
    "count_vowels": st.tuples(TEXT).map(list),
    "dedupe_preserve_order": st.tuples(
        st.one_of(JSON_LISTS, st.lists(st.integers(-3, 3), max_size=12))
    ).map(list),
    "flatten_once": st.tuples(JSON_LISTS).map(list),
    "is_palindrome": st.tuples(TEXT).map(list),
    "reverse_words": st.tuples(TEXT).map(list),
    "safe_divide": st.tuples(NUMBERS, NUMBERS).map(list),
    "sum_positive": st.tuples(st.lists(NUMBERS, max_size=12)).map(list),
    "title_case_name": st.tuples(TEXT).map(list),
}
