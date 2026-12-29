"""Trusted checks and positional input strategies for medium specs."""

import re
from bisect import bisect_left
from collections import Counter

from hypothesis import strategies as st

from .specs import JsonValue


def _merge(intervals: list[list[int]]) -> list[list[int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _duration(s: str) -> int:
    match = re.fullmatch(r"(?:([0-9]{1,9})d)?(?:([0-9]{1,9})h)?"
                         r"(?:([0-9]{1,9})m)?(?:([0-9]{1,9})s)?", s)
    if not s or not match:
        raise ValueError
    return sum(int(n or 0) * scale for n, scale in zip(match.groups(), (86400, 3600, 60, 1)))


def _allows(timestamps: list[int], now: int, window: int, limit: int) -> bool:
    return sum(now - window < t <= now for t in timestamps) < limit


def _frequent(xs: list[int], k: int) -> list[int]:
    return [value for value, _ in Counter(xs).most_common(max(0, k))]


def _password(s: str) -> bool:
    return bool(re.fullmatch(r"(?=.*[A-Z])(?=.*[a-z])(?=.*[0-9])(?=.*[^A-Za-z0-9])[!-~]{8,64}", s))


_FIELD = re.compile(r'(?:"((?:[^"]|"")*)"|([^",]*))(?:,|$)')


def _csv(row: str) -> list[str]:
    if "\r" in row or "\n" in row:
        raise ValueError
    fields = []
    pos = 0
    while True:
        match = _FIELD.match(row, pos)
        if not match:
            raise ValueError
        quoted, plain = match.groups()
        fields.append(plain if quoted is None else quoted.replace('""', '"'))
        pos = match.end()
        if not match[0].endswith(","):
            return fields


def _group(records: list[dict], key: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(record[key], []).append(record)
    return groups


def _leftmost(xs: list[int], target: int) -> int:
    index = bisect_left(xs, target)
    return index if index < len(xs) and xs[index] == target else -1


def _roman(s: str) -> int:
    if not s or not re.fullmatch(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})", s):
        raise ValueError
    values = {"M": 1000, "D": 500, "C": 100, "L": 50, "X": 10, "V": 5, "I": 1}
    total = previous = 0
    for letter in reversed(s):
        value = values[letter]
        total += -value if value < previous else value
        previous = value
    return total


def _bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    power = min((n.bit_length() - 1) // 10, 4)
    unit = ("B", "KiB", "MiB", "GiB", "TiB")[power]
    scale = 1024**power
    tenths = (10 * n + scale // 2) // scale
    return f"{tenths // 10}.{tenths % 10} {unit}"


def _dedupe(xs: list[str]) -> list[str]:
    first: dict[str, str] = {}
    for item in xs:
        first.setdefault(item.casefold(), item)
    return list(first.values())


def _conflicts(intervals: list[list[int]]) -> bool:
    return any(max(a, c) < min(b, d) for i, (a, b) in enumerate(intervals)
               for c, d in intervals[:i])


CHECKERS = {
    "merge_intervals": _merge,
    "parse_duration": _duration,
    "rate_limit_allows": _allows,
    "top_k_frequent": _frequent,
    "validate_password": _password,
    "csv_row_parse": _csv,
    "group_by_key": _group,
    "binary_search_leftmost": _leftmost,
    "roman_to_int": _roman,
    "format_bytes": _bytes,
    "dedupe_case_insensitive": _dedupe,
    "schedule_conflicts": _conflicts,
}

_SMALL = st.integers(-8, 8)
_INTERVALS = st.lists(st.tuples(_SMALL, _SMALL).map(sorted), max_size=10)
_TOUCHING = _SMALL.map(lambda n: [[n - 1, n], [n, n + 1]])
_WORD = st.text(max_size=10)
_DURATION = st.tuples(*(
    st.one_of(st.just(""), st.integers(0, 999999999).map(str).map(lambda n, u=u: n + u))
    for u in "dhms"
)).map("".join)
_ROMAN = st.tuples(
    st.sampled_from(["", "M", "MM", "MMM"]),
    st.sampled_from(["", "C", "CD", "D", "CM"]),
    st.sampled_from(["", "X", "XL", "L", "XC"]),
    st.sampled_from(["", "I", "IV", "V", "VIII", "IX"]),
).map("".join)


def _quoted(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


@st.composite
def _groups(draw: st.DrawFn) -> list[JsonValue]:
    key = draw(st.sampled_from(["g", "type", ""]))
    record = st.fixed_dictionaries({key: st.sampled_from(["a", "A", ""]), "id": _SMALL})
    return [draw(st.lists(st.one_of(record, st.just({})), max_size=10)), key]


STRATEGIES = {
    "merge_intervals": st.tuples(st.one_of(_INTERVALS, _TOUCHING)).map(list),
    "parse_duration": st.tuples(st.one_of(
        _DURATION, _WORD, st.sampled_from(["1m1m", "1s2h", "0s", "1234567890s", "1h "])
    )).map(list),
    "rate_limit_allows": st.one_of(
        st.tuples(st.lists(_SMALL, max_size=10), _SMALL, st.integers(1, 6), st.integers(0, 4)).map(list),
        _SMALL.map(lambda t: [[t - 1], t, 1, 1]),
    ),
    "top_k_frequent": st.one_of(
        st.tuples(st.lists(_SMALL, max_size=15), _SMALL).map(list),
        _SMALL.map(lambda n: [[n + 1, n], 1]),
    ),
    "validate_password": st.tuples(st.one_of(
        _WORD, st.integers(0, 64).map(lambda n: "Aa1!" + "x" * n),
        st.sampled_from(["Abcdef1!", "Abcdef12", "Aa1!   x", "Aa1!éabc", "abcdefgh"])
    )).map(list),
    "csv_row_parse": st.tuples(st.one_of(
        st.text(alphabet='a," \r\n', max_size=20),
        st.lists(st.text(alphabet='a," ', max_size=8).map(_quoted), max_size=5).map(",".join)
    )).map(list),
    "group_by_key": st.one_of(
        _groups(), _WORD.map(lambda g: [[{"g": g}, {"g": g}], "g"])
    ),
    "binary_search_leftmost": st.one_of(
        st.tuples(st.lists(_SMALL, max_size=20).map(sorted), _SMALL).map(list),
        _SMALL.map(lambda n: [[n, n], n]),
    ),
    "roman_to_int": st.tuples(st.one_of(_ROMAN, _WORD, st.sampled_from(["IIII", "IL", "iv", "MMMM"]))).map(list),
    "format_bytes": st.tuples(st.one_of(
        st.integers(0, 2**70), st.sampled_from([0, 1023, 1024, 1280, 1048575, 2**40, 2**50])
    )).map(list),
    "dedupe_case_insensitive": st.tuples(st.lists(
        st.one_of(_WORD, st.sampled_from(["A", "a", "ß", "SS", " a", ""])), max_size=12
    )).map(list),
    "schedule_conflicts": st.tuples(st.one_of(_INTERVALS, _TOUCHING)).map(list),
}
