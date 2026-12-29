"""Trusted oracles and positional input strategies for the hard specs."""

import re
from collections import OrderedDict, deque

from hypothesis import strategies as st

from .specs import JsonValue

Number = int | float
JsonObject = dict[str, JsonValue]
FLOAT_ABS_TOLERANCES = {"token_bucket_sim": 1e-9}
_INTEGER_TOKEN = re.compile(r"-?[0-9]{1,18}")
_VERSION = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*))?"
)


def _rpn(tokens: list[str]) -> int:
    stack: list[int] = []
    for token in tokens:
        if _INTEGER_TOKEN.fullmatch(token):
            stack.append(int(token))
            continue
        if token not in {"+", "-", "*", "/"} or len(stack) < 2:
            raise ValueError
        right = stack.pop()
        left = stack.pop()
        if token == "+":
            stack.append(left + right)
        elif token == "-":
            stack.append(left - right)
        elif token == "*":
            stack.append(left * right)
        else:
            if right == 0:
                raise ValueError
            quotient, remainder = divmod(left, right)
            stack.append(quotient + int(quotient < 0 and remainder != 0))
    if len(stack) != 1:
        raise ValueError
    return stack[0]


def _lru(capacity: int, operations: list[list[JsonValue]]) -> list[int | None]:
    cache: OrderedDict[int, int] = OrderedDict()
    results: list[int | None] = []
    for op, key, *value in operations:
        if op == "get":
            results.append(cache.get(key))
            if key in cache:
                cache.move_to_end(key)
        else:
            cache[key] = value[0]
            cache.move_to_end(key)
            if len(cache) > capacity:
                cache.popitem(last=False)
            results.append(None)
    return results


def _version_key(version: str) -> tuple:
    match = _VERSION.fullmatch(version)
    if match is None:
        raise ValueError
    major, minor, patch, suffix = match.groups()
    core = tuple((len(part), part) for part in (major, minor, patch))
    identifiers = []
    if suffix is not None:
        for part in suffix.split("."):
            if part.isdecimal():
                if len(part) > 1 and part[0] == "0":
                    raise ValueError
                identifiers.append((0, len(part), part))
            else:
                identifiers.append((1, 0, part))
    return (core, suffix is None, identifiers)


def _compare_versions(left: str, right: str) -> int:
    left_key, right_key = _version_key(left), _version_key(right)
    return (left_key > right_key) - (left_key < right_key)


def _wrap(text: str, width: int) -> list[str]:
    if width <= 0:
        raise ValueError
    lines: list[str] = []
    for word in text.split():
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def _ledger(balances: dict[str, int], entries: list[list[JsonValue]]) -> JsonObject:
    current = balances.copy()
    accepted: list[bool] = []
    for entry in entries:
        operation, account, *fields = entry
        amount = fields[-1]
        destination = fields[0] if operation == "transfer" else account
        allowed = account in current and destination in current and (
            operation == "deposit" or current[account] >= amount
        )
        accepted.append(allowed)
        if not allowed:
            continue
        if operation in ("withdraw", "transfer"):
            current[account] -= amount
        if operation in ("deposit", "transfer"):
            current[destination] += amount
    return {"balances": current, "accepted": accepted}


def _shortest(grid: list[list[int]], start: list[int], goal: list[int]) -> int:
    rows, cols = len(grid), len(grid[0]) if grid else 0

    def is_open(row: int, col: int) -> bool:
        return 0 <= row < rows and 0 <= col < cols and grid[row][col] == 0

    if not is_open(*start) or not is_open(*goal):
        return -1
    target = tuple(goal)
    queue = deque([(tuple(start), 0)])
    seen = {tuple(start)}
    while queue:
        (row, col), distance = queue.popleft()
        if (row, col) == target:
            return distance
        for neighbor in ((row + 1, col), (row - 1, col), (row, col + 1), (row, col - 1)):
            if neighbor not in seen and is_open(*neighbor):
                seen.add(neighbor)
                queue.append((neighbor, distance + 1))
    return -1


def _merge(left: JsonObject, right: JsonObject) -> JsonObject:
    result = left | right
    for key in left.keys() & right.keys():
        first, second = left[key], right[key]
        if isinstance(first, dict) and isinstance(second, dict):
            result[key] = _merge(first, second)
    return result


def _bucket(capacity: Number, refill_per_second: Number, requests: list[list[Number]]) -> JsonObject:
    maximum, rate = float(capacity), float(refill_per_second)
    tokens = maximum
    previous = 0.0
    allowed: list[bool] = []
    for time, cost in requests:
        timestamp, amount = float(time), float(cost)
        tokens = min(maximum, tokens + (timestamp - previous) * rate)
        previous = timestamp
        accepted = tokens >= amount
        allowed.append(accepted)
        if accepted:
            tokens -= amount
    return {"allowed": allowed, "tokens": tokens}


CHECKERS = {
    "evaluate_rpn": _rpn,
    "lru_cache_sim": _lru,
    "parse_semver_compare": _compare_versions,
    "word_wrap": _wrap,
    "bank_ledger": _ledger,
    "grid_shortest_path": _shortest,
    "json_deep_merge": _merge,
    "token_bucket_sim": _bucket,
}

_SMALL = st.integers(-9, 9)
_NATURAL = st.integers(0, 8)
_POSITIVE = st.integers(1, 8)
_ACCOUNT = st.sampled_from(["a", "b", "c"])
_RPN = st.recursive(
    st.integers(-10**18 + 1, 10**18 - 1).map(lambda n: [str(n)]),
    lambda terms: st.tuples(terms, terms, st.sampled_from(["+", "-", "*", "/"])).map(
        lambda parts: parts[0] + parts[1] + [parts[2]]
    ),
    max_leaves=12,
)
_CACHE_OPERATION = st.one_of(
    st.tuples(st.just("get"), _SMALL).map(list),
    st.tuples(st.just("put"), _SMALL, _SMALL).map(list),
)
_VERSION_CORE = st.tuples(_NATURAL, _NATURAL, _NATURAL).map(
    lambda parts: ".".join(map(str, parts))
)
_IDENTIFIER = st.one_of(
    _NATURAL.map(str),
    st.text(alphabet="aAZ-012", min_size=1, max_size=6).filter(
        lambda part: not part.isdecimal()
    ),
)
_VERSIONS = st.one_of(
    _VERSION_CORE,
    st.tuples(_VERSION_CORE, st.lists(_IDENTIFIER, min_size=1, max_size=4)).map(
        lambda version: version[0] + "-" + ".".join(version[1])
    ),
    st.sampled_from(["", "0.1", "01.0.0", "1.0.0+build", "1.0.0-a.01", "1.0.0-a..b"]),
    st.text(max_size=12),
)
_LEDGER_ENTRY = st.one_of(
    st.tuples(st.sampled_from(["deposit", "withdraw"]), _ACCOUNT, _POSITIVE).map(list),
    st.tuples(st.just("transfer"), _ACCOUNT, _ACCOUNT, _POSITIVE).map(list),
)
_JSON = st.recursive(
    st.one_of(st.none(), st.booleans(), _SMALL,
              st.floats(width=32, allow_nan=False, allow_infinity=False), st.text(max_size=6)),
    lambda values: st.one_of(st.lists(values, max_size=4),
                             st.dictionaries(st.sampled_from(["a", "b", "c", ""]), values, max_size=4)),
    max_leaves=12,
)
_OBJECT = st.dictionaries(st.sampled_from(["a", "b", "c", ""]), _JSON, max_size=4)
_NONNEGATIVE_NUMBER = st.one_of(
    _NATURAL, st.floats(min_value=0, max_value=16, allow_nan=False, allow_infinity=False),
    st.sampled_from([0.1, 0.2, 0.3, 0.9999999995, 1_000_000.0]),
)


@st.composite
def _grid_cases(draw: st.DrawFn) -> list[JsonValue]:
    rows = draw(st.integers(0, 5))
    columns = draw(st.integers(0, 5))
    row = st.lists(st.integers(0, 1), min_size=columns, max_size=columns)
    grid = draw(st.lists(row, min_size=rows, max_size=rows))
    coord = st.tuples(st.integers(-1, rows), st.integers(-1, columns)).map(list)
    return [grid, draw(coord), draw(coord)]


@st.composite
def _bucket_cases(draw: st.DrawFn) -> list[JsonValue]:
    capacity = draw(_NONNEGATIVE_NUMBER)
    rate = draw(_NONNEGATIVE_NUMBER)
    requests = draw(st.lists(st.tuples(_NONNEGATIVE_NUMBER, _NONNEGATIVE_NUMBER), max_size=10))
    requests.sort(key=lambda pair: pair[0])
    return [capacity, rate, [list(pair) for pair in requests]]


STRATEGIES = {
    "evaluate_rpn": st.one_of(
        st.tuples(_RPN).map(list),
        st.tuples(st.lists(st.sampled_from(["+", "-", "/", "0", " 1", "+3", "٣"]), max_size=8)).map(list),
        _POSITIVE.map(lambda n: [[str(-2 * n - 1), "2", "/"]]),
    ),
    "lru_cache_sim": st.one_of(
        st.tuples(st.integers(0, 4), st.lists(_CACHE_OPERATION, max_size=15)).map(list),
        _SMALL.map(lambda n: [2, [
            ["put", n, 1], ["put", n + 1, 2], ["get", n], ["put", n + 2, 3], ["get", n],
        ]]),
    ),
    "parse_semver_compare": st.one_of(
        st.tuples(_VERSIONS, _VERSIONS).map(list),
        _VERSION_CORE.map(lambda core: [core + "-rc.2", core + "-rc.10"]),
    ),
    "word_wrap": st.one_of(
        st.tuples(st.text(max_size=60), st.integers(-2, 20)).map(list),
        st.tuples(st.lists(st.sampled_from(["a", "a\tb", "中", "wonderful", "💡"]),
                           max_size=12).map(" ".join), st.integers(1, 20)).map(list),
        _POSITIVE.map(lambda width: ["a " + "b" * (width + 1), width]),
    ),
    "bank_ledger": st.one_of(
        st.tuples(st.dictionaries(_ACCOUNT, _NATURAL, max_size=3),
                  st.lists(_LEDGER_ENTRY, max_size=15)).map(list),
        _NATURAL.map(lambda n: [{"a": n, "b": 0}, [
            ["transfer", "a", "b", n + 1], ["deposit", "a", 1]
        ]]),
    ),
    "grid_shortest_path": st.one_of(
        _grid_cases(),
        st.integers(2, 5).map(lambda n: [
            [[0] * n, [1] * n, [0] * n], [0, 0], [2, n - 1],
        ]),
        st.integers(2, 5).map(lambda n: [
            [[0] * n, [1] * (n - 1) + [0], [0] * n], [0, 0], [2, 0],
        ]),
    ),
    "json_deep_merge": st.one_of(
        st.tuples(_OBJECT, _OBJECT).map(list),
        _JSON.map(lambda value: [{"a": [value], "n": {"x": value}},
                                {"a": [], "n": {"y": None}}]),
    ),
    "token_bucket_sim": st.one_of(
        _bucket_cases(),
        _POSITIVE.map(lambda n: [n, 1, [[2 * n, n + 1], [2 * n, n]]]),
        st.sampled_from([[1, 0, [[0, 1.0000000005]]], [0.3, 0.1, [[0, 0.2], [1, 0.2]]]]),
    ),
}
