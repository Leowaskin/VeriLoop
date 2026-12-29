"""Independent offline references for the hard specs, runnable in the worker."""


def evaluate_rpn(tokens: list[str]) -> int:
    """Reduce operands with exact integer operations."""
    def divide(left, right):
        if right == 0:
            raise ValueError
        magnitude = abs(left) // abs(right)
        return -magnitude if (left < 0) != (right < 0) else magnitude

    operations = {
        "+": lambda left, right: left + right,
        "-": lambda left, right: left - right,
        "*": lambda left, right: left * right,
        "/": divide,
    }
    stack = []
    for token in tokens:
        if token in operations:
            if len(stack) < 2:
                raise ValueError
            right = stack.pop()
            stack[-1] = operations[token](stack[-1], right)
        else:
            digits = token.removeprefix("-")
            if not 1 <= len(digits) <= 18 or not all("0" <= char <= "9" for char in digits):
                raise ValueError
            stack.append(int(token))
    if len(stack) != 1:
        raise ValueError
    return stack[0]


def lru_cache_sim(capacity: int, operations: list[list]) -> list[int | None]:
    """Track recency in a list independent of the value dictionary."""
    values = {}
    recent = []
    output = []
    for operation, key, *arguments in operations:
        output.append(values.get(key) if operation == "get" else None)
        if operation == "get" and key not in values:
            continue
        if key in values:
            recent.remove(key)
        if operation == "put":
            values[key] = arguments[0]
        recent.append(key)
        if len(recent) > capacity:
            del values[recent.pop(0)]
    return output


def parse_semver_compare(left: str, right: str) -> int:
    """Parse version components explicitly and compare their precedence."""
    import string

    def compare(first, second):
        return int(first > second) - int(first < second)

    def number(part):
        return part.isascii() and part.isdecimal()

    def canonical(part):
        return number(part) and (len(part) == 1 or part[0] != "0")

    def parse(version):
        head, hyphen, suffix = version.partition("-")
        core = head.split(".")
        if len(core) != 3 or not all(canonical(part) for part in core):
            raise ValueError
        prerelease = suffix.split(".") if hyphen else []
        for part in prerelease:
            if not part or any(char not in string.ascii_letters + string.digits + "-" for char in part):
                raise ValueError
            if number(part) and not canonical(part):
                raise ValueError
        return core, prerelease

    def compare_numbers(first, second):
        return compare(len(first), len(second)) or compare(first, second)

    first_core, first_pre = parse(left)
    second_core, second_pre = parse(right)
    for first, second in zip(first_core, second_core):
        order = compare_numbers(first, second)
        if order:
            return order
    if not first_pre or not second_pre:
        return compare(not first_pre, not second_pre)
    for first, second in zip(first_pre, second_pre):
        if number(first) and number(second):
            order = compare_numbers(first, second)
        elif number(first) != number(second):
            order = compare(number(second), number(first))
        else:
            order = compare(first, second)
        if order:
            return order
    return compare(len(first_pre), len(second_pre))


def word_wrap(text: str, width: int) -> list[str]:
    """Build one pending line at a time."""
    if width < 1:
        raise ValueError
    result = []
    line = ""
    for word in text.split():
        combined = line + " " + word if line else word
        if line and len(combined) > width:
            result.append(line)
            line = word
        else:
            line = combined
    if line:
        result.append(line)
    return result


def bank_ledger(balances: dict[str, int], entries: list[list]) -> dict:
    """Apply balance changes as a unit after checking them."""
    current = dict(balances)
    decisions = []
    for action, source, *fields in entries:
        amount = fields[-1]
        if source not in current or (action != "deposit" and amount > current[source]):
            decisions.append(False)
            continue
        if action == "transfer" and fields[0] not in current:
            decisions.append(False)
            continue
        if action == "deposit":
            current[source] += amount
        elif action == "withdraw":
            current[source] -= amount
        else:
            current[source] -= amount
            current[fields[0]] += amount
        decisions.append(True)
    return {"balances": current, "accepted": decisions}


def grid_shortest_path(grid: list[list[int]], start: list[int], goal: list[int]) -> int:
    """Expand a frontier one distance at a time."""
    open_cells = {
        (row, col) for row, cells in enumerate(grid)
        for col, value in enumerate(cells) if value == 0
    }
    origin, target = tuple(start), tuple(goal)
    if origin not in open_cells or target not in open_cells:
        return -1
    frontier = {origin}
    distance = 0
    while frontier:
        if target in frontier:
            return distance
        open_cells.difference_update(frontier)
        frontier = {
            (row + dr, col + dc)
            for row, col in frontier
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0))
        } & open_cells
        distance += 1
    return -1


def json_deep_merge(left: dict, right: dict) -> dict:
    """Collect right-side updates into a new dictionary."""
    merged = dict(left)
    for key, value in right.items():
        prior = merged.get(key)
        if isinstance(value, dict) and isinstance(prior, dict):
            value = json_deep_merge(prior, value)
        merged[key] = value
    return merged


def token_bucket_sim(
    capacity: int | float, refill_per_second: int | float, requests: list[list]
) -> dict:
    """Advance time and charge accepted requests."""
    limit = float(capacity)
    remaining = limit
    clock = 0.0
    decisions = []
    for timestamp, cost in requests:
        elapsed = float(timestamp) - clock
        clock = float(timestamp)
        refill = elapsed * float(refill_per_second)
        remaining = min(limit, remaining + refill)
        amount = float(cost)
        if amount > remaining:
            decisions.append(False)
        else:
            decisions.append(True)
            remaining = remaining - amount
    return {"allowed": decisions, "tokens": remaining}
