"""Independent offline fixtures. Each function must run alone in the worker."""


def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    """Collect connected components by repeatedly extending the current end."""
    pending = sorted(intervals, reverse=True)
    result = []
    while pending:
        start, end = pending.pop()
        while pending and pending[-1][0] <= end:
            end = max(end, pending.pop()[1])
        result.append([start, end])
    return result


def parse_duration(s: str) -> int:
    """Scan tokens and enforce decreasing unit sizes."""
    units = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    previous = 86401
    digits = ""
    total = 0
    for char in s:
        if "0" <= char <= "9":
            digits += char
            continue
        if char not in units or units[char] >= previous or not 1 <= len(digits) <= 9:
            raise ValueError
        previous = units[char]
        total += int(digits) * previous
        digits = ""
    if digits or not s:
        raise ValueError
    return total


def rate_limit_allows(timestamps: list[int], now: int, window: int, limit: int) -> bool:
    """Spend one slot for each accepted event still in the window."""
    for event in timestamps:
        if 0 <= now - event < window:
            limit -= 1
    return limit > 0


def top_k_frequent(xs: list[int], k: int) -> list[int]:
    """Rank the distinct values in first-seen order with a stable sort."""
    return sorted(dict.fromkeys(xs), key=xs.count, reverse=True)[:max(k, 0)]


def validate_password(s: str) -> bool:
    """Check visible ASCII and all four classes."""
    import string
    classes = [string.ascii_lowercase, string.ascii_uppercase, string.digits, string.punctuation]
    return (8 <= len(s) <= 64 and all(33 <= ord(c) <= 126 for c in s)
            and all(set(s).intersection(group) for group in classes))


def csv_row_parse(row: str) -> list[str]:
    """Track whether the current field is open, quoted or closed."""
    if "\n" in row or "\r" in row:
        raise ValueError
    fields = []
    field = ""
    quoted = closed = False
    i = 0
    while i < len(row):
        char = row[i]
        i += 1
        if quoted:
            if char != '"':
                field += char
            elif i < len(row) and row[i] == '"':
                field += '"'
                i += 1
            else:
                quoted = False
                closed = True
        elif char == ",":
            fields.append(field)
            field = ""
            closed = False
        elif closed:
            raise ValueError
        elif char == '"':
            if field:
                raise ValueError
            quoted = True
        else:
            field += char
    if quoted:
        raise ValueError
    return fields + [field]


def group_by_key(records: list[dict], key: str) -> dict[str, list[dict]]:
    """Collect every record matching each distinct group."""
    return {value: [r for r in records if r[key] == value] for value in {r[key] for r in records}}


def binary_search_leftmost(xs: list[int], target: int) -> int:
    """Search the lower half after a match."""
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(xs) and xs[lo] == target else -1


def roman_to_int(s: str) -> int:
    """Consume canonical digit groups from thousands down to ones."""
    if not s:
        raise ValueError
    total = 0
    for power, one, five, ten in [(1000, "M", "", ""), (100, "C", "D", "M"),
                                  (10, "X", "L", "C"), (1, "I", "V", "X")]:
        digits = ["", one, one * 2, one * 3]
        if five:
            digits += [one + five, five, five + one, five + one * 2, five + one * 3, one + ten]
        for index in reversed(range(len(digits))):
            if s.startswith(digits[index]):
                total += index * power
                s = s[len(digits[index]):]
                break
    if s:
        raise ValueError
    return total


def format_bytes(n: int) -> str:
    """Use quotient and remainder for half-up rounding."""
    for power, unit in [(4, "TiB"), (3, "GiB"), (2, "MiB"), (1, "KiB")]:
        scale = 1024 ** power
        if n >= scale:
            tenths, remainder = divmod(n * 10, scale)
            if remainder * 2 >= scale:
                tenths += 1
            return f"{tenths // 10}.{tenths % 10} {unit}"
    return f"{n} B"


def dedupe_case_insensitive(xs: list[str]) -> list[str]:
    """Keep the first representative of each casefolded string."""
    seen = set()
    result = []
    for word in xs:
        if word.casefold() not in seen:
            seen.add(word.casefold())
            result.append(word)
    return result


def schedule_conflicts(intervals: list[list[int]]) -> bool:
    """Compare adjacent nonempty meetings after sorting."""
    meetings = sorted((a, b) for a, b in intervals if a < b)
    return any(a < end for (_, end), (a, _) in zip(meetings, meetings[1:]))
