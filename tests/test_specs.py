"""Verify the initial specification files and the loader's validation rules."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from veriloop.specs import SpecError, load_spec, load_specs

SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"
EASY_IDS = (
    "chunk",
    "clamp",
    "count_vowels",
    "dedupe_preserve_order",
    "flatten_once",
    "is_palindrome",
    "reverse_words",
    "safe_divide",
    "sum_positive",
    "title_case_name",
)

MEDIUM_IDS = (
    "binary_search_leftmost",
    "csv_row_parse",
    "dedupe_case_insensitive",
    "format_bytes",
    "group_by_key",
    "merge_intervals",
    "parse_duration",
    "rate_limit_allows",
    "roman_to_int",
    "schedule_conflicts",
    "top_k_frequent",
    "validate_password",
)
HARD_IDS = (
    "bank_ledger",
    "evaluate_rpn",
    "grid_shortest_path",
    "json_deep_merge",
    "lru_cache_sim",
    "parse_semver_compare",
    "token_bucket_sim",
    "word_wrap",
)
SPEC_IDS = tuple(sorted(EASY_IDS + MEDIUM_IDS + HARD_IDS))
DIFFICULTIES = dict.fromkeys(EASY_IDS, "easy") | dict.fromkeys(MEDIUM_IDS, "medium") | dict.fromkeys(HARD_IDS, "hard")


@pytest.fixture
def checkers() -> dict[str, Callable[[], None]]:
    """Supply registry entries without executing checks during spec loading."""

    def checker() -> None:
        pytest.fail("loading a spec must not invoke the checker")

    return dict.fromkeys(SPEC_IDS, checker)


def test_load_all_specs(checkers: dict[str, Callable[[], None]]) -> None:
    specs = load_specs(SPEC_DIR, checkers)

    assert tuple(specs) == SPEC_IDS
    for spec in specs.values():
        assert spec.function_name == spec.id
        assert spec.difficulty == DIFFICULTIES[spec.id]
        assert spec.examples


def test_preserves_contract_text_and_positional_inputs(
    checkers: dict[str, Callable[[], None]],
) -> None:
    spec = load_spec(SPEC_DIR / "dedupe_preserve_order.json", checkers)

    assert spec.parameters == ("xs",)
    assert spec.requires == ("xs is a list of JSON values",)
    assert spec.examples[0].input == [[3, 1, 3, 2, 1]]
    assert spec.examples[0].expected == [3, 1, 2]


def test_distinguishes_null_result_from_expected_exception(
    checkers: dict[str, Callable[[], None]],
) -> None:
    divide = load_spec(SPEC_DIR / "safe_divide.json", checkers)
    chunk = load_spec(SPEC_DIR / "chunk.json", checkers)

    assert divide.examples[2].expected is None
    assert divide.examples[2].raises is None
    assert chunk.examples[-1].input == [[], 0]
    assert chunk.examples[-1].raises == "ValueError"


def test_rejects_missing_checker() -> None:
    with pytest.raises(SpecError, match="no registered checker for spec 'clamp'"):
        load_spec(SPEC_DIR / "clamp.json", {})


@pytest.mark.parametrize(
    ("updates", "error"),
    [
        ({"requires": [3]}, "requires must be an array of non-empty strings"),
        ({"title": ""}, "title must be a non-empty string"),
        ({"signature": "clamp(x, x, hi)"}, "duplicate parameter names"),
        ({"signature": "clamp(x, *bounds)"}, "fixed number of required positional parameters"),
        ({"examples": {}}, "examples must be an array"),
        (
            {"examples": [{"input": {"x": 4, "lo": 0, "hi": 5}, "expected": 4}]},
            r"examples\[0\]\.input must be a positional argument array",
        ),
        (
            {"examples": [{"input": [4, 0], "expected": 4}]},
            r"examples\[0\]\.input has 2 arguments, but the signature requires 3",
        ),
        (
            {"examples": [{"input": [4, 0, 5, 6], "expected": 4}]},
            r"examples\[0\]\.input has 4 arguments, but the signature requires 3",
        ),
        (
            {"examples": [{"input": [4, 0, 5]}]},
            "exactly one of expected or raises",
        ),
        (
            {"examples": [{"input": [4, 0, 5], "expected": None, "raises": "ValueError"}]},
            "exactly one of expected or raises",
        ),
        (
            {"examples": [{"input": [4, 0, 5], "raises": ""}]},
            "raises must be an exception class name",
        ),
    ],
)
def test_rejects_invalid_spec_fields(
    tmp_path: Path,
    checkers: dict[str, Callable[[], None]],
    updates: dict[str, object],
    error: str,
) -> None:
    data = json.loads((SPEC_DIR / "clamp.json").read_text(encoding="utf-8"))
    data.update(updates)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SpecError, match=error) as failure:
        load_spec(path, checkers)
    assert str(path) in str(failure.value)


def test_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{", encoding="utf-8")

    with pytest.raises(SpecError, match="bad.json"):
        load_spec(path, {})


def test_rejects_duplicate_ids(tmp_path: Path, checkers: dict[str, Callable[[], None]]) -> None:
    body = (SPEC_DIR / "clamp.json").read_text(encoding="utf-8")
    (tmp_path / "first.json").write_text(body, encoding="utf-8")
    (tmp_path / "second.json").write_text(body, encoding="utf-8")

    with pytest.raises(SpecError, match="duplicate spec ID 'clamp'"):
        load_specs(tmp_path, checkers)


def test_rejects_empty_spec_directory(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="no JSON specs found"):
        load_specs(tmp_path, {})
