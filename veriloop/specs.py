"""Load JSON specifications without executing their contract text."""

import ast
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias, cast

JsonValue: TypeAlias = (
    bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"] | None
)


class SpecError(ValueError):
    """A specification cannot be loaded or has no registered checker."""


@dataclass(frozen=True)
class Example:
    """Positional inputs with an expected return value or exception name."""

    input: list[JsonValue]
    expected: JsonValue = None
    raises: str | None = None


@dataclass(frozen=True)
class Spec:
    """A validated spec and the callable details parsed from its signature."""

    id: str
    title: str
    difficulty: str
    signature: str
    description: str
    requires: tuple[str, ...]
    ensures: tuple[str, ...]
    examples: tuple[Example, ...]
    function_name: str
    parameters: tuple[str, ...]


def load_spec(
    path: str | Path, checkers: Mapping[str, Callable[..., object]] | None = None
) -> Spec:
    """Read one spec and require a callable checker registered for its ID."""
    if checkers is None:
        from .properties import CHECKERS

        checkers = CHECKERS

    path = Path(path)
    try:
        with path.open(encoding="utf-8") as source:
            data = json.load(source, parse_float=_finite_float, parse_constant=_finite_float)
        return _parse_spec(data, checkers)
    except (OSError, ValueError) as error:
        raise SpecError(f"{path}: {error}") from error


def load_specs(
    directory: str | Path, checkers: Mapping[str, Callable[..., object]] | None = None
) -> dict[str, Spec]:
    """Load the directory's JSON specs in filename order, rejecting duplicate IDs."""
    directory = Path(directory)
    specs: dict[str, Spec] = {}
    for path in sorted(directory.glob("*.json")):
        spec = load_spec(path, checkers)
        if spec.id in specs:
            raise SpecError(f"{path}: duplicate spec ID {spec.id!r}")
        specs[spec.id] = spec
    if not specs:
        raise SpecError(f"{directory}: no JSON specs found")
    return specs


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise SpecError(f"expected a finite JSON number, got {value}")
    return number


def _parse_spec(data: object, checkers: Mapping[str, Callable[..., object]]) -> Spec:
    if not isinstance(data, dict):
        raise SpecError("a spec must be a JSON object")

    spec_id = _required_text(data, "id")
    if not callable(checkers.get(spec_id)):
        raise SpecError(f"no registered checker for spec {spec_id!r}")

    signature = _required_text(data, "signature")
    function_name, parameters = _parse_signature(signature)
    examples = data.get("examples")
    if not isinstance(examples, list):
        raise SpecError("examples must be an array")

    return Spec(
        id=spec_id,
        title=_required_text(data, "title"),
        difficulty=_required_text(data, "difficulty"),
        signature=signature,
        description=_required_text(data, "description"),
        requires=_contract_text(data, "requires"),
        ensures=_contract_text(data, "ensures"),
        examples=tuple(
            _parse_example(example, index, len(parameters))
            for index, example in enumerate(examples)
        ),
        function_name=function_name,
        parameters=parameters,
    )


def _required_text(data: dict[str, JsonValue], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise SpecError(f"{field} must be a non-empty string")
    return value


def _contract_text(data: dict[str, JsonValue], field: str) -> tuple[str, ...]:
    value = data.get(field)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise SpecError(f"{field} must be an array of non-empty strings")
    return tuple(cast(list[str], value))


def _parse_signature(signature: str) -> tuple[str, tuple[str, ...]]:
    try:
        module = ast.parse(f"def {signature}:\n    pass\n")
    except SyntaxError as error:
        raise SpecError(f"invalid signature {signature!r}") from error

    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        raise SpecError(f"invalid signature {signature!r}")
    function = module.body[0]
    if len(function.body) != 1 or not isinstance(function.body[0], ast.Pass):
        raise SpecError(f"invalid signature {signature!r}")

    arguments = function.args
    if arguments.vararg or arguments.kwarg or arguments.kwonlyargs or arguments.defaults:
        raise SpecError("signature must have a fixed number of required positional parameters")
    parameters = tuple(arg.arg for arg in arguments.posonlyargs + arguments.args)
    if len(set(parameters)) != len(parameters):
        raise SpecError("signature has duplicate parameter names")
    return function.name, parameters


def _parse_example(value: object, index: int, arity: int) -> Example:
    field = f"examples[{index}]"
    if not isinstance(value, dict) or set(value) not in (
        {"input", "expected"},
        {"input", "raises"},
    ):
        raise SpecError(f"{field} must contain input and exactly one of expected or raises")

    arguments = value["input"]
    if not isinstance(arguments, list):
        raise SpecError(f"{field}.input must be a positional argument array")
    if len(arguments) != arity:
        raise SpecError(
            f"{field}.input has {len(arguments)} arguments, but the signature requires {arity}"
        )

    if "raises" in value:
        exception_name = value["raises"]
        if not isinstance(exception_name, str) or not exception_name.isidentifier():
            raise SpecError(f"{field}.raises must be an exception class name")
        return Example(input=arguments, raises=exception_name)
    return Example(input=arguments, expected=value["expected"])
