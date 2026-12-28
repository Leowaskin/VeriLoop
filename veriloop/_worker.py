"""Execute one candidate call in a fresh worker and emit a JSON response."""

import ast
import builtins
import collections
import itertools
import json
import math
import re
import string
import sys
from contextlib import redirect_stderr, redirect_stdout
from types import FunctionType, ModuleType

MAX_REQUEST_BYTES = 256 * 1024
MAX_RESPONSE_BYTES = 256 * 1024
ALLOWED_MODULES = {module.__name__: module for module in (math, re, collections, itertools, string)}
ALLOWED_BUILTINS = (
    "ArithmeticError", "AssertionError", "Exception", "IndexError", "KeyError",
    "LookupError", "NotImplementedError", "OverflowError", "RuntimeError",
    "StopIteration", "TypeError", "ValueError", "ZeroDivisionError",
    "abs", "all", "any", "bin", "bool", "chr", "dict", "divmod", "enumerate",
    "filter", "float", "format", "frozenset", "hex", "int", "isinstance",
    "issubclass", "iter", "len", "list", "map", "max", "min", "next", "object",
    "oct", "ord", "pow", "range", "reversed", "round", "set", "slice", "sorted",
    "str", "sum", "tuple", "type", "zip",
)
BLOCKED_NAMES = {
    "breakpoint", "compile", "delattr", "dir", "eval", "exec", "getattr", "globals",
    "help", "input", "locals", "open", "print", "setattr", "vars",
}


class SandboxViolation(Exception):
    """The candidate requested an operation outside the worker's policy."""


class _DiscardOutput:
    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass


def _restricted_import(
    name: str | None,
    globals: dict | None = None,
    locals: dict | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> ModuleType:
    if level or name not in ALLOWED_MODULES:
        raise SandboxViolation(f"Import of {name!r} is not allowed.")
    return ALLOWED_MODULES[name]


def _check_source(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _restricted_import(alias.name)
        elif isinstance(node, ast.ImportFrom):
            _restricted_import(node.module, level=node.level)
            if any(alias.name.startswith("_") or alias.name == "*" for alias in node.names):
                raise SandboxViolation("Only explicit public imports are allowed.")
        elif isinstance(node, ast.Name) and (
            node.id in BLOCKED_NAMES or node.id.startswith("__")
        ):
            raise SandboxViolation(f"Access to {node.id!r} is not allowed.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SandboxViolation("Access to private attributes is not allowed.")


def _json_value(value: object) -> bool:
    value_type = type(value)
    if value_type in (type(None), str, bool, int):
        return True
    if value_type is float:
        return math.isfinite(value)
    if value_type is list:
        return all(_json_value(item) for item in value)
    if value_type is dict:
        return all(type(key) is str and _json_value(item) for key, item in value.items())
    return False


def _encode_value(value: object) -> bytes:
    if not _json_value(value):
        raise ValueError("Expected a JSON value.")
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode("ascii")


def _error(kind: str, message: str, **fields: object) -> dict[str, object]:
    return {"kind": kind, "message": message, **fields}


def _execute(
    source: str, function_name: str, arguments: list[object]
) -> dict[str, object]:
    try:
        tree = ast.parse(source, filename="<candidate>")
        _check_source(tree)
        code = compile(tree, "<candidate>", "exec", dont_inherit=True)
    except SyntaxError as error:
        return _error("syntax_error", f"Line {error.lineno}: {error.msg}")
    except SandboxViolation as error:
        return _error("sandbox_violation", str(error))

    before = _encode_value(arguments)
    namespace = {
        "__builtins__": {
            **{name: getattr(builtins, name) for name in ALLOWED_BUILTINS},
            "__import__": _restricted_import,
        },
        "__name__": "candidate",
    }
    discard = _DiscardOutput()
    with redirect_stdout(discard), redirect_stderr(discard):
        try:
            exec(code, namespace)
            function = namespace.get(function_name)
            if not isinstance(function, FunctionType):
                return _error("missing_function", f"Expected a function named {function_name!r}.")
            value = function(*arguments)
        except SandboxViolation as error:
            return _error("sandbox_violation", str(error)[:500])
        except Exception as error:
            response = _error("exception", str(error)[:500], exception=type(error).__name__)
        else:
            if type(value) is float and not math.isfinite(value):
                response = {"kind": "return", "nonfinite": str(value)}
            else:
                try:
                    _encode_value(value)
                except (ValueError, TypeError, RecursionError):
                    return _error("sandbox_violation", "Candidate returned a non-JSON value.")
                response = {"kind": "return", "value": value}

    try:
        response["inputs_changed"] = _encode_value(arguments) != before
    except (ValueError, TypeError, RecursionError):
        response["inputs_changed"] = True
    return response


def main() -> None:
    """Read exactly one request from stdin and write one bounded JSON response."""
    try:
        request = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
        if not request or len(request) > MAX_REQUEST_BYTES:
            raise ValueError("Missing or oversized sandbox request.")
        response = _execute(**json.loads(request))
        output = _encode_value(response)
        if len(output) > MAX_RESPONSE_BYTES:
            raise ValueError("Sandbox response exceeded the size limit.")
    except (ValueError, TypeError, RecursionError) as error:
        output = _encode_value(_error("sandbox_violation", str(error)[:500]))
    sys.stdout.buffer.write(output + b"\n")


if __name__ == "__main__":
    main()
