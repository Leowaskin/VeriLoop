"""Exercise Gemini requests and code extraction without reaching the network."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from google.genai.errors import APIError

from veriloop import generator
from veriloop.checker import CallResult, CheckResult
from veriloop.diagnostics import MAX_DIAGNOSTIC_CHARS
from veriloop.specs import load_spec

SPEC = Path(__file__).resolve().parents[1] / "specs" / "clamp.json"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-client-test-secret")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    constructor = MagicMock()
    monkeypatch.setattr(generator.genai, "Client", constructor)
    return constructor


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("def clamp(x, lo, hi): return x", "def clamp(x, lo, hi): return x"),
        ("Explanation\n```text\nignore\n```\n````PYTHON\ndef f(): pass\n````\nAfter", "def f(): pass"),
        ("~~~py\ndef f():\n    pass\n~~~~", "def f():\n    pass"),
        ("```\ndef f(:\n```", "def f(:"),
        ("```python\ndef f():", "def f():"),
    ],
)
def test_extract_code(text: str, expected: str) -> None:
    assert generator.extract_code(text) == expected


def test_repair_prompt_carries_observations_and_spec_only(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    client.return_value.models.generate_content.return_value.text = "```python\ndef f(): pass\n```"
    gen = generator.GeminiGenerator()
    spec = load_spec(SPEC)
    failure = CheckResult(
        "example_fail", [9, 0, 5], "Expected 5, got raised TypeError (bad argument).",
        expected=CallResult(value=5),
        actual=CallResult(exception="TypeError", exception_message="bad argument"),
    )

    assert gen.repair(spec, "def clamp(x, lo, hi): return None", failure) == "def f(): pass"

    options = client.call_args.kwargs["http_options"]
    assert options.retry_options.attempts == 1
    assert client.call_args.kwargs["api_key"] == "offline-client-test-secret"
    kwargs = client.return_value.models.generate_content.call_args.kwargs
    assert kwargs["model"] == "gemini-test-model"
    prompt = kwargs["contents"]
    assert "offline-client-test-secret" not in prompt
    data = json.loads(prompt.split("\n\n", 1)[1])
    assert set(data["spec"]) == {"signature", "description", "requires", "ensures", "examples"}
    assert data["spec"]["signature"] == spec.signature
    assert data["spec"]["requires"] == list(spec.requires)
    assert data["spec"]["ensures"] == list(spec.ensures)
    assert data["spec"]["examples"][0] == {"input": [9, 0, 5], "expected": 5}
    assert data["previous_code"] == "def clamp(x, lo, hi): return None"
    assert data["counterexample"] == {
        "input": [9, 0, 5],
        "expected": {"value": 5},
        "actual": {
            "status": "example_fail",
            "exception": "TypeError",
            "message": "bad argument",
            "diagnostic": "Expected 5, got raised TypeError (bad argument).",
        },
    }


def test_transient_retries_use_backoff_and_stop_at_three(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleep = MagicMock()
    monkeypatch.setattr(generator.time, "sleep", sleep)
    request = client.return_value.models.generate_content
    request.side_effect = [APIError(code, {"message": "raw private provider text"})
                           for code in (429, 500, 503)]
    gen = generator.GeminiGenerator()

    assert gen.model == generator.DEFAULT_MODEL
    with pytest.raises(generator.GeneratorError, match=r"HTTP 503") as caught:
        gen.generate(load_spec(SPEC))

    assert "raw private provider text" not in str(caught.value)
    assert request.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [0.5, 1.0]


def test_transient_retry_can_recover(client: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generator.time, "sleep", lambda seconds: None)
    request = client.return_value.models.generate_content
    request.side_effect = [APIError(429, {}), MagicMock(text="def clamp(x, lo, hi): return x")]
    assert generator.GeminiGenerator().generate(load_spec(SPEC)).startswith("def clamp")
    assert request.call_count == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_config_errors_are_immediate(client: MagicMock, code: int) -> None:
    request = client.return_value.models.generate_content
    request.side_effect = APIError(code, {"message": "offline-client-test-secret"})

    with pytest.raises(generator.GeneratorConfigurationError, match=f"HTTP {code}") as caught:
        generator.GeminiGenerator().generate(load_spec(SPEC))

    assert "offline-client-test-secret" not in str(caught.value)
    request.assert_called_once()


def test_key_from_other_env_variable_is_ignored(client: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-unused-key")
    with pytest.raises(generator.GeneratorConfigurationError, match="GEMINI_API_KEY"):
        generator.GeminiGenerator()
    client.assert_not_called()


def test_key_echoed_in_candidate_is_rejected(client: MagicMock) -> None:
    client.return_value.models.generate_content.return_value.text = (
        "def clamp(x, lo, hi): return 'offline-client-test-secret'"
    )
    with pytest.raises(generator.GeneratorError, match="containing a credential"):
        generator.GeminiGenerator().generate(load_spec(SPEC))


def test_sandbox_repair_prompt_includes_bounded_redacted_diagnostic(client: MagicMock) -> None:
    request = client.return_value.models.generate_content
    request.return_value.text = "def clamp(x, lo, hi): return x"
    spec = load_spec(SPEC)
    failure = CheckResult(
        "sandbox_violation", [9, 0, 5],
        "Sandbox worker rejected import 'csv'. offline-client-test-secret\n"
        "Authorization: Bearer fake-diagnostic-token\n"
        "API key: dummy-credential\n"
        + "x" * MAX_DIAGNOSTIC_CHARS + "end-of-diagnostic-marker",
        expected=CallResult(value=5),
    )

    generator.GeminiGenerator().repair(spec, "import csv", failure)

    contents = request.call_args.kwargs["contents"]
    actual = json.loads(contents.split("\n\n", 1)[1])["counterexample"]["actual"]
    assert actual["status"] == "sandbox_violation"
    diagnostic = actual["diagnostic"]
    assert diagnostic.startswith("Sandbox worker rejected import 'csv'. [redacted]")
    assert "Bearer [redacted]" in diagnostic
    assert "API key: [redacted]" in diagnostic
    assert len(diagnostic) == MAX_DIAGNOSTIC_CHARS
    assert diagnostic.endswith(" [truncated]")
    for value in ("offline-client-test-secret", "fake-diagnostic-token", "dummy-credential",
                  "end-of-diagnostic-marker"):
        assert value not in contents
