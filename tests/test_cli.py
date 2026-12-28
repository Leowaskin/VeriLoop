"""Test batch CLI behavior using a mocked Gemini client and offline workers."""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from google.genai.errors import APIError

from veriloop import __main__ as cli
from veriloop import generator
from veriloop.sandbox import SandboxUnavailable, subprocess_runner
from veriloop.specs import load_specs

TEST_KEY = "test-only-gemini-credential"


@pytest.fixture
def offline_gemini(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", TEST_KEY)
    specs = load_specs(cli.SPECS_DIR)
    monkeypatch.setattr(cli, "load_specs", lambda directory: {key: specs[key] for key in ("chunk", "clamp")})
    client = MagicMock()
    monkeypatch.setattr(generator.genai, "Client", lambda **kwargs: client)
    monkeypatch.setattr(generator.time, "sleep", lambda seconds: None)

    @contextmanager
    def offline_runner():
        yield subprocess_runner

    monkeypatch.setattr(cli, "docker_sandbox", offline_runner)
    return client.models.generate_content


def test_all_continues_past_provider_error(offline_gemini: MagicMock, capsys: pytest.CaptureFixture) -> None:
    offline_gemini.side_effect = [
        APIError(503, {"message": TEST_KEY}),
        APIError(503, {"message": TEST_KEY}),
        APIError(503, {"message": TEST_KEY}),
        SimpleNamespace(text="def clamp(x, lo, hi): return min(max(x, lo), hi)"),
    ]

    assert cli.main(["run", "--all"]) == 1

    output = capsys.readouterr()
    assert "Completed: 1 | Errored: 1" in output.out
    log = Path("runs.jsonl").read_text()
    assert TEST_KEY not in log + output.out + output.err
    error, final = map(json.loads, log.splitlines())
    assert (error["spec_id"], error["outcome"], error["is_final"]) == ("chunk", "api_error", False)
    assert (final["spec_id"], final["outcome"], final["is_final"]) == ("clamp", "pass", True)
    assert error["run_id"] != final["run_id"]
    assert offline_gemini.call_count == 4


def test_all_aborts_immediately_on_auth_error(offline_gemini: MagicMock, capsys: pytest.CaptureFixture) -> None:
    offline_gemini.side_effect = APIError(401, {"message": TEST_KEY})

    assert cli.main(["run", "--all"]) == 1

    offline_gemini.assert_called_once()
    output = capsys.readouterr()
    assert "HTTP 401" in output.err
    rows = [json.loads(line) for line in Path("runs.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["outcome"] == "api_error" and not rows[0]["is_final"]
    assert TEST_KEY not in output.out + output.err


def test_live_requires_key_before_any_sandbox_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    docker = Mock()
    monkeypatch.setattr(cli, "docker_sandbox", docker)

    assert cli.main(["run", "--spec", "clamp"]) == 1

    docker.assert_not_called()
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_live_requires_docker_before_sending_requests(
    offline_gemini: MagicMock, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(cli, "docker_sandbox", Mock(side_effect=SandboxUnavailable("Docker daemon is unavailable.")))

    assert cli.main(["run", "--spec", "clamp"]) == 1

    offline_gemini.assert_not_called()
    assert "Docker daemon is unavailable" in capsys.readouterr().err
