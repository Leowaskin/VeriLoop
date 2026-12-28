"""Exercise the offline worker and the Docker execution boundary."""

import json
import math
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest

from veriloop import sandbox
from veriloop.checker import CallResult, RunnerFailure, check_candidate
from veriloop.specs import load_spec

SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"

HOSTILE_CASES = {
    "network": (
        "import socket\ndef probe():\n    return socket.create_connection(('127.0.0.1', 1))",
        "sandbox_violation",
    ),
    "file write": (
        "def probe():\n    return open('/opt/veriloop/probe.txt', 'w').write('probe')",
        "sandbox_violation",
    ),
    "environment": (
        "import os\ndef probe():\n    return os.environ.get('GEMINI_API_KEY')",
        "sandbox_violation",
    ),
    "infinite loop": ("def probe():\n    while True: pass", "timeout"),
}


def test_offline_worker_returns_json_and_allows_math() -> None:
    source = "import math\ndef roots(xs):\n    return [math.isqrt(x) for x in xs]"
    run = sandbox.subprocess_runner(source, "roots")

    assert run([[0, 9, 16]]) == CallResult(value=[0, 3, 4])


def test_offline_worker_starts_with_an_empty_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    real_popen = sandbox.subprocess.Popen
    started = []

    def popen(command, **kwargs):
        assert kwargs["env"] == {}
        assert kwargs["cwd"]
        assert command[1:4] == ["-I", "-S", "-B"]
        started.append(command)
        return real_popen(command, **kwargs)

    monkeypatch.setenv("VERILOOP_TEST_SENTINEL", "offline-worker-check")
    monkeypatch.setattr(sandbox.subprocess, "Popen", popen)

    assert sandbox.subprocess_runner("def probe(): return 1", "probe")([]).value == 1
    assert len(started) == 1


def test_worker_returns_exception_type_and_message() -> None:
    run = sandbox.subprocess_runner('def probe():\n    raise ValueError("bad input")', "probe")

    result = run([])

    assert result.exception == "ValueError"
    assert result.exception_message == "bad input"


def test_worker_crash_reports_bounded_redacted_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "test-only-host-credential"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    script = (
        "import sys; "
        f"sys.stderr.write('worker permission denied: {secret}\\n'); "
        "sys.stderr.write('Authorization: Bearer synthetic-token\\n'); "
        "sys.stderr.write('x' * 200000); "
        "sys.exit(2)"
    )
    with pytest.raises(RunnerFailure, match="exit 2") as error:
        sandbox._exchange([sys.executable, "-c", script], b"", 5.0)

    message = str(error.value)
    assert error.value.status == "sandbox_violation"
    assert "worker permission denied: [redacted]" in message
    assert "Bearer [redacted]" in message
    assert secret not in message and "synthetic-token" not in message
    assert "[truncated]" in message
    assert len(message) < sandbox._MAX_STDERR_BYTES


def test_worker_reports_syntax_error() -> None:
    run = sandbox.subprocess_runner("def probe(", "probe")
    with pytest.raises(RunnerFailure, match="Line 1") as error:
        run([])
    assert error.value.status == "syntax_error"


def test_worker_preserves_infinite_float_result() -> None:
    run = sandbox.subprocess_runner("def divide(a, b):\n    return a / b", "divide")

    assert run([1e300, 1e-300]).value == math.inf


def test_worker_rejects_non_json_result() -> None:
    run = sandbox.subprocess_runner("def probe():\n    return (1, 2)", "probe")
    with pytest.raises(RunnerFailure, match="non-JSON value") as error:
        run([])
    assert error.value.status == "sandbox_violation"


def test_offline_worker_feeds_real_checker() -> None:
    spec = load_spec(SPEC_DIR / "dedupe_preserve_order.json")
    wrong = sandbox.subprocess_runner("def dedupe_preserve_order(xs):\n    return xs", spec.function_name)
    reference = sandbox.subprocess_runner(
        "def dedupe_preserve_order(xs):\n"
        "    result = []\n"
        "    for x in xs:\n"
        "        if x not in result:\n"
        "            result.append(x)\n"
        "    return result",
        spec.function_name,
    )

    assert check_candidate(spec, wrong).status == "example_fail"
    assert check_candidate(spec, reference).status == "pass"


def test_checker_reports_worker_mutation() -> None:
    spec = load_spec(SPEC_DIR / "dedupe_preserve_order.json")
    run = sandbox.subprocess_runner(
        "def dedupe_preserve_order(xs):\n    xs.clear()\n    return []", spec.function_name
    )

    result = check_candidate(spec, run)

    assert result.status == "contract_fail"
    assert result.counterexample == spec.examples[0].input


def test_checker_reports_worker_timeout() -> None:
    spec = load_spec(SPEC_DIR / "clamp.json")
    run = sandbox.subprocess_runner("def clamp(x, lo, hi):\n    while True: pass", "clamp", timeout=0.5)

    result = check_candidate(spec, run)

    assert result.status == "timeout"
    assert result.counterexample == spec.examples[0].input


@pytest.mark.parametrize("operation", HOSTILE_CASES)
def test_offline_worker_contains_hostile_operations(operation: str) -> None:
    source, status = HOSTILE_CASES[operation]
    run = sandbox.subprocess_runner(source, "probe", timeout=0.5)

    with pytest.raises(RunnerFailure) as error:
        run([])
    assert error.value.status == status


@pytest.fixture
def docker_commands(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record Docker control calls without opening a daemon connection."""
    calls: list[list[str]] = []
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: "/fake/docker")
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.setenv("DOCKER_CONFIG", "/fake/config-with-proxy-settings")
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder")

    def control(command, **kwargs):
        calls.append(command)
        env = kwargs["env"]
        assert "GEMINI_API_KEY" not in env
        if command[1:3] == ["context", "inspect"]:
            return subprocess.CompletedProcess(command, 0, "unix:///test/docker.sock\n", "")
        assert env == {}
        assert command[1] == "--config" and command[2] != "/fake/config-with-proxy-settings"
        assert command[3:5] == ["--host", "unix:///test/docker.sock"]
        stdout = "sha256:" + "a" * 64 if command[5:7] == ["image", "inspect"] else ""
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(sandbox.subprocess, "run", control)
    return calls


def test_docker_uses_hardened_container_and_json_input(
    monkeypatch: pytest.MonkeyPatch, docker_commands: list[list[str]]
) -> None:
    started = []

    def exchange(command, payload, timeout):
        started.append(command)
        assert json.loads(payload) == {
            "source": "def probe(x): return x",
            "function_name": "probe",
            "arguments": ["café"],
        }
        assert timeout == 5.0
        return b'{"kind":"return","value":5,"inputs_changed":false}'

    monkeypatch.setattr(sandbox, "_exchange", exchange)

    with sandbox.docker_sandbox() as make_runner:
        assert make_runner("def probe(x): return x", "probe")(["café"]) == CallResult(value=5)

    create = next(command[5:] for command in docker_commands if command[5:6] == ["create"])
    name = create[create.index("--name") + 1]
    assert started[0][5:] == ["start", "-ai", name]
    assert docker_commands[-1][5:] == ["rm", "--force", name]
    assert create[-1] == "sha256:" + "a" * 64
    assert "--read-only" in create
    for flag, value in (
        ("--pull", "never"), ("--network", "none"), ("--user", "65532:65532"),
        ("--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=8m,mode=1777"), ("--memory", "128m"),
        ("--cpus", "0.5"), ("--pids-limit", "32"), ("--cap-drop", "ALL"),
        ("--security-opt", "no-new-privileges"),
    ):
        assert create[create.index(flag) + 1] == value
    assert not set(create) & {"--env", "-e", "--env-file", "--mount", "--volume", "-v"}


def test_docker_timeout_kills_and_removes_container(
    monkeypatch: pytest.MonkeyPatch, docker_commands: list[list[str]]
) -> None:
    def timeout(command, payload, duration):
        raise subprocess.TimeoutExpired(command, duration)

    monkeypatch.setattr(sandbox, "_exchange", timeout)

    with sandbox.docker_sandbox() as make_runner:
        run = make_runner(HOSTILE_CASES["infinite loop"][0], "probe")
        with pytest.raises(RunnerFailure) as error:
            run([])

    assert error.value.status == "timeout"
    assert docker_commands[-2][5] == "kill"
    assert docker_commands[-1][5:] == ["rm", "--force", docker_commands[-2][-1]]


def test_docker_missing_executable_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)

    with pytest.raises(sandbox.SandboxUnavailable, match="Docker is required"):
        with sandbox.docker_sandbox():
            pytest.fail("Docker setup must fail before it can bind a candidate")


@pytest.mark.parametrize(
    ("failed_command", "message"),
    [("info", "Docker daemon is unavailable"), ("image", "Docker image .* is unavailable")],
)
def test_docker_prerequisite_failure_has_no_subprocess_fallback(
    monkeypatch: pytest.MonkeyPatch, docker_commands: list[list[str]], failed_command: str, message: str
) -> None:
    original = sandbox.subprocess.run

    def failed(command, **kwargs):
        if command[5:6] == [failed_command]:
            return subprocess.CompletedProcess(command, 1, "", "")
        return original(command, **kwargs)

    monkeypatch.setattr(sandbox.subprocess, "run", failed)
    with pytest.raises(sandbox.SandboxUnavailable, match=message):
        with sandbox.docker_sandbox():
            pytest.fail("Docker setup must fail before it can bind a candidate")
    assert all(command[5:6] != ["create"] for command in docker_commands)


@pytest.fixture
def docker_or_skip():
    with ExitStack() as stack:
        try:
            make_runner = stack.enter_context(sandbox.docker_sandbox())
        except sandbox.SandboxUnavailable as error:
            pytest.skip(str(error))
        yield make_runner


@pytest.mark.integration
def test_docker_worker_contains_hostile_operations(docker_or_skip) -> None:
    safe = docker_or_skip("def probe(): return 7", "probe")
    assert safe([]) == CallResult(value=7)
    for source, status in HOSTILE_CASES.values():
        with pytest.raises(RunnerFailure) as error:
            docker_or_skip(source, "probe")([])
        assert error.value.status == status
