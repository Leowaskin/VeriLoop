"""Run candidate source in a Docker worker or a restricted offline subprocess."""

import json
import math
import os
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from io import BufferedReader, BufferedWriter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeAlias
from uuid import uuid4

from ._worker import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES
from .checker import CallResult, CandidateRunner, RunnerFailure
from .specs import JsonValue

DEFAULT_TIMEOUT = 5.0
DOCKER_IMAGE = "veriloop-sandbox:local"
_CONTROL_TIMEOUT = 5.0
_WORKER = Path(__file__).with_name("_worker.py")
RunnerFactory: TypeAlias = Callable[[str, str], CandidateRunner]


class SandboxUnavailable(RuntimeError):
    """The requested execution backend cannot be used safely."""


def subprocess_runner(
    source: str, function_name: str, *, timeout: float = DEFAULT_TIMEOUT
) -> CandidateRunner:
    """Bind trusted fake source to fresh subprocesses for offline use.

    The empty environment and Python restrictions limit accidental effects.
    This subprocess is not a security boundary for untrusted code.
    """

    def run(arguments: list[JsonValue]) -> CallResult:
        payload = _request(source, function_name, arguments)
        command = [sys.executable, "-I", "-S", "-B", str(_WORKER)]
        with TemporaryDirectory(prefix="veriloop-offline-") as directory:
            try:
                output = _exchange(command, payload, timeout, cwd=directory)
            except subprocess.TimeoutExpired as error:
                raise RunnerFailure("timeout", f"Candidate exceeded {timeout:g} seconds.") from error
            except OSError as error:
                raise SandboxUnavailable("Could not start the offline Python worker.") from error
        return _decode(output)

    return run


@contextmanager
def docker_sandbox(*, timeout: float = DEFAULT_TIMEOUT) -> Iterator[RunnerFactory]:
    """Check Docker availability and bind candidate source to isolated Docker workers."""
    docker = shutil.which("docker")
    if docker is None:
        raise SandboxUnavailable("Docker is required for live Gemini code. Install Docker first.")

    host = _docker_host(docker)
    with TemporaryDirectory(prefix="veriloop-docker-config-") as config:
        command = [docker, "--config", config, "--host", host]
        try:
            daemon = _control([*command, "info", "--format", "{{.ServerVersion}}"])
            if daemon.returncode:
                raise SandboxUnavailable("Docker daemon is unavailable. Start Docker and retry.")
            image = _control([*command, "image", "inspect", "--format", "{{.Id}}", DOCKER_IMAGE])
        except (OSError, subprocess.TimeoutExpired) as error:
            raise SandboxUnavailable("Could not check the local Docker daemon or image.") from error
        image_id = image.stdout.strip()
        if image.returncode or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise SandboxUnavailable(
                f"Docker image {DOCKER_IMAGE} is unavailable. "
                f"Build it with: docker build -t {DOCKER_IMAGE} ."
            )
        yield partial(_docker_runner, command, image_id, timeout)


def _docker_host(docker: str) -> str:
    env = {
        key: os.environ[key]
        for key in ("HOME", "DOCKER_CONFIG", "DOCKER_CONTEXT")
        if key in os.environ
    }
    host = os.environ.get("DOCKER_HOST")
    if not host or env.get("DOCKER_CONTEXT"):
        try:
            result = _control(
                [docker, "context", "inspect", "--format", '{{(index .Endpoints "docker").Host}}'],
                env=env,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise SandboxUnavailable("Could not resolve the local Docker context.") from error
        if result.returncode:
            raise SandboxUnavailable("Could not resolve the local Docker context.")
        host = result.stdout.strip()

    if not host.startswith("unix:///"):
        raise SandboxUnavailable("VeriLoop requires a local Docker context with a Unix socket.")
    return host


def _control(
    command: list[str], *, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, env=env or {}, stdin=subprocess.DEVNULL, capture_output=True,
        text=True, timeout=_CONTROL_TIMEOUT, check=False,
    )


def _docker_runner(
    command: list[str], image: str, timeout: float, source: str, function_name: str
) -> CandidateRunner:
    def run(arguments: list[JsonValue]) -> CallResult:
        payload = _request(source, function_name, arguments)
        name = f"veriloop-{uuid4().hex}"
        try:
            created = _control([
                *command, "create", "--name", name, "--interactive", "--pull", "never",
                "--network", "none", "--ipc", "none", "--read-only",
                "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=8m,mode=1777",
                "--user", "65532:65532", "--memory", "128m", "--memory-swap", "128m",
                "--cpus", "0.5", "--pids-limit", "32", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--log-driver", "none", image,
            ])
        except subprocess.TimeoutExpired as error:
            _remove_container(command, name)
            raise SandboxUnavailable("Docker timed out creating the sandbox worker.") from error
        except OSError as error:
            raise SandboxUnavailable("Could not start Docker to create the sandbox worker.") from error
        if created.returncode:
            raise SandboxUnavailable("Docker could not create the worker. Check the daemon and image.")

        late = None
        try:
            output = _exchange([*command, "start", "-ai", name], payload, timeout)
        except subprocess.TimeoutExpired as error:
            late = error
            try:
                _control([*command, "kill", name])
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError as error:
            raise SandboxUnavailable("Could not attach to the Docker sandbox worker.") from error
        finally:
            removed = _remove_container(command, name)
            if not removed:
                message = f"Docker could not confirm cleanup of sandbox container {name}."
                if late is not None:
                    raise RunnerFailure("timeout", message) from late
                raise SandboxUnavailable(message)

        if late is not None:
            raise RunnerFailure("timeout", f"Candidate exceeded {timeout:g} seconds.") from late
        return _decode(output)

    return run


def _remove_container(command: list[str], name: str) -> bool:
    try:
        removed = _control([*command, "rm", "--force", name])
    except (OSError, subprocess.TimeoutExpired):
        return False
    return removed.returncode == 0 or "No such container:" in removed.stderr


def _request(source: str, function_name: str, arguments: list[JsonValue]) -> bytes:
    request = {"source": source, "function_name": function_name, "arguments": arguments}
    payload = json.dumps(request, allow_nan=False, separators=(",", ":")).encode("ascii") + b"\n"
    if len(payload) > MAX_REQUEST_BYTES:
        raise RunnerFailure("sandbox_violation", "Sandbox request exceeded the size limit.")
    return payload


def _exchange(
    command: list[str], payload: bytes, timeout: float, *, cwd: str | None = None
) -> bytes:
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env={}, cwd=cwd, start_new_session=True,
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        try:
            output = _transfer(process.stdin, process.stdout, payload, deadline, command, timeout)
            if process.wait(timeout=max(0.0, deadline - time.monotonic())):
                raise RunnerFailure("sandbox_violation", "Sandbox worker exited without a result.")
            return output
        finally:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def _transfer(
    stdin: BufferedWriter,
    stdout: BufferedReader,
    payload: bytes,
    deadline: float,
    command: list[str],
    timeout: float,
) -> bytes:
    output = bytearray()
    remaining = memoryview(payload)
    with selectors.DefaultSelector() as selector:
        os.set_blocking(stdin.fileno(), False)
        os.set_blocking(stdout.fileno(), False)
        selector.register(stdin, selectors.EVENT_WRITE)
        selector.register(stdout, selectors.EVENT_READ)
        while selector.get_map():
            wait = deadline - time.monotonic()
            if wait <= 0 or not (ready := selector.select(wait)):
                raise subprocess.TimeoutExpired(command, timeout)
            for key, _ in ready:
                if key.fileobj is stdin:
                    try:
                        remaining = remaining[os.write(key.fd, remaining[:65536]) :]
                    except BrokenPipeError:
                        remaining = memoryview(b"")
                    except BlockingIOError:
                        continue
                    if not remaining:
                        selector.unregister(stdin)
                        stdin.close()
                else:
                    try:
                        chunk = os.read(key.fd, min(65536, MAX_RESPONSE_BYTES + 2 - len(output)))
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(stdout)
                        continue
                    output.extend(chunk)
                    if len(output) > MAX_RESPONSE_BYTES + 1:
                        raise RunnerFailure("sandbox_violation", "Sandbox response exceeded the size limit.")
    return bytes(output)


def _decode(output: bytes) -> CallResult:
    try:
        response = json.loads(output, parse_float=_finite, parse_constant=_finite)
        if not isinstance(response, dict):
            raise ValueError("Worker response must be an object.")
        kind = response.get("kind")
        if kind == "syntax_error":
            raise RunnerFailure("syntax_error", str(response["message"]))
        if kind == "sandbox_violation":
            raise RunnerFailure("sandbox_violation", str(response["message"]))
        mutated = response["inputs_changed"]
        if type(mutated) is not bool:
            raise ValueError("Invalid mutation flag.")
        if kind == "exception":
            exception = response["exception"]
            message = response["message"]
            if not isinstance(exception, str) or not isinstance(message, str):
                raise ValueError("Invalid exception response.")
            return CallResult(exception=exception, inputs_changed=mutated, exception_message=message)
        if kind == "return":
            if "nonfinite" in response:
                number = response["nonfinite"]
                if number not in ("inf", "-inf", "nan"):
                    raise ValueError("Invalid non-finite result.")
                return CallResult(value=float(number), inputs_changed=mutated)
            return CallResult(value=response["value"], inputs_changed=mutated)
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        raise RunnerFailure("sandbox_violation", "Invalid JSON response from sandbox worker.") from error
    raise RunnerFailure("sandbox_violation", "Unrecognized JSON response from sandbox worker.")


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Expected a finite JSON number.")
    return number
