# VeriLoop

VeriLoop checks Python implementations against trusted checks for ten function specifications.

## Sandbox

The checker runs in the host Python process. Each candidate call starts a fresh worker. The worker receives the source, function name, and positional arguments as JSON on stdin. It returns a JSON value or exception details. The checker determines the verdict. Each worker execution has a five-second wall-clock limit by default. Docker setup and cleanup have separate time limits.

The sandbox runners support macOS and Linux. Live Gemini code requires a local Docker context backed by a Unix socket. Build the worker image from the project root:

```sh
docker build -t veriloop-sandbox:local .
```

The image pins the official Python 3.11 slim base by digest. The runner uses a non-root user, disables container networking, and makes the root filesystem read-only with an 8 MiB `/tmp` tmpfs. It caps memory at 128 MiB, CPU at half a core, and processes at 32. The runner forwards no host environment variables or mounts. The entry point clears the container environment before starting Python. It kills the container on timeout and attempts forced removal after every started run. Docker or image unavailability is a configuration error.

The subprocess runner is for offline tests and trusted fake code. It uses an empty environment, a fresh working directory, a timeout, and a small allowlist of builtins and imports. **It is not a security boundary for untrusted Python code.** It runs with the local user's OS permissions. The Python restrictions alone do not isolate the filesystem or network.

After installing the development dependencies, run `python -m pytest -q` from the project root. The Docker integration case skips if the local daemon or the built worker image is unavailable.
