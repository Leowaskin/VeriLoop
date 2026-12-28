# VeriLoop

VeriLoop checks Python implementations against trusted checks for ten function specifications.

## Run the CLI

Install VeriLoop and its test dependencies with `python -m pip install -e '.[dev]'`.
Run the offline dedupe example to see the first failing input and a successful repair:

```sh
python -m veriloop run --spec dedupe_preserve_order --rounds 3 --fake
```

For live generation, set `GEMINI_API_KEY` in the environment and build and start Docker as described below. VeriLoop uses the official Google GenAI SDK. `GEMINI_MODEL` overrides the default `gemini-3.5-flash-lite`. [Gemini model reference](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite)

```sh
python -m veriloop run --spec clamp
python -m veriloop run --all
```

`--rounds N` allows up to N repairs after the initial check. The initial attempt is numbered 0. Verification stops on the first pass. A batch continues after a spec's provider error and exits nonzero if any spec failed verification or encountered an API error. Authentication and configuration errors stop the batch immediately.

### Attempt log

The CLI appends to the ignored `runs.jsonl` file in the current directory. Every line includes the per-spec `run_id`, `spec_id`, attempt number, `is_final`, generator and model, outcome, positional counterexample (or null), duration in milliseconds, and UTC timestamp. It also records the checker status and a SHA-256 code hash when a candidate was checked. Candidate source and provider diagnostics stay out of the log.

The outcome is `pass`, `fail`, `timeout`, `syntax_error`, or `api_error`. A missing function has outcome `fail` and checker status `missing_function`. Only the last attempt of a completed run has `is_final: true`. An API interruption leaves all lines in that run without a true final marker, so evaluation can exclude the run.

## Sandbox

The checker runs in the host Python process. Each candidate call starts a fresh worker. The worker receives the source, function name, and positional arguments as JSON on stdin. It returns a JSON value or exception details. The checker determines the verdict. Each worker execution has a five-second wall-clock limit by default. Docker setup and cleanup have separate time limits.

The sandbox runners support macOS and Linux. Live Gemini code requires a local Docker context backed by a Unix socket. Build the worker image from the project root:

```sh
docker build -t veriloop-sandbox:local .
```

The image pins the official Python 3.11 slim base by digest. The runner uses a non-root user, disables container networking, and makes the root filesystem read-only with an 8 MiB `/tmp` tmpfs. It caps memory at 128 MiB, CPU at half a core, and processes at 32. The runner forwards no host environment variables or mounts. The entry point clears the container environment before starting Python. It kills the container on timeout and attempts forced removal after every started run. Docker or image unavailability is a configuration error.

The subprocess runner is for offline tests and trusted fake code. It uses an empty environment, a fresh working directory, a timeout, and a small allowlist of builtins and imports. **It is not a security boundary for untrusted Python code.** It runs with the local user's OS permissions. The Python restrictions alone do not isolate the filesystem or network.

After installing the development dependencies, run `python -m pytest -q` from the project root. The Docker integration case skips if the local daemon or the built worker image is unavailable.
