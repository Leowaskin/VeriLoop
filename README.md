# VeriLoop

VeriLoop is a Python CLI that generates and repairs candidate functions for 30 built-in specs (10 easy, 12 medium, and 8 hard). The checker runs examples first, then uses reproducible Hypothesis inputs for candidates that pass the examples. **Property testing checks behavior on generated inputs. It does not prove correctness for all inputs.**

## Architecture

```mermaid
flowchart LR
    S[JSON spec] --> G[Generator]
    G -->|Candidate source| R[Sandbox worker]
    S --> C[Trusted checker]
    C -->|Examples and generated inputs| R
    R -->|JSON result or exception| C
    C -->|First failing counterexample| F[Repair feedback]
    F --> G
```

The trusted code is the checker, sandbox machinery, and repair loop. The checker stays in the host process and determines the verdict using Python checks registered by spec ID. Generated code and JSON contract strings are untrusted. Candidate code executes in a worker process. The `requires` and `ensures` strings are data for readers and Gemini prompts. VeriLoop never evaluates or executes them.

## Setup

From the root of a fresh clone on macOS or Linux, use Python 3.11 or later:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
```

Run the offline fake demo. Dedupe fails an example first, then repairs the candidate using that counterexample:

```sh
python -m veriloop run --spec dedupe_preserve_order --rounds 3 --fake
```

Live mode requires a running local Docker daemon reachable through a Unix socket. Build the worker image from the repo root. The runner looks for this exact tag:

```sh
docker build -t veriloop-sandbox:local .
```

With `GEMINI_API_KEY` set in the environment, run a single spec:

```sh
python -m veriloop run --spec clamp --rounds 3
```

The Gemini client reads its API key only from `GEMINI_API_KEY` in the environment. It uses the Google GenAI SDK and defaults to `gemini-3.5-flash-lite`. If the default model is rejected, set `GEMINI_MODEL` to a [model ID](https://aistudio.google.com/docs/models) your account can use and rerun the same command.

`--rounds N` allows up to N repairs after attempt 0, the initial check. The default is 3. The loop stops on the first pass. Use `--all` in place of `--spec clamp` to run all 30 specs. In a batch, a per-spec provider error is counted and the remaining specs still run. Authentication and configuration errors abort the batch. The CLI returns a nonzero exit code if any requested spec errors or fails verification.

### One live run and its log

After setup and the Docker build, run the block below from the repository root in an interactive terminal. It uses your exported key or prompts without echo, runs only `clamp` in a fresh directory, and prints that run's JSONL lines after checking that they contain neither the key nor its JSON-escaped form. The temporary log stays available at the path printed by the script.

```sh
python - <<'PY'
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

key = os.environ.get("GEMINI_API_KEY", "").strip()
if not key:
    key = getpass.getpass("Gemini API key: ").strip()
if not key:
    raise SystemExit("GEMINI_API_KEY is required.")

repo = Path.cwd()
if not (repo / "veriloop" / "__main__.py").is_file():
    raise SystemExit("Run this block from the VeriLoop repository root.")

proof_dir = Path(tempfile.mkdtemp(prefix="veriloop-live-"))
env = {**os.environ, "GEMINI_API_KEY": key}
env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo), env.get("PYTHONPATH"))))
result = subprocess.run(
    [sys.executable, "-m", "veriloop", "run", "--spec", "clamp", "--rounds", "3"],
    cwd=proof_dir,
    env=env,
)
log = proof_dir / "runs.jsonl"
if not log.is_file():
    print("No runs.jsonl was written.", file=sys.stderr)
    raise SystemExit(result.returncode or 1)
lines = log.read_text(encoding="utf-8")
if key in lines or json.dumps(key)[1:-1] in lines:
    raise SystemExit("Refusing to display the log because it contains the API key.")
print(log)
print(lines, end="")
raise SystemExit(result.returncode)
PY
```

## Attempt log

The CLI appends to `runs.jsonl` in the current directory. The root copy is gitignored. Every attempt line has a per-spec `run_id`, `spec_id`, `attempt`, `is_final`, generator and model, outcome, positional counterexample or null, duration in milliseconds, and UTC timestamp. Checked candidates also have a checker status and a SHA-256 code hash. The `diagnostic` field holds a bounded, credential-redacted message. Candidate source and raw provider responses stay out of the log.

Outcomes are `pass`, `fail`, `timeout`, `syntax_error`, and `api_error`. A missing function has outcome `fail` and checker status `missing_function`. All attempts for one spec run share a `run_id`. Only the last attempt of a completed run has `is_final: true`, whether it passed or exhausted its repair budget. Runs with no true final marker are incomplete and should be excluded from evaluation.

## Evaluation

Use the evaluation commands to collect a single run across all 30 specs, with up to three repairs each. A date selects the journal in the results directory and defaults to today's UTC date. Resume by passing the original date, even on a later day. Use the same generator and model for a resumed evaluation.

Run the offline fixtures in a separate results directory so they have their own journal:

```sh
python -m veriloop eval run --fake --rounds 3 --results-dir eval/results/offline
```

The evaluator writes each attempt to `eval/results/<date>.jsonl` by default. It skips specs whose journal already has a completed run, including specs that exhausted their repair budget. Gemini HTTP 429 stops the batch after the provider retries. Other per-spec API errors stay in the journal and the batch continues. Authentication and configuration errors stop the batch. Rerunning the same evaluation starts a fresh attempt sequence for each unfinished spec. A batch with unfinished specs exits nonzero.

Rebuild the reports from a journal without generating or executing candidates:

```sh
python -m veriloop eval report --date YYYY-MM-DD
```

This writes `eval/results/<date>.json` and `eval/results/report.md` for the selected journal. Use the same `--results-dir` when reporting on an offline or alternate directory. Both pass rates use the number of completed specs as the denominator. Pass@1 counts completed specs that passed at attempt 0. Pass after repairs counts completed specs whose final attempt passed. Failure counts and median durations cover attempts in completed runs, including attempts that failed before repair. The report lists API errors separately, including errors from specs that later completed. It reads the model and the UTC start date from the log.

### Live results

This was a single run across **n=30 specs**. These results do not establish a benchmark claim. Property testing checks behavior on generated inputs and does not prove correctness for all inputs.

| Metric | Result |
| --- | --- |
| UTC start date | 2026-12-30 |
| Model | `gemini-3.5-flash-lite` |
| Completed specs | 30/30 |
| API errors | 0 |
| Pass@1 | 25/30 (83.3%) |
| Pass after ≤3 repairs | 28/30 (93.3%) |
| Median attempt duration in completed runs | 32266 ms |
| Failed checker attempts | `example_fail` 6, `sandbox_violation` 7 |

[Evaluation report](eval/results/report.md)

## Sandbox

Each candidate call starts a fresh worker that receives the source, function name, and positional arguments over JSON on stdin. It emits a JSON result or error. A worker execution has a five-second timeout by default. Docker setup and cleanup have separate time limits.

The Docker worker image pins the official Python 3.11 slim base by digest. The runner uses a non-root user, disables container networking, and uses a read-only root with an 8 MiB `/tmp` tmpfs. It caps memory at 128 MiB, CPU at half a core, and processes at 32. The runner forwards no host environment variables or mounts. The entry point clears the container environment before starting Python. The runner sends a kill on timeout and attempts forced removal after each started run. Live mode fails when Docker or the worker image is unavailable.

The subprocess runner used by the fake demo and offline sandbox tests has an empty environment, a fresh working directory, a timeout, and an allowlist of Python builtins and imports. **The subprocess runner is not a security boundary.** It runs with the local user's OS permissions.

## Tests

```sh
python -m pytest -q
```

The Gemini client is mocked in tests. The Docker integration test uses the local daemon and worker image and skips if either is unavailable.
