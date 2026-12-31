"""Run a single evaluation across the installed specs and report from its journal."""

import fcntl
import json
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from .generator import Generator
from .loop import Attempt, append_attempt, run_spec
from .sandbox import RunnerFactory
from .specs import JsonValue, Spec

EVAL_ROUNDS = 3
DEFAULT_RESULTS = Path("eval/results")
Backend = Callable[[], AbstractContextManager[tuple[Generator, RunnerFactory]]]


class EvaluationError(ValueError):
    """The selected journal or evaluation configuration cannot be used."""


@dataclass
class EvaluationLog:
    """The journal and the unique completed run for each scored spec."""

    attempts: list[Attempt]
    completed: dict[str, list[Attempt]]

    @classmethod
    def read(cls, path: Path, spec_ids: set[str]) -> "EvaluationLog":
        """Read a dated JSONL journal and validate run boundaries."""
        if not path.exists():
            return cls([], {})
        attempts: list[Attempt] = []
        runs: dict[str, list[Attempt]] = {}
        completed: dict[str, list[Attempt]] = {}
        with path.open(encoding="utf-8") as journal:
            for line_number, line in enumerate(journal, 1):
                try:
                    fields = json.loads(line)
                    if not isinstance(fields, dict):
                        raise ValueError("Expected an attempt object.")
                    diagnostic = fields.pop("diagnostic", "")
                    if not isinstance(diagnostic, str):
                        raise ValueError("Expected a text diagnostic.")
                    row = Attempt(message=diagnostic, **fields)
                    _validate_attempt(row, spec_ids)
                except (TypeError, ValueError) as error:
                    raise EvaluationError(f"Invalid evaluation log row at {path}:{line_number}.") from error
                if attempts and (row.generator, row.model) != (attempts[0].generator, attempts[0].model):
                    raise EvaluationError("An evaluation journal must use a single generator and model.")
                run = runs.setdefault(row.run_id, [])
                if (row.attempt != len(run) or row.spec_id in completed or
                        (run and (run[0].spec_id != row.spec_id or run[-1].outcome == "api_error"))):
                    raise EvaluationError(f"Invalid evaluation attempt sequence at {path}:{line_number}.")
                run.append(row)
                attempts.append(row)
                if row.is_final:
                    completed[row.spec_id] = run
        return cls(attempts, completed)

    def report(self, spec_ids: set[str]) -> dict[str, JsonValue]:
        """Summarize completed runs and retain each API error from the journal."""
        first = self.attempts[0]
        api_errors: list[JsonValue] = []
        api_errored_specs: set[str] = set()
        latest = {}
        for row in self.attempts:
            latest[row.spec_id] = row
            if row.outcome == "api_error":
                api_errored_specs.add(row.spec_id)
                api_errors.append({
                    "spec_id": row.spec_id, "run_id": row.run_id, "attempt": row.attempt,
                    "http_status": row.api_status, "timestamp": row.timestamp,
                })

        scored = [attempt for run in self.completed.values() for attempt in run]
        failures = Counter(
            attempt.check_status or attempt.outcome for attempt in scored if attempt.outcome != "pass"
        )
        spec_rows: list[JsonValue] = []
        for spec_id in sorted(spec_ids):
            run = self.completed.get(spec_id)
            if run:
                spec_rows.append({
                    "spec_id": spec_id, "status": run[-1].outcome, "run_id": run[0].run_id,
                    "attempt_count": len(run),
                    "attempts": [
                        {"attempt": row.attempt, "outcome": row.outcome,
                         "check_status": row.check_status, "duration_ms": row.duration_ms}
                        for row in run
                    ],
                })
            else:
                last = latest.get(spec_id)
                status = "pending" if last is None else (
                    "api_error" if last.outcome == "api_error" else "incomplete"
                )
                spec_rows.append({
                    "spec_id": spec_id, "status": status, "run_id": None,
                    "attempt_count": 0, "attempts": [],
                })

        count = len(self.completed)
        return {
            "date": _utc_date(first.timestamp).isoformat(),
            "generator": first.generator,
            "model": first.model,
            "n": len(spec_ids),
            "evaluation_runs": 1,
            "repair_rounds": EVAL_ROUNDS,
            "completed_specs": count,
            "pass_at_1": _rate(sum(run[0].outcome == "pass" for run in self.completed.values()), count),
            "pass_after_repairs": _rate(
                sum(run[-1].outcome == "pass" for run in self.completed.values()), count
            ),
            "failure_taxonomy": dict(sorted(failures.items())),
            "median_attempt_duration_ms": median(row.duration_ms for row in scored) if scored else None,
            "api_errored_specs": sorted(api_errored_specs),
            "api_errors": api_errors,
            "specs": spec_rows,
        }


def run_evaluation(
    results: Path,
    day: date,
    specs: Mapping[str, Spec],
    backend: Backend,
    *,
    secret: str = "",
) -> bool:
    """Run unfinished specs in order and write a report from durable attempt rows."""
    with _lock_results(results):
        journal = results / f"{day.isoformat()}.jsonl"
        spec_ids = set(specs)
        log = EvaluationLog.read(journal, spec_ids)
        pending = sorted(spec_ids - log.completed.keys())
        try:
            if pending:
                with backend() as (generator, make_runner):
                    if log.attempts:
                        first = log.attempts[0]
                        if (first.generator, first.model) != (generator.name, generator.model):
                            raise EvaluationError(
                                "Resume with the original generator and model or use another results directory."
                            )
                    quota_stop = False

                    def record(attempt: Attempt) -> None:
                        nonlocal quota_stop
                        append_attempt(journal, attempt, secret=secret)
                        progress = f"{attempt.spec_id} attempt {attempt.attempt}: {attempt.outcome}"
                        print(progress, flush=True)
                        quota_stop = attempt.outcome == "api_error" and attempt.api_status == 429

                    for spec_id in pending:
                        run_spec(specs[spec_id], generator, make_runner, rounds=EVAL_ROUNDS, record=record)
                        if quota_stop:
                            print("Gemini reached its rate or quota limit. Resume using the same evaluation date.")
                            break
        finally:
            log = EvaluationLog.read(journal, spec_ids)
            if log.attempts:
                _write_report(results, day, log.report(spec_ids))
        return len(log.completed) == len(spec_ids)


def report_evaluation(results: Path, day: date, spec_ids: set[str]) -> None:
    """Rebuild both reports from the selected journal without running candidates."""
    with _lock_results(results):
        journal = results / f"{day.isoformat()}.jsonl"
        log = EvaluationLog.read(journal, spec_ids)
        if not log.attempts:
            raise EvaluationError(f"No evaluation attempts found in {journal}.")
        _write_report(results, day, log.report(spec_ids))


def _utc_date(timestamp: str) -> date:
    value = datetime.fromisoformat(timestamp)
    if value.tzinfo is None:
        raise ValueError("Expected a timestamp with a timezone.")
    return value.astimezone(UTC).date()


def _validate_attempt(row: Attempt, spec_ids: set[str]) -> None:
    """Validate the fields used for grouping and metrics."""
    _utc_date(row.timestamp)
    if (
        not isinstance(row.run_id, str) or not row.run_id or row.spec_id not in spec_ids
        or type(row.attempt) is not int or not 0 <= row.attempt <= EVAL_ROUNDS
        or type(row.duration_ms) is not int or row.duration_ms < 0
        or type(row.is_final) is not bool
        or row.outcome not in ("pass", "fail", "timeout", "syntax_error", "api_error")
        or (row.outcome == "pass" and not row.is_final)
        or (row.is_final and row.outcome == "api_error")
        or (row.is_final and row.outcome != "pass" and row.attempt != EVAL_ROUNDS)
        or row.generator not in ("fake", "gemini")
        or (row.model is not None and not re.fullmatch(r"(?:models/)?[A-Za-z0-9][A-Za-z0-9._-]*", row.model))
        or (row.check_status is not None and not re.fullmatch(r"[a-z_]+", row.check_status))
        or (row.api_status is not None and type(row.api_status) is not int)
    ):
        raise ValueError("Invalid attempt fields.")


def _rate(passed: int, count: int) -> JsonValue:
    return {"passed": passed, "total": count, "rate": passed / count if count else None}


@contextmanager
def _lock_results(results: Path) -> Iterator[None]:
    results.mkdir(parents=True, exist_ok=True)
    with (results / ".eval.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise EvaluationError("Another evaluation command is using these results.") from error
        yield


def _write_report(results: Path, day: date, report: dict[str, JsonValue]) -> None:
    _atomic_write(results / f"{day.isoformat()}.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    _atomic_write(results / "report.md", _markdown(report))


def _atomic_write(path: Path, content: str) -> None:
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _markdown(report: dict[str, JsonValue]) -> str:
    def rate(key: str) -> str:
        metric = report[key]
        if metric["rate"] is None:
            return "Unavailable (0 completed)"
        return f'{metric["passed"]}/{metric["total"]} ({metric["rate"]:.1%})'

    model = report["model"] or report["generator"]
    duration = report["median_attempt_duration_ms"]
    median_text = f"{duration} ms" if duration is not None else "Unavailable"
    errors = report["api_errors"]
    lines = [
        "# VeriLoop evaluation", "",
        f'Single run across n={report["n"]} specs. {report["completed_specs"]} completed. '
        "Both pass rates use the completed specs as their denominator.", "",
        f'- Log start date (UTC) — {report["date"]}', f"- Model — {model}",
        f'- Repair limit — {report["repair_rounds"]}', f'- Pass@1 — {rate("pass_at_1")}',
        f'- Pass after ≤3 repairs — {rate("pass_after_repairs")}',
        f"- Median attempt duration in completed runs — {median_text}", "",
        "## Failed checker attempts in completed runs", "",
    ]
    taxonomy = report["failure_taxonomy"]
    lines.extend([f"- {kind} — {count}" for kind, count in taxonomy.items()] or ["None."])
    api_specs = len(report["api_errored_specs"])
    lines.extend(["", "## API errors", "", f"{len(errors)} logged API errors across {api_specs} specs."])
    for error in errors:
        status = f' (HTTP {error["http_status"]})' if error["http_status"] is not None else ""
        lines.append(
            f'- {error["spec_id"]}, attempt {error["attempt"]}{status}, '
            f'run {error["run_id"]}, {error["timestamp"]}'
        )
    lines.extend([
        "", "## Per-spec attempts", "",
        "| Spec | Status | Attempts in completed run | Outcomes |",
        "| --- | --- | ---: | --- |",
    ])
    for row in report["specs"]:
        outcomes = ", ".join(
            str(attempt["check_status"] or attempt["outcome"]) for attempt in row["attempts"]
        ) or "—"
        lines.append(
            f'| {row["spec_id"]} | {row["status"]} | {row["attempt_count"]} | {outcomes} |'
        )
    return "\n".join(lines) + "\n"
