"""Exercise the resumable evaluator and its reports without a live provider."""

import json
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from statistics import median

import pytest

from veriloop import __main__ as cli
from veriloop.evaluation import report_evaluation, run_evaluation
from veriloop.generator import FakeGenerator, GeneratorError
from veriloop.sandbox import subprocess_runner
from veriloop.specs import load_specs

_SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"
_DATE = date(2026, 1, 2)


def _subset(*ids):
    all_specs = load_specs(_SPEC_DIR)
    return {spec_id: all_specs[spec_id] for spec_id in ids}


def _paths(results):
    return (
        results / f"{_DATE}.jsonl",
        results / f"{_DATE}.json",
        results / "report.md",
    )


def _journal(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_resume_after_quota_skips_completed_specs_and_keeps_error(tmp_path: Path) -> None:
    # Deliberately supply them out of order. The runner visits specs in ID order.
    specs = _subset("sum_positive", "dedupe_preserve_order", "clamp")
    journal, summary, _ = _paths(tmp_path)
    first_calls = []
    retry_calls = []

    class Limited(FakeGenerator):
        def generate(self, spec):
            first_calls.append(spec.id)
            if spec.id == "clamp":
                return "def clamp(x, lo, hi): return x"
            return super().generate(spec)

        def repair(self, spec, previous_code, failure):
            if spec.id == "dedupe_preserve_order":
                raise GeneratorError("quota exhausted", http_status=429)
            return previous_code

    class Resumed(FakeGenerator):
        def generate(self, spec):
            retry_calls.append(spec.id)
            return super().generate(spec)

    @contextmanager
    def first_backend():
        yield Limited(), subprocess_runner

    @contextmanager
    def resumed_backend():
        yield Resumed(), subprocess_runner

    assert not run_evaluation(tmp_path, _DATE, specs, first_backend)
    assert first_calls == ["clamp", "dedupe_preserve_order"]
    before = _journal(journal)
    assert [row["attempt"] for row in before if row["spec_id"] == "clamp"] == [0, 1, 2, 3]
    assert before[-1]["outcome"] == "api_error" and not before[-1]["is_final"]
    assert json.loads(summary.read_text())["completed_specs"] == 1
    summary.unlink()

    assert run_evaluation(tmp_path, _DATE, specs, resumed_backend)
    assert retry_calls == ["dedupe_preserve_order", "sum_positive"]
    rows = _journal(journal)
    assert rows[:len(before)] == before
    assert sum(row["is_final"] for row in rows) == 3
    report = json.loads(summary.read_text())
    assert report["pass_at_1"] == {"passed": 1, "total": 3, "rate": 1 / 3}
    assert report["pass_after_repairs"] == {"passed": 2, "total": 3, "rate": 2 / 3}
    assert report["failure_taxonomy"] == {"example_fail": 5}
    assert report["api_errored_specs"] == ["dedupe_preserve_order"]
    assert len(report["api_errors"]) == 1 and report["api_errors"][0]["http_status"] == 429
    assert report["api_errors"][0]["run_id"] == before[-1]["run_id"]

    def unused_backend():
        pytest.fail("A completed evaluation must not open a backend.")

    assert run_evaluation(tmp_path, _DATE, specs, unused_backend)
    assert _journal(journal) == rows


def test_api_errored_and_incomplete_attempts_are_excluded(tmp_path: Path) -> None:
    specs = _subset("dedupe_preserve_order", "sum_positive")
    journal, summary, markdown = _paths(tmp_path)

    class Interrupted(FakeGenerator):
        def repair(self, spec, previous_code, failure):
            raise GeneratorError("unavailable", http_status=503)

    @contextmanager
    def backend():
        yield Interrupted(), subprocess_runner

    assert not run_evaluation(tmp_path, _DATE, specs, backend)
    rows = _journal(journal)
    assert [row["outcome"] for row in rows] == ["fail", "api_error", "pass"]
    report = json.loads(summary.read_text())
    assert report["evaluation_runs"] == 1 and report["n"] == 2 and report["completed_specs"] == 1
    assert report["date"] == datetime.fromisoformat(rows[0]["timestamp"]).astimezone(UTC).date().isoformat()
    assert (report["model"], report["generator"]) == (rows[0]["model"], rows[0]["generator"])
    assert report["pass_at_1"] == report["pass_after_repairs"] == {"passed": 1, "total": 1, "rate": 1.0}
    assert report["median_attempt_duration_ms"] == median([rows[-1]["duration_ms"]])
    assert report["failure_taxonomy"] == {}
    assert len(report["api_errors"]) == 1 and report["api_errors"][0]["http_status"] == 503
    assert [spec["status"] for spec in report["specs"]] == ["api_error", "pass"]
    assert [spec["attempt_count"] for spec in report["specs"]] == [0, 1]
    assert "Single run across n=2 specs. 1 completed." in markdown.read_text()
    assert "dedupe_preserve_order, attempt 1 (HTTP 503)" in markdown.read_text()

    original = (summary.read_bytes(), markdown.read_bytes())
    # Journals written before diagnostic logging must still regenerate the same reports.
    assert all("diagnostic" in row for row in rows)
    legacy_rows = [{key: value for key, value in row.items() if key != "diagnostic"} for row in rows]
    journal.write_text("".join(json.dumps(row) + "\n" for row in legacy_rows))
    summary.unlink()
    markdown.unlink()
    report_evaluation(tmp_path, _DATE, set(specs))
    assert (summary.read_bytes(), markdown.read_bytes()) == original


def test_cli_eval_and_report_from_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    specs = _subset("dedupe_preserve_order")
    monkeypatch.setattr(cli, "load_specs", lambda directory: specs)
    flags = ["--date", _DATE.isoformat(), "--results-dir", str(tmp_path)]
    assert cli.main(["eval", "run", "--fake", "--rounds", "3", *flags]) == 0
    journal, summary, markdown = _paths(tmp_path)
    report = json.loads(summary.read_text())
    assert report["pass_at_1"]["passed"] == 0
    assert report["pass_after_repairs"]["passed"] == 1
    assert report["median_attempt_duration_ms"] == median(
        row["duration_ms"] for row in _journal(journal)
    )
    markdown.unlink()
    monkeypatch.setattr(cli, "_candidate_backend", lambda fake: pytest.fail("Report opened a backend."))
    assert cli.main(["eval", "report", *flags]) == 0
    assert markdown.is_file()
