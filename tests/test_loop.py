"""Exercise repair budgets and log completion semantics with offline workers."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import pytest

from veriloop.checker import RunnerFailure
from veriloop.diagnostics import MAX_DIAGNOSTIC_CHARS
from veriloop.generator import FakeGenerator, GeneratorError, _repair_payload
from veriloop.loop import append_attempt, run_spec
from veriloop.sandbox import subprocess_runner
from veriloop.specs import load_spec

SPECS = Path(__file__).resolve().parents[1] / "specs"


def test_fake_loop_stops_on_pass_and_records_completed_run(tmp_path: Path) -> None:
    spec = load_spec(SPECS / "dedupe_preserve_order.json")
    log = tmp_path / "runs.jsonl"
    fake = Mock(wraps=FakeGenerator())
    fake.name, fake.model = "fake", None

    assert run_spec(
        spec, fake, subprocess_runner, rounds=3, record=lambda row: append_attempt(log, row)
    ) == "pass"

    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["attempt"] for row in rows] == [0, 1]
    assert [row["outcome"] for row in rows] == ["fail", "pass"]
    assert [row["is_final"] for row in rows] == [False, True]
    run_id = UUID(hex=rows[0]["run_id"])
    assert run_id.version == 4 and rows[1]["run_id"] == run_id.hex
    assert rows[0]["counterexample"] == [[3, 1, 3, 2, 1]]
    assert rows[1]["counterexample"] is None
    for row in rows:
        assert row["spec_id"] == spec.id
        assert row["generator"] == "fake" and row["model"] is None
        assert row["duration_ms"] >= 0
        assert datetime.fromisoformat(row["timestamp"]).utcoffset().total_seconds() == 0
        assert len(row["code_hash"]) == 64
    fake.repair.assert_called_once()


@pytest.mark.parametrize("rounds", [0, 3])
def test_persistent_failure_uses_exactly_the_repair_budget(rounds: int) -> None:
    spec = load_spec(SPECS / "clamp.json")
    bad = "def clamp(x, lo, hi): return x"
    gen = Mock(name="always-failing")
    gen.generate.return_value = gen.repair.return_value = bad
    rows = []

    assert run_spec(spec, gen, subprocess_runner, rounds=rounds, record=rows.append) == "fail"

    assert gen.repair.call_count == rounds
    assert [row.attempt for row in rows] == list(range(rounds + 1))
    assert [row.is_final for row in rows] == [False] * rounds + [True]


@pytest.mark.parametrize(
    ("source", "status", "outcome"),
    [("def clamp(", "syntax_error", "syntax_error"), ("def other(): pass", "missing_function", "fail")],
)
def test_invalid_candidate_can_be_repaired(source: str, status: str, outcome: str) -> None:
    spec = load_spec(SPECS / "clamp.json")
    gen = Mock()
    gen.generate.return_value = source
    gen.repair.return_value = "def clamp(x, lo, hi): return min(max(x, lo), hi)"
    rows = []

    assert run_spec(spec, gen, subprocess_runner, rounds=1, record=rows.append) == "pass"

    assert [row.outcome for row in rows] == [outcome, "pass"]
    assert rows[0].check_status == status
    assert [row.is_final for row in rows] == [False, True]
    spec_arg, previous, failure = gen.repair.call_args.args
    assert spec_arg == spec and previous == source
    assert failure.status == status
    assert failure.expected.value == 5


def test_interruption_during_repair_has_no_final_marker() -> None:
    spec = load_spec(SPECS / "clamp.json")
    gen = Mock()
    gen.generate.return_value = "def clamp(x, lo, hi): return x"
    gen.repair.side_effect = GeneratorError("provider unavailable")
    rows = []

    assert run_spec(spec, gen, subprocess_runner, rounds=3, record=rows.append) == "api_error"

    assert [row.outcome for row in rows] == ["fail", "api_error"]
    assert rows[0].run_id == rows[1].run_id
    assert not any(row.is_final for row in rows)


def test_sandbox_diagnostic_matches_journal_without_exposing_candidate(tmp_path: Path) -> None:
    spec = load_spec(SPECS / "clamp.json")
    journal = tmp_path / "attempts.jsonl"
    candidate = "import csv\ndef clamp(x, lo, hi): return x"
    key = "test-only-log-credential"
    gen = Mock()
    gen.name, gen.model = "fake", None
    gen.generate.return_value = candidate
    gen.repair.side_effect = GeneratorError("stop after collecting repair feedback")

    def make_runner(source, name):
        def run(args):
            raise RunnerFailure(
                "sandbox_violation",
                f"Import of 'csv' is not allowed. {key}\n{source!r}\n"
                "Authorization: Bearer fake-journal-token\n"
                + "x" * MAX_DIAGNOSTIC_CHARS + "end-of-journal-marker",
            )
        return run

    outcome = run_spec(
        spec, gen, make_runner, rounds=1, record=lambda row: append_attempt(journal, row, secret=key)
    )

    assert outcome == "api_error"
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    first, last = rows
    assert first["check_status"] == "sandbox_violation"
    assert first["code_hash"] == hashlib.sha256(candidate.encode()).hexdigest()
    assert first["counterexample"] == [9, 0, 5]
    assert first["diagnostic"].startswith("Import of 'csv' is not allowed. [redacted]")
    assert "[candidate source omitted]" in first["diagnostic"]
    assert "Bearer [redacted]" in first["diagnostic"]
    assert len(first["diagnostic"]) == MAX_DIAGNOSTIC_CHARS
    assert first["diagnostic"].endswith(" [truncated]")
    repair = _repair_payload(*gen.repair.call_args.args, secret=key)
    assert repair["counterexample"]["actual"]["diagnostic"] == first["diagnostic"]
    assert last["diagnostic"] == "stop after collecting repair feedback"
    for value in (key, "fake-journal-token", "end-of-journal-marker", candidate,
                  "def clamp(x, lo, hi): return x"):
        assert value not in journal.read_text()
