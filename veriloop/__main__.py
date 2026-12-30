"""Command-line entry point for the VeriLoop repair loop."""

import argparse
import json
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path

from .evaluation import DEFAULT_RESULTS, EVAL_ROUNDS, EvaluationError, report_evaluation, run_evaluation
from .generator import FakeGenerator, GeminiGenerator, Generator, GeneratorConfigurationError, redact_secret
from .loop import DEFAULT_LOG, Attempt, append_attempt, run_spec
from .sandbox import RunnerFactory, SandboxUnavailable, docker_sandbox, subprocess_runner
from .specs import SpecError, load_specs

SPECS_DIR = Path(__file__).resolve().parents[1] / "specs"


def _rounds(value: str) -> int:
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("rounds must be a non-negative integer") from None
    if count < 0:
        raise argparse.ArgumentTypeError("rounds must be a non-negative integer")
    return count


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m veriloop")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Generate, check, and repair Python functions.")
    selection = run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--spec", metavar="ID", help="Run one spec by ID.")
    selection.add_argument("--all", action="store_true", help="Run all available specs.")
    run.add_argument("--rounds", type=_rounds, default=3, metavar="N",
                     help="Allow up to N repairs after the initial check (default: 3).")
    run.add_argument("--fake", action="store_true", help="Use offline fixtures and a subprocess.")
    evaluation = commands.add_parser("eval", help="Run or report a single resumable evaluation.")
    eval_commands = evaluation.add_subparsers(dest="eval_command", required=True)
    evaluate = eval_commands.add_parser("run", help="Run incomplete specs and then write reports.")
    evaluate.add_argument("--fake", action="store_true", help="Use offline fixtures and a subprocess.")
    evaluate.add_argument("--rounds", type=int, choices=[EVAL_ROUNDS], default=EVAL_ROUNDS,
                          help="Use the fixed budget of three repair rounds.")
    report = eval_commands.add_parser("report", help="Rebuild reports from the evaluation journal.")
    for command in (evaluate, report):
        command.add_argument("--date", type=_date, help="Evaluation filename date in YYYY-MM-DD (UTC today by default).")
        command.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS,
                             help="Output directory (default: eval/results).")
    return parser


def _date(value: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError("date must be YYYY-MM-DD") from None
    if parsed.isoformat() != value:
        raise argparse.ArgumentTypeError("date must be YYYY-MM-DD")
    return parsed


@contextmanager
def _candidate_backend(fake: bool) -> Iterator[tuple[Generator, RunnerFactory]]:
    if fake:
        yield FakeGenerator(), subprocess_runner
        return
    with ExitStack() as stack:
        generator = GeminiGenerator()
        stack.callback(generator.close)
        yield generator, stack.enter_context(docker_sandbox())


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested specs and return a process exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    secret = os.environ.get("GEMINI_API_KEY", "").strip()

    def record(attempt: Attempt) -> None:
        append_attempt(DEFAULT_LOG, attempt, secret=secret)
        status = attempt.check_status or attempt.outcome
        input_text = ""
        if attempt.counterexample is not None:
            counterexample = redact_secret(attempt.counterexample, secret)
            input_text = " | counterexample input: " + json.dumps(counterexample, ensure_ascii=True)
        message = f"{attempt.spec_id} attempt {attempt.attempt}: {status}{input_text}"
        if attempt.message:
            message += f" | {attempt.message}"
        print(redact_secret(message, secret), flush=True)

    completed = errored = failed = 0
    try:
        specs = load_specs(SPECS_DIR)
        if args.command == "eval":
            day = args.date or datetime.now(UTC).date()
            if args.eval_command == "report":
                report_evaluation(args.results_dir, day, set(specs))
                return 0
            finished = run_evaluation(
                args.results_dir, day, specs, partial(_candidate_backend, args.fake), secret=secret
            )
            return int(not finished)
        if args.spec is not None and args.spec not in specs:
            parser.error(f"unknown spec ID {redact_secret(args.spec, secret)!r}")
        selected = [specs[args.spec]] if args.spec is not None else list(specs.values())

        with _candidate_backend(args.fake) as (generator, make_runner):
            for spec in selected:
                outcome = run_spec(
                    spec, generator, make_runner, rounds=args.rounds, record=record
                )
                if outcome == "api_error":
                    errored += 1
                else:
                    completed += 1
                    failed += outcome != "pass"
    except (GeneratorConfigurationError, SandboxUnavailable, SpecError, EvaluationError) as error:
        print(redact_secret(str(error), secret), file=sys.stderr)
        return 1
    except OSError:
        print("Could not access a local VeriLoop spec, log, or report file.", file=sys.stderr)
        return 1

    if args.all:
        print(f"Completed: {completed} | Errored: {errored} | Failed verification: {failed}")
    return int(bool(errored or failed))


if __name__ == "__main__":
    sys.exit(main())
