"""Run synthetic benchmark arms offline and optionally measure the pinned predecessor."""

from __future__ import annotations

import argparse
import subprocess
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_core.acceptance import AcceptancePolicy, AcceptanceResult
from agent_core.benchmark import (
    BenchmarkAssessment,
    BenchmarkModel,
    BenchmarkObservation,
    BenchmarkTask,
    TrialInputs,
    legacy_benchmark_strategy,
    run_benchmark,
    structured_benchmark_strategy,
)
from examples.benchmark_fixture import setup_measurement


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Write the machine-readable report here.")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--legacy-checkout", type=Path)
    parser.add_argument("--legacy-python", type=Path)
    parser.add_argument("--revision", help="Label the candidate source revision explicitly.")
    args = parser.parse_args()
    if (args.legacy_checkout is None) != (args.legacy_python is None):
        parser.error("--legacy-checkout and --legacy-python must be provided together")
    root = Path(__file__).resolve().parents[1]
    revision = args.revision or current_revision(root)
    with TemporaryDirectory(prefix="agent-core-benchmark-") as directory:
        report = run_smoke(
            directory=Path(directory), revision=revision, repetitions=args.repetitions, seed=args.seed,
            legacy_checkout=args.legacy_checkout, legacy_python=args.legacy_python,
        )
        if args.json is not None:
            report.write_json(args.json)
        print(report.to_markdown(), end="")
        if any(trial.assessment.status != "success" for trial in report.trials):
            raise SystemExit(1)


def current_revision(root: Path) -> str:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain", "--", "agent_core", "examples"], cwd=root, text=True)
    return f"{head}+working-tree" if changes.strip() else head


def run_smoke(
    *, directory: Path, revision: str, repetitions: int, seed: int,
    legacy_checkout: Path | None = None, legacy_python: Path | None = None,
):
    trials = count()

    def setup(inputs: TrialInputs, value: int):
        def validate(candidate):
            return (
                AcceptanceResult("accepted") if candidate.content.strip() == str(value)
                and candidate.has_observation("measure", arguments={}, content=str(value))
                else AcceptanceResult("rejected", ("Report the integer from the measurement tool.",))
            )

        return setup_measurement(
            directory=directory / f"trial-{next(trials)}", objective=inputs.objective, value=value,
            model=inputs.model.version, budget=dict(inputs.budget),
            acceptance=AcceptancePolicy(validate, required_tools=("measure",), version="measure-v1"),
        )

    def oracle(inputs: TrialInputs, result: BenchmarkObservation, value: int) -> BenchmarkAssessment:
        if result.content.strip() == str(value):
            return BenchmarkAssessment("success", criterion_coverage=1.0)
        return BenchmarkAssessment("failed", "incorrect_measurement", criterion_coverage=0.0)

    tasks = [BenchmarkTask(
        task_id=f"measure-{value}", objective="Use the measurement tool and report its result.",
        environment_id=f"measurement-fixture-v1:{value}", toolset_id="measure-v1", oracle_id="exact-integer-v1",
        environment_factory=lambda inputs, value=value: value, oracle=oracle, difficulty="smoke",
        expected_outcome="exact observed integer",
    ) for value in (42, 317)]
    strategies = [
        structured_benchmark_strategy(strategy_id="minimal", role="minimal", repository_revision=revision, setup=setup),
        structured_benchmark_strategy(strategy_id="unified", role="unified", repository_revision=revision, setup=setup),
        structured_benchmark_strategy(
            strategy_id="supervised", role="investigation", repository_revision=revision, setup=setup,
        ),
    ]
    if legacy_checkout is not None and legacy_python is not None:
        strategies.extend(legacy_benchmark_strategy(
            strategy_id=name, role=role, checkout=legacy_checkout, python=legacy_python,
            module="benchmark_fixture", fixture_path=Path(__file__).resolve().parent,
            request=lambda inputs, value: {"value": value}, timeout_seconds=30,
        ) for name, role in (("legacy-plain", "plain_structured"), ("legacy-supervised", "investigation")))
    return run_benchmark(
        tasks=tasks, models=[BenchmarkModel("scripted-measure", "scripted", "measurement-actor-v1")],
        strategies=strategies, budget={"iterations": 6, "tools": 4}, repetitions=repetitions, seed=seed,
    )


if __name__ == "__main__":
    main()
