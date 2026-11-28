from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent_core import benchmark
from agent_core.benchmark import (
    LEGACY_BASELINE_REVISION,
    BenchmarkAssessment,
    BenchmarkModel,
    BenchmarkObservation,
    BenchmarkPricing,
    BenchmarkStrategy,
    BenchmarkTask,
    compare_paired,
    legacy_benchmark_strategy,
    run_benchmark,
)
from examples.benchmark_smoke import run_smoke


def test_repeated_trials_match_seeds_and_task_fixtures_and_report_oracle_outcomes(tmp_path):
    def fixture(inputs):
        return {"expected": inputs.task_id, "effects": []}

    def oracle(inputs, observation, environment):
        assert len(environment["effects"]) == 1
        status = "success" if observation.content == environment["expected"] else "partial"
        return BenchmarkAssessment(status, criterion_coverage=1.0 if status == "success" else 0.2)

    def driver(strategy_name):
        def execute(inputs, environment):
            environment["effects"].append(strategy_name)
            answer = inputs.task_id if strategy_name == "alternative" or inputs.task_id == "task1" else "PROTECTED_MODEL_ANSWER"
            return BenchmarkObservation(
                content=answer, declared_success=True, events=[],
                telemetry={"estimated_cost": 0.25, "reported_cost": None, "recovery_attempted": True},
            )

        return execute

    tasks = [BenchmarkTask(name, f"{name} objective", "fixture:v1", "tools:v1", "oracle:v1", fixture, oracle)
             for name in ("task1", "task2")]
    models = [BenchmarkModel("pinned", "stub", "version-v1")]
    strategies = [
        BenchmarkStrategy("baseline", "minimal", "baseline-sha", driver("baseline")),
        BenchmarkStrategy("alternative", "unified", "candidate-sha", driver("alternative")),
    ]
    report = run_benchmark(tasks=tasks, models=models, strategies=strategies, budget={"tools": 4}, repetitions=3)
    assert len(report.trials) == 12
    assert {trial.seed for trial in report.trials if trial.strategy_id == "baseline"} == {
        trial.seed for trial in report.trials if trial.strategy_id == "alternative"
    }
    assert all(trial.budget == {"tools": 4} for trial in report.trials)
    compare = report.comparisons[0]
    assert compare.independent_tasks == 2 and compare.paired_trials == 6
    assert compare.success_rate_difference == 0.5 and compare.confidence_interval == (0.0, 1.0)
    summary = {item["strategy_id"]: item for item in report.summary()}
    assert summary["baseline"]["false_success_rate"] == 0.5
    assert summary["baseline"]["partial_rate"] == 0.5
    assert summary["baseline"]["recovery_rate"] == 0.5
    assert summary["baseline"]["estimated_cost_per_validated_success"] == 0.5
    assert summary["baseline"]["reported_cost_per_validated_success"] is None
    assert summary["alternative"]["validated_success_rate"] == 1.0

    output = tmp_path / "report.json"
    report.write_json(output)
    content = output.read_text(encoding="utf-8")
    assert "PROTECTED_MODEL_ANSWER" not in content
    assert json.loads(content)["manifest"]["strategies"][1]["repository_revision"] == "candidate-sha"
    assert "Scripted runs" in report.to_markdown()
    single_task = [trial for trial in report.trials if trial.task_id == "task1"]
    assert compare_paired(single_task, baseline="baseline", alternative="alternative", model_id="pinned").confidence_interval is None


def test_natural_budget_and_oracle_inconclusive_are_distinct_from_false_success():
    def execute(inputs, environment):
        assert inputs.budget["tools"] == 11
        return BenchmarkObservation(content="answer", declared_success=True)

    def oracle(inputs, observation, environment):
        raise RuntimeError("protected oracle detail")

    task = BenchmarkTask("task", "Objective", "fixture", "tools", "oracle", lambda inputs: None, oracle)
    report = run_benchmark(
        tasks=[task], models=[BenchmarkModel("model", "provider", "version")],
        strategies=[BenchmarkStrategy("strategy", "optional", "hash", execute, natural_budget={"tools": 11})],
        budget={"tools": 3}, budget_panel="natural",
    )
    trial = report.trials[0]
    assert trial.assessment == BenchmarkAssessment("inconclusive", "oracle_exception:RuntimeError")
    assert trial.budget == {"tools": 11}
    summary = report.summary()[0]
    assert summary["false_success_rate"] == 0.0
    assert summary["inconclusive_success_declarations"] == 1
    assert trial.metrics["physical_provider_requests"] is None


def test_legacy_bridge_requires_the_exact_checkout_and_uses_the_external_fixture(monkeypatch, tmp_path):
    checkout = tmp_path / "previous"
    checkout.mkdir()
    fixture_path = tmp_path / "fixtures"
    fixture_path.mkdir()
    controls = {"revision": "wrong", "status": ""}

    def check_output(args, **kwargs):
        assert kwargs["cwd"] == checkout
        return controls["revision"] if args[1] == "rev-parse" else controls["status"]

    def launch(args, **kwargs):
        assert args[1:] == ["-m", "fixture_module"]
        assert kwargs["cwd"] == checkout
        payload = json.loads(kwargs["input"])
        assert payload["investigation"] is True
        assert payload["objective"] == "Measure"
        assert payload["fixture"] == {"environment_id": "stub"}
        assert "fixture" in kwargs["env"]["PYTHONPATH"]
        return SimpleNamespace(stdout=json.dumps({"status": "completed", "raw_content": "4"}))

    monkeypatch.setattr(benchmark.subprocess, "check_output", check_output)
    monkeypatch.setattr(benchmark.subprocess, "run", launch)
    arguments = {
        "strategy_id": "legacy", "role": "investigation", "checkout": checkout, "python": tmp_path / "python",
        "module": "fixture_module", "fixture_path": fixture_path,
        "request": lambda inputs, environment: {"environment_id": "stub"},
    }
    with pytest.raises(ValueError, match="unchanged checkout"):
        legacy_benchmark_strategy(**arguments)
    controls.update(revision=LEGACY_BASELINE_REVISION, status="M code.py")
    with pytest.raises(ValueError, match="unchanged checkout"):
        legacy_benchmark_strategy(**arguments)
    controls["status"] = ""
    strategy = legacy_benchmark_strategy(**arguments)
    task = BenchmarkTask(
        "task", "Measure", "fixture-id", "toolset-id", "oracle-id", lambda inputs: None,
        lambda inputs, output, environment: BenchmarkAssessment("success" if output.content == "4" else "failed"),
    )
    report = run_benchmark(tasks=[task], models=[BenchmarkModel("model", "scripted", "v1")], strategies=[strategy], budget={})
    assert report.manifest["strategies"][0]["repository_revision"] == LEGACY_BASELINE_REVISION
    assert report.trials[0].assessment.status == "success"


def test_scripted_smoke_uses_model_tool_results_and_current_journal(tmp_path):
    report = run_smoke(directory=tmp_path, revision="test-revision", repetitions=1, seed=9)
    assert len(report.trials) == 6
    assert all(trial.assessment.status == "success" for trial in report.trials)
    assert all(trial.metrics["application_tool_calls"] == 1 for trial in report.trials)
    assert all(trial.metrics["validation_invocations"] == 1 for trial in report.trials)
    assert any(trial.metrics["supervisory_invocations"] > 0 for trial in report.trials if trial.strategy_id == "supervised")
    assert all(trial.metrics["time_to_validated_seconds"] >= trial.metrics["duration_seconds"] for trial in report.trials)


def test_pricing_requires_cached_usage_when_given_a_discount():
    rates = BenchmarkPricing(input_per_million=2.0, output_per_million=8.0, cached_input_per_million=0.5)
    assert rates.estimate(1_000_000, 1_000_000, 500_000) == 9.25
    assert rates.estimate(1_000_000, 1_000_000, None) is None
