"""Domain-independent, paired evaluation of agent execution strategies."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import mean
from time import monotonic
from typing import Any, Literal

from agent_core.execution_context import ExecutionContext
from agent_core.execution_journal import (
    ExecutionEvent,
    ExecutionJournal,
    execution_journal_scope,
    iter_execution_events,
    record_execution_event,
)
from agent_core.run_context import RunContext
from agent_core.run_models import AgentRunResult
from agent_core.run_service import AgentRunService
from agent_core.structured_tasks import StructuredTaskSpec

LEGACY_BASELINE_REVISION = "637b92b69b58ce625eb17b1a85da29206e5ab4b6"

ComparisonBudget = Literal["equal", "natural"]
StrategyRole = Literal["minimal", "plain_structured", "investigation", "unified", "optional"]
AssessmentStatus = Literal["success", "partial", "failed", "inconclusive"]


@dataclass(frozen=True, slots=True)
class BenchmarkPricing:
    input_per_million: float
    output_per_million: float
    currency: str = "USD"
    cached_input_per_million: float | None = None
    dated_price_id: str = ""

    def estimate(self, inputs: int | None, outputs: int | None, cached: int | None) -> float | None:
        if inputs is None or outputs is None:
            return None
        if self.cached_input_per_million is None:
            return (inputs * self.input_per_million + outputs * self.output_per_million) / 1_000_000
        if cached is None or cached > inputs:
            return None
        return ((inputs - cached) * self.input_per_million + cached * self.cached_input_per_million
                + outputs * self.output_per_million) / 1_000_000


@dataclass(frozen=True, slots=True)
class BenchmarkModel:
    model_id: str
    provider: str
    version: str
    configuration: Mapping[str, Any] = field(default_factory=dict)
    pricing: BenchmarkPricing | None = None


@dataclass(frozen=True, slots=True)
class TrialInputs:
    task_id: str
    objective: str
    model: BenchmarkModel
    budget: Mapping[str, Any]
    repetition: int
    seed: int


@dataclass(frozen=True, slots=True)
class BenchmarkAssessment:
    status: AssessmentStatus
    failure_class: str | None = None
    criterion_coverage: float | None = None

    def __post_init__(self) -> None:
        if self.status not in {"success", "partial", "failed", "inconclusive"}:
            raise ValueError("Unknown benchmark assessment status")
        if self.criterion_coverage is not None and not 0.0 <= self.criterion_coverage <= 1.0:
            raise ValueError("Criterion coverage must be between 0 and 1")


@dataclass(slots=True)
class BenchmarkObservation:
    """An actor result for an independent scorer. Its raw content stays out of reports."""

    content: str = ""
    output: Any = None
    lifecycle: str | None = None
    outcome: str | None = None
    termination_reason: str | None = None
    declared_success: bool = False
    failure_class: str | None = None
    events: Sequence[ExecutionEvent] | None = None
    run_data: Mapping[str, Any] = field(default_factory=dict)
    telemetry: Mapping[str, int | float | bool | None] = field(default_factory=dict)

    @classmethod
    def from_result(
        cls, result: AgentRunResult | Mapping[str, Any], *, journal: ExecutionJournal | None = None,
        context: RunContext | None = None, declared_success: bool | None = None,
    ) -> BenchmarkObservation:
        data: Mapping[str, Any] = result.to_dict() if isinstance(result, AgentRunResult) else result
        metadata = _mapping(data.get("metadata"))
        error = _mapping(data.get("error"))
        events = None
        if journal is not None and context is not None:
            run_id = _text(data.get("run_id")) or context.run_id
            if run_id is not None:
                events = list(iter_execution_events(journal, namespace_id=context.namespace_id, run_id=run_id))
        outcome = _text(data.get("outcome")) or _text(metadata.get("outcome"))
        lifecycle = _text(data.get("status"))
        if declared_success is None:
            # The historical runtime used completed as its only success signal.
            # The current runtime explicitly identifies verified success.
            declared_success = outcome == "verified_success" if outcome else lifecycle == "completed" and not error
        return cls(
            content=_text(data.get("raw_content")) or "", output=data.get("output"), lifecycle=lifecycle,
            outcome=outcome, termination_reason=_text(data.get("termination_reason")) or _text(metadata.get("stop_reason")),
            declared_success=declared_success, failure_class=_text(error.get("kind")), events=events, run_data=data,
        )


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    task_id: str
    objective: str
    environment_id: str
    toolset_id: str
    oracle_id: str
    environment_factory: Callable[[TrialInputs], Any]
    oracle: Callable[[TrialInputs, BenchmarkObservation, Any], BenchmarkAssessment]
    difficulty: str = "unspecified"
    expected_outcome: str | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkStrategy:
    strategy_id: str
    role: StrategyRole
    repository_revision: str
    execute: Callable[[TrialInputs, Any], BenchmarkObservation]
    configuration: Mapping[str, Any] = field(default_factory=dict)
    natural_budget: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkTrial:
    task_id: str
    strategy_id: str
    model_id: str
    environment_id: str
    toolset_id: str
    repetition: int
    seed: int
    budget: Mapping[str, Any]
    assessment: BenchmarkAssessment
    declared_success: bool
    lifecycle: str | None
    outcome: str | None
    termination_reason: str | None
    metrics: Mapping[str, int | float | bool | None]


@dataclass(frozen=True, slots=True)
class PairedComparison:
    baseline: str
    alternative: str
    model_id: str
    independent_tasks: int
    paired_trials: int
    success_rate_difference: float | None
    confidence_interval: tuple[float, float] | None
    confidence_level: float


@dataclass(slots=True)
class BenchmarkReport:
    manifest: dict[str, Any]
    trials: list[BenchmarkTrial]
    comparisons: list[PairedComparison]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "manifest": self.manifest,
            "trials": [asdict(trial) for trial in self.trials],
            "summary": self.summary(),
            "comparisons": [asdict(comparison) for comparison in self.comparisons],
        }

    def write_json(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    def summary(self) -> list[dict[str, Any]]:
        groups: dict[tuple[str, str], list[BenchmarkTrial]] = defaultdict(list)
        for trial in self.trials:
            groups[trial.strategy_id, trial.model_id].append(trial)
        return [_summarize_trials(strategy, model, group) for (strategy, model), group in sorted(groups.items())]

    def to_markdown(self) -> str:
        lines = [
            "# Benchmark results", "",
            f"Run type **{self.manifest['execution']}**. Budget panel **{self.manifest['budget_panel']}**.", "",
            "| Strategy | Model | Trials | Validated success | Partial | False success |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for item in self.summary():
            lines.append(
                f"| {item['strategy_id']} | {item['model_id']} | {item['trials']} | "
                f"{item['validated_success_rate']:.1%} | {item['partial_rate']:.1%} | {item['false_success_rate']:.1%} |"
            )
        lines.extend(["", "## Paired validated success", ""])
        for pair in self.comparisons:
            delta = "unavailable" if pair.success_rate_difference is None else f"{pair.success_rate_difference:+.1%}"
            bounds = pair.confidence_interval
            interval = "unavailable" if bounds is None else f"{bounds[0]:+.1%} to {bounds[1]:+.1%}"
            lines.append(
                f"- {pair.alternative} versus {pair.baseline} on {pair.model_id}. Difference {delta}. "
                f"Task-cluster interval {interval} at {pair.confidence_level:.0%} confidence "
                f"across {pair.independent_tasks} independent task identities."
            )
        if self.manifest["execution"] == "scripted":
            lines.extend(["", "Scripted runs test controlled behavior. Real-model performance requires real-model trials."])
        return "\n".join(lines) + "\n"


def run_benchmark(
    *, tasks: Sequence[BenchmarkTask], models: Sequence[BenchmarkModel], strategies: Sequence[BenchmarkStrategy],
    budget: Mapping[str, Any], repetitions: int = 1, seed: int = 0,
    budget_panel: ComparisonBudget = "equal", execution: Literal["scripted", "real_model"] = "scripted",
    bootstrap_samples: int = 2_000, confidence_level: float = 0.95,
) -> BenchmarkReport:
    """Run matched strategies against fresh fixtures and an independent oracle per trial."""
    for identifiers in (
        [task.task_id for task in tasks], [model.model_id for model in models],
        [strategy.strategy_id for strategy in strategies],
    ):
        if not identifiers or any(not ident for ident in identifiers) or len(set(identifiers)) != len(identifiers):
            raise ValueError("Task, model and strategy IDs must be nonempty and unique within their category")
    if isinstance(repetitions, bool) or repetitions < 1 or bootstrap_samples < 0:
        raise ValueError("Use positive repetitions and nonnegative bootstrap samples")
    if budget_panel not in {"equal", "natural"} or execution not in {"scripted", "real_model"}:
        raise ValueError("Unsupported benchmark panel or execution kind")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("Confidence level must be between 0 and 1")

    report = BenchmarkReport(
        manifest={
            "seed": seed, "repetitions": repetitions, "budget_panel": budget_panel, "execution": execution,
            "shared_budget": dict(budget), "confidence_level": confidence_level, "bootstrap_samples": bootstrap_samples,
            "matching": {"model": "within each pinned model configuration", "tools": "declared shared task fixture"},
            "tasks": [{
                "task_id": task.task_id, "difficulty": task.difficulty, "environment_id": task.environment_id,
                "toolset_id": task.toolset_id, "oracle_id": task.oracle_id, "expected_outcome": task.expected_outcome,
                "objective_sha256": hashlib.sha256(task.objective.encode()).hexdigest(),
            } for task in tasks],
            "models": [asdict(model) for model in models],
            "strategies": [{
                "strategy_id": strategy.strategy_id, "role": strategy.role,
                "repository_revision": strategy.repository_revision, "configuration": dict(strategy.configuration),
                "natural_budget": dict(strategy.natural_budget) if strategy.natural_budget is not None else None,
            } for strategy in strategies],
        }, trials=[], comparisons=[],
    )
    # Reject non-serializable configuration before spending any provider requests.
    json.dumps(report.manifest, allow_nan=False)
    for task in tasks:
        for model in models:
            for repetition in range(repetitions):
                trial_seed = _trial_seed(seed, task.task_id, model.model_id, repetition)
                order = list(strategies)
                random.Random(trial_seed).shuffle(order)
                for strategy in order:
                    effective_budget = strategy.natural_budget if budget_panel == "natural" else None
                    inputs = TrialInputs(task.task_id, task.objective, deepcopy(model),
                                         deepcopy(dict(budget if effective_budget is None else effective_budget)),
                                         repetition, trial_seed)
                    report.trials.append(_run_trial(task, strategy, inputs))
    for strategy in strategies[1:]:
        for model in models:
            report.comparisons.append(compare_paired(
                report.trials, baseline=strategies[0].strategy_id, alternative=strategy.strategy_id,
                model_id=model.model_id, seed=seed, samples=bootstrap_samples, confidence_level=confidence_level,
            ))
    return report


def _trial_seed(seed: int, task_id: str, model_id: str, repetition: int) -> int:
    value = json.dumps([seed, task_id, model_id, repetition], ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], byteorder="big")


def _run_trial(task: BenchmarkTask, strategy: BenchmarkStrategy, inputs: TrialInputs) -> BenchmarkTrial:
    environment = task.environment_factory(inputs)
    started = monotonic()
    try:
        observation = strategy.execute(inputs, environment)
    except Exception as exc:
        observation = BenchmarkObservation(lifecycle="failed", failure_class=f"execution_exception:{type(exc).__name__}")
    execution_seconds = monotonic() - started
    try:
        assessment = task.oracle(inputs, observation, environment)
        if not isinstance(assessment, BenchmarkAssessment):
            raise TypeError("Oracle must return BenchmarkAssessment")
    except Exception as exc:
        assessment = BenchmarkAssessment("inconclusive", f"oracle_exception:{type(exc).__name__}")
    validation_seconds = monotonic() - started
    if assessment.failure_class is None and assessment.status != "success":
        assessment = BenchmarkAssessment(
            assessment.status, observation.failure_class or observation.termination_reason or "oracle_not_satisfied",
            assessment.criterion_coverage,
        )
    metrics = _metrics(observation, inputs.model.pricing)
    metrics["duration_seconds"] = execution_seconds
    metrics["time_to_validated_seconds"] = validation_seconds if assessment.status == "success" else None
    metrics["score_oracle_invocations"] = 1
    return BenchmarkTrial(
        task.task_id, strategy.strategy_id, inputs.model.model_id, task.environment_id, task.toolset_id,
        inputs.repetition, inputs.seed, inputs.budget, assessment, observation.declared_success, observation.lifecycle,
        observation.outcome, observation.termination_reason, metrics,
    )


def compare_paired(
    trials: Sequence[BenchmarkTrial], *, baseline: str, alternative: str, model_id: str, seed: int = 0,
    samples: int = 2_000, confidence_level: float = 0.95,
) -> PairedComparison:
    paired: dict[tuple[str, int, int], dict[str, bool]] = defaultdict(dict)
    for trial in trials:
        if trial.model_id == model_id and trial.strategy_id in {baseline, alternative}:
            paired[trial.task_id, trial.repetition, trial.seed][trial.strategy_id] = trial.assessment.status == "success"
    by_task: dict[str, list[int]] = defaultdict(list)
    for (task_id, _, _), pair in sorted(paired.items()):
        if baseline in pair and alternative in pair:
            by_task[task_id].append(int(pair[alternative]) - int(pair[baseline]))
    effects = [mean(deltas) for deltas in by_task.values()]
    bound = None
    if len(effects) > 1 and samples > 0:
        generator = random.Random(_trial_seed(seed, baseline + ":" + alternative, model_id, 0))
        simulated = sorted(mean(generator.choices(effects, k=len(effects))) for _ in range(samples))
        tail = (1.0 - confidence_level) / 2.0
        bound = (simulated[int(tail * (samples - 1))], simulated[int((1.0 - tail) * (samples - 1))])
    return PairedComparison(
        baseline, alternative, model_id, len(effects), sum(map(len, by_task.values())),
        mean(effects) if effects else None, bound, confidence_level,
    )


def _summarize_trials(strategy: str, model: str, trials: Sequence[BenchmarkTrial]) -> dict[str, Any]:
    outcomes = Counter(trial.assessment.status for trial in trials)
    successes = outcomes["success"]
    metric_keys = set().union(*(trial.metrics.keys() for trial in trials))
    measured = {key: [value for trial in trials if (value := trial.metrics.get(key)) is not None] for key in metric_keys}
    cost = measured.get("estimated_cost", [])
    reported_cost = measured.get("reported_cost", [])
    recovered = [trial for trial in trials if trial.metrics.get("recovery_attempted") is True]
    declared = [trial for trial in trials if trial.declared_success]
    false_successes = sum(trial.assessment.status in {"partial", "failed"} for trial in declared)
    return {
        "strategy_id": strategy, "model_id": model, "trials": len(trials),
        "validated_success_rate": successes / len(trials), "partial_rate": outcomes["partial"] / len(trials),
        "false_success_rate": false_successes / len(trials),
        "false_success_per_declaration": false_successes / len(declared) if declared else None,
        "inconclusive_success_declarations": sum(trial.assessment.status == "inconclusive" for trial in declared),
        "failure_classes": dict(Counter(trial.assessment.failure_class for trial in trials if trial.assessment.failure_class)),
        "recovery_rate": sum(trial.assessment.status == "success" for trial in recovered) / len(recovered) if recovered else None,
        "estimated_cost_per_validated_success": sum(cost) / successes if successes and len(cost) == len(trials) else None,
        "reported_cost_per_validated_success": (
            sum(reported_cost) / successes if successes and len(reported_cost) == len(trials) else None
        ),
        "metrics": {key: {"mean": mean(values) if values else None, "observed_trials": len(values)}
                    for key, values in measured.items()},
    }


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _integer(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


_ACTOR_PURPOSES = frozenset({
    "assistant_step", "conversation_direct", "conversation_tool_loop", "direct_assistant_step",
    "investigation_assistant_step", "structured_direct", "structured_tool_loop",
})
_SUPERVISION_MARKERS = ("plan", "reflection", "critique", "decision", "strategy")
_BUDGET_REASONS = frozenset({
    "budget_exhausted", "llm_budget_exhausted", "llm_context_exhausted", "deadline_exceeded",
    "max_iterations", "max_tool_calls", "max_model_invocations", "max_provider_requests",
})


def _metrics(observation: BenchmarkObservation, pricing: BenchmarkPricing | None) -> dict[str, int | float | bool | None]:
    data = observation.run_data
    usage = _mapping(data.get("usage"))
    metadata = _mapping(data.get("metadata"))
    history = data.get("llm_calls")
    history = history if isinstance(history, list) else []
    events = observation.events
    requested = [event.payload for event in events or () if event.kind == "model.requested"]
    terminal_calls = [event.payload for event in events or () if event.kind in {"model.completed", "model.failed"}]
    purposes = [_text(call.get("purpose")) or "" for call in (requested if events is not None else map(_mapping, history))]
    logical_calls = len(requested) if events is not None else _integer(usage.get("call_count"))
    physical_requests = _physical_requests(observation, terminal_calls)
    token_detail = [_mapping(call.get("usage")) for call in (terminal_calls if events is not None else map(_mapping, history))]
    inputs = _sum_field(token_detail, "input_tokens", logical_calls)
    outputs = _sum_field(token_detail, "output_tokens", logical_calls)
    cached = _sum_field(token_detail, "cached_input_tokens", logical_calls)
    reasoning = _sum_field(token_detail, "reasoning_output_tokens", logical_calls)
    tool_events = [event.payload for event in events or () if event.kind == "tool.started"]
    validations = [event for event in events or () if event.kind == "candidate.validated"]
    context = _mapping(metadata.get("llm_context_usage"))
    artifact_usage = _mapping(metadata.get("tool_artifact_usage"))
    recovery = any(event.kind == "run.resumed" or event.kind.startswith("recovery.") for event in events or ())
    recovery = recovery or bool(_integer(artifact_usage.get("recovery_attempts")))
    human = any(event.kind in {"run.pending", "run.input_requested", "tool.reconciled"} for event in events or ())
    termination = observation.termination_reason
    return {
        "logical_model_invocations": logical_calls,
        "physical_provider_requests": physical_requests,
        "actor_invocations": sum(call.get("category") == "actor" for call in requested)
        if events is not None else sum(purpose in _ACTOR_PURPOSES for purpose in purposes) if logical_calls is not None else None,
        "supervisory_invocations": (
            sum(call.get("category") == "supervisor" for call in requested) if events is not None
            else sum(any(marker in purpose for marker in _SUPERVISION_MARKERS) for purpose in purposes)
            if logical_calls is not None else None
        ),
        "validation_invocations": sum(event.payload.get("validator_invoked", event.payload.get("verdict") != "unavailable")
                                      for event in validations)
        if events is not None else None,
        "input_tokens": inputs, "output_tokens": outputs, "reasoning_tokens": reasoning, "cached_input_tokens": cached,
        "estimated_cost": pricing.estimate(inputs, outputs, cached) if pricing is not None else None,
        "reported_cost": _number(metadata.get("reported_cost")),
        "application_tool_calls": (sum(event.get("tool_kind") == "application" for event in tool_events)
                                   if events is not None else _integer(data.get("tool_calls_used"))),
        "internal_tool_calls": sum(event.get("tool_kind") == "runtime" for event in tool_events)
        if events is not None else None,
        "redundant_actions": _redundancy_count(events),
        "recovery_attempted": recovery if events is not None or artifact_usage else None,
        "context_messages_omitted": _integer(context.get("messages_removed")),
        "required_context_retention": None,
        "evidence_retrieval_calls": sum(event.get("tool_name") == "agent_core_read_evidence" for event in tool_events)
        if events is not None else None,
        "budget_exhausted": termination in _BUDGET_REASONS if termination is not None else None,
        "human_intervention_required": human or observation.lifecycle == "pending" or observation.outcome == "needs_input"
        if events is not None or observation.lifecycle is not None else None,
        **observation.telemetry,
    }


def _physical_requests(observation: BenchmarkObservation, calls: Sequence[Mapping[str, Any]]) -> int | None:
    if observation.events is None:
        return None
    budget = _mapping(_mapping(observation.run_data.get("metadata")).get("llm_budget_usage"))
    unknown = _integer(budget.get("calls_with_unknown_provider_requests"))
    if unknown:
        return None
    observed = sum(event.kind == "model.attempt_started" for event in observation.events)
    if observed or (unknown == 0 and "provider_requests_started" in budget):
        return observed
    if calls and all(call.get("error_kind") in {"configuration_error", "context_overflow", "budget_exhausted"} for call in calls):
        return 0
    return None


def _number(value: object) -> int | float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _sum_field(items: Sequence[Mapping[str, Any]], field: str, expected: int | None) -> int | None:
    if expected is None or len(items) != expected:
        return None
    values = [_integer(item.get(field)) for item in items]
    return sum(value for value in values if value is not None) if all(value is not None for value in values) else None


def _redundancy_count(events: Sequence[ExecutionEvent] | None) -> int | None:
    if events is None:
        return None
    observations = [event.payload for event in events
                    if event.kind == "evidence.recorded" and event.payload.get("kind") == "tool_observation"]
    keys = ["source", "arguments_sha256", "content_sha256", "scope_fingerprint", "environment_revision", "status"]
    signatures = [tuple(record.get(key) for key in keys) for record in observations]
    if not all(all(value is not None for value in signature) for signature in signatures):
        return None
    return len(signatures) - len(set(signatures))


StructuredSetup = Callable[[TrialInputs, Any], tuple[AgentRunService, StructuredTaskSpec, RunContext]]


def structured_benchmark_strategy(
    *, strategy_id: str, role: StrategyRole, repository_revision: str, setup: StructuredSetup,
    configuration: Mapping[str, Any] | None = None, natural_budget: Mapping[str, Any] | None = None,
) -> BenchmarkStrategy:
    """Use common tool dispatch and acceptance for minimal, deployed, or supervised arms.

    Setup binds the supplied model and effective budget into the service/spec. Give
    every arm the same allowed tools and shape constraints on comparable fixtures.
    An optional strategy may supply its configured service through the same setup.
    """
    def execute(inputs: TrialInputs, environment: Any) -> BenchmarkObservation:
        service, spec, context = setup(inputs, environment)
        if spec.objective != inputs.objective:
            raise ValueError("The structured benchmark spec must preserve the task objective")
        context = context.with_run_id(context.run_id or f"bench-{strategy_id}-{inputs.seed:x}")
        if role == "minimal":
            return _execute_minimal(service, replace(spec, investigation=False), context)
        if role != "optional":
            spec = replace(spec, investigation=role == "investigation")
        result = service.execute(spec=spec, context=context)
        return BenchmarkObservation.from_result(result, journal=service.journal, context=context)

    return BenchmarkStrategy(strategy_id, role, repository_revision, execute, configuration or {}, natural_budget)


def _execute_minimal(
    service: AgentRunService, spec: StructuredTaskSpec, context: RunContext,
) -> BenchmarkObservation:
    assert context.run_id is not None
    with execution_journal_scope(
        service.journal, namespace_id=context.namespace_id, run_id=context.run_id, evidence_policy=service.evidence_policy,
    ):
        record_execution_event("run.started", {"strategy": "minimal"})
        result = service.executor.run(
            spec=spec, context=ExecutionContext.from_run_context(context=context, settings=service.settings),
        )
        status = "pending" if result.pending else "completed" if result.ok else "failed"
        outcome = result.metadata.get("outcome")
        reason = result.metadata.get("termination_reason")
        record_execution_event("run.pending" if result.pending else "run.terminated", {
            "status": status, "outcome": outcome, "reason": reason,
        })
    return BenchmarkObservation.from_result(
        {**result.to_dict(), "status": status, "outcome": outcome, "termination_reason": reason},
        journal=service.journal, context=context,
    )


def legacy_benchmark_strategy(
    *, strategy_id: str, role: Literal["plain_structured", "investigation"], checkout: Path, python: Path,
    module: str, fixture_path: Path, request: Callable[[TrialInputs, Any], Mapping[str, Any]],
    timeout_seconds: float | None = None, natural_budget: Mapping[str, Any] | None = None,
) -> BenchmarkStrategy:
    """Run an integration's fixture driver in the exact, clean pre-refactor checkout."""
    checkout = checkout.resolve()
    python = python.resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=checkout, text=True)
    if revision != LEGACY_BASELINE_REVISION or changes.strip():
        raise ValueError(f"The legacy driver requires an unchanged checkout of {LEGACY_BASELINE_REVISION}")
    fixture_path = fixture_path.resolve()

    def execute(inputs: TrialInputs, environment: Any) -> BenchmarkObservation:
        payload = {
            "task_id": inputs.task_id, "objective": inputs.objective, "model": asdict(inputs.model),
            "budget": dict(inputs.budget), "seed": inputs.seed, "repetition": inputs.repetition,
            "investigation": role == "investigation", "fixture": dict(request(inputs, environment)),
        }
        result = subprocess.run(
            [str(python), "-m", module], cwd=checkout, text=True, encoding="utf-8", capture_output=True,
            input=json.dumps(payload, allow_nan=False), timeout=timeout_seconds, check=True,
            env={**os.environ, "PYTHONPATH": os.pathsep.join((str(checkout), str(fixture_path))), "PYTHONUTF8": "1"},
        )
        output = json.loads(result.stdout)
        if not isinstance(output, dict) or not isinstance(output.get("status"), str):
            raise ValueError("The legacy driver must return one serialized run result")
        return BenchmarkObservation.from_result(output)

    return BenchmarkStrategy(
        strategy_id, role, revision, execute,
        {"execution_surface": "legacy_subprocess", "fixture_module": module}, natural_budget,
    )
