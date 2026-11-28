"""Candidate identity and application-owned semantic verification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, Literal, TypeAlias

from agent_core.execution_journal import record_execution_event
from agent_core.llm.base import LLMMessage
from agent_core.llm_budget import active_llm_budget_controller, remaining_provider_seconds
from agent_core.output_contracts import StructuredOutputContract
from agent_core.run_context import RunContext

TaskOutcome: TypeAlias = Literal[
    "verified_success", "unverified_result", "partial_result", "failed", "inconclusive", "needs_input"
]
AcceptanceVerdict: TypeAlias = Literal["accepted", "rejected", "inconclusive", "unavailable", "error"]
ValidationStrength: TypeAlias = Literal["deterministic", "external", "model"]


@dataclass(frozen=True, slots=True)
class Candidate:
    candidate_id: str
    content: str
    output: dict[str, Any] | None
    objective: str
    context: RunContext
    contract: StructuredOutputContract | None
    evidence_ids: tuple[str, ...] = ()
    execution_state: Mapping[str, Any] = field(default_factory=dict)
    deadline_remaining_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class AcceptanceResult:
    verdict: AcceptanceVerdict
    diagnostics: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AcceptancePolicy:
    validate: Callable[[Candidate], AcceptanceResult]
    strength: ValidationStrength = "deterministic"
    max_repairs: int = 1

    def __post_init__(self) -> None:
        if not callable(self.validate):
            raise TypeError("validate must be callable")
        if self.strength not in ("deterministic", "external", "model"):
            raise ValueError("Unknown validation strength")
        if isinstance(self.max_repairs, bool) or not isinstance(self.max_repairs, int) or self.max_repairs < 0:
            raise ValueError("max_repairs must be a nonnegative integer")


def evaluate_candidate(
    *,
    policy: AcceptancePolicy | None,
    objective: str,
    content: str,
    output: dict[str, Any] | None,
    context: RunContext,
    contract: StructuredOutputContract | None = None,
    evidence_ids: tuple[str, ...] = (),
    execution_state: Mapping[str, Any] | None = None,
    candidate_complete: bool = True,
    partial: bool = False,
    schema_issues: tuple[str, ...] = (),
) -> dict[str, Any]:
    digest = hashlib.sha256(content.encode()).hexdigest()
    identity = json.dumps(
        [context.namespace_id, context.run_id, objective, digest, evidence_ids],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    candidate_id = "candidate-" + hashlib.sha256(identity.encode()).hexdigest()
    record_execution_event(
        "candidate.submitted",
        {"candidate_id": candidate_id, "content_sha256": digest, "evidence_ids": list(evidence_ids)},
        correlation_id=candidate_id,
    )

    strength: ValidationStrength = policy.strength if policy is not None else "deterministic"
    validator_duration: float | None = None
    capacity = acceptance_capacity_reason()
    if capacity is not None:
        decision = AcceptanceResult("unavailable", ("The run has no remaining validation capacity.",))
    elif schema_issues:
        decision = AcceptanceResult("rejected", schema_issues)
    elif not candidate_complete:
        decision = AcceptanceResult("unavailable", ("The candidate did not complete.",))
    elif policy is None:
        decision = AcceptanceResult("unavailable")
    else:
        candidate = Candidate(
            candidate_id=candidate_id,
            content=content,
            output=deepcopy(output),
            objective=objective,
            context=deepcopy(context),
            contract=deepcopy(contract),
            evidence_ids=evidence_ids,
            execution_state=deepcopy(dict(execution_state or {})),
            deadline_remaining_seconds=remaining_provider_seconds(),
        )
        started = monotonic()
        try:
            decision = policy.validate(candidate)
            if not isinstance(decision, AcceptanceResult) or decision.verdict not in {
                "accepted", "rejected", "inconclusive", "unavailable", "error"
            }:
                raise TypeError("Validator must return a supported AcceptanceResult")
        except Exception as exc:
            decision = AcceptanceResult("error", (f"Validator raised {type(exc).__name__}.",))
        validator_duration = monotonic() - started
        capacity = acceptance_capacity_reason()
        if capacity is not None:
            decision = AcceptanceResult("unavailable", ("Validation completed after its execution allowance.",))

    if decision.verdict == "accepted" and strength != "model":
        outcome: TaskOutcome = "verified_success"
    elif capacity is not None or partial or (decision.verdict == "rejected" and not schema_issues):
        outcome = "partial_result"
    elif decision.verdict in {"inconclusive", "error"}:
        outcome = "inconclusive"
    elif not candidate_complete or schema_issues:
        outcome = "failed"
    else:
        outcome = "unverified_result"
    diagnostics = [str(item)[:1000] for item in decision.diagnostics[:10]]
    references = list(dict.fromkeys([*evidence_ids, *decision.evidence_ids]))
    record = {
        "candidate_id": candidate_id,
        "content_sha256": digest,
        "output_sha256": candidate_output_digest(output),
        "verdict": decision.verdict,
        "strength": strength,
        "evidence_ids": references,
        "validator_invoked": validator_duration is not None,
        "duration_seconds": validator_duration,
    }
    record_execution_event("candidate.validated", record, correlation_id=candidate_id)
    return {
        "outcome": outcome,
        "candidate_id": candidate_id,
        "acceptance": {**record, "diagnostics": diagnostics},
        **({"termination_reason": capacity} if capacity is not None else {}),
    }


def candidate_output_digest(output: dict[str, Any] | None) -> str:
    return hashlib.sha256(json.dumps(output, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def acceptance_capacity_reason() -> str | None:
    if remaining_provider_seconds() == 0:
        return "deadline_exceeded"
    controller = active_llm_budget_controller()
    if controller is not None and controller.budget.mode == "enforce" and controller.usage.exhausted_dimension:
        return "budget_exhausted"
    return None


def repair_feedback(metadata: Mapping[str, Any]) -> LLMMessage:
    acceptance = metadata["acceptance"]
    content = json.dumps(
        {"candidate_id": acceptance["candidate_id"], "diagnostics": acceptance["diagnostics"]},
        ensure_ascii=False,
    )
    return LLMMessage(
        role="user",
        content=f"Continue the original task and submit a revised result. Validation rejected the candidate. {content}",
        metadata={"acceptance_feedback": True},
        semantic_role="runtime_guidance",
    )
