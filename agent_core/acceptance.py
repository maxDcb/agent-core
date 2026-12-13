"""Candidate identity and application-owned semantic verification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from time import monotonic
from typing import Any, Literal, TypeAlias

from agent_core.evidence import EvidenceRecord, active_evidence_records
from agent_core.execution_journal import record_execution_event
from agent_core.llm.base import LLMMessage
from agent_core.llm_budget import active_llm_budget_controller, remaining_provider_seconds
from agent_core.memory.facts import MemoryUpdate, normalize_updates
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
    observations: tuple[EvidenceRecord, ...] = ()

    def has_observation(
        self, tool: str, *, arguments: Mapping[str, Any] | None = None,
        content: str | None = None, environment_revision: str | None = None,
    ) -> bool:
        """Match a successful tool observation without retaining raw arguments or contents."""
        args_digest = candidate_output_digest(dict(arguments)) if arguments is not None else None
        digest = hashlib.sha256(content.encode()).hexdigest() if content is not None else None
        return any(
            item.source == tool and item.status == "ok" and item.kind == "tool_observation"
            and (args_digest is None or item.arguments_sha256 == args_digest)
            and (digest is None or item.content_sha256 == digest)
            and (environment_revision is None or item.environment_revision == environment_revision)
            for item in self.observations
        )


@dataclass(frozen=True, slots=True)
class AcceptanceResult:
    verdict: AcceptanceVerdict
    diagnostics: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    memory_updates: tuple[MemoryUpdate, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "memory_updates", normalize_updates(self.memory_updates))


@dataclass(frozen=True, slots=True)
class AcceptancePolicy:
    validate: Callable[[Candidate], AcceptanceResult]
    strength: ValidationStrength = "deterministic"
    max_repairs: int = 1
    required_tools: tuple[str, ...] = ()
    version: str | None = None

    def __post_init__(self) -> None:
        if not callable(self.validate):
            raise TypeError("validate must be callable")
        if self.strength not in ("deterministic", "external", "model"):
            raise ValueError("Unknown validation strength")
        if isinstance(self.max_repairs, bool) or not isinstance(self.max_repairs, int) or self.max_repairs < 0:
            raise ValueError("max_repairs must be a nonnegative integer")
        if not isinstance(self.required_tools, tuple) or any(
            not isinstance(tool, str) or not tool.strip() for tool in self.required_tools
        ):
            raise ValueError("required_tools must be a tuple of tool names")
        if self.version is not None and (not isinstance(self.version, str) or not self.version.strip()):
            raise ValueError("version must be a nonempty string")

    def fingerprint(self) -> str:
        """Version the application callback explicitly. Never infer semantics from function names."""
        return candidate_output_digest({
            "version": self.version, "strength": self.strength, "max_repairs": self.max_repairs,
            "required_tools": sorted(set(self.required_tools)),
        })


def evaluate_candidate(
    *,
    policy: AcceptancePolicy | None,
    objective: str,
    content: str,
    output: dict[str, Any] | None,
    context: RunContext,
    contract: StructuredOutputContract | None = None,
    execution_state: Mapping[str, Any] | None = None,
    candidate_complete: bool = True,
    partial: bool = False,
    schema_issues: tuple[str, ...] = (),
    local_observations: tuple[EvidenceRecord, ...] = (),
) -> dict[str, Any]:
    records = local_observations or active_evidence_records()
    observations = tuple(item for item in records if item.kind == "tool_observation")
    successful = tuple(item for item in observations if item.status == "ok")
    evidence_ids = tuple(item.evidence_id for item in successful)
    missing = sorted(set(policy.required_tools if policy else ()) - {item.source for item in successful})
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
    elif missing:
        decision = AcceptanceResult("rejected", tuple(f"Missing successful observation from {tool}." for tool in missing))
    else:
        candidate = Candidate(
            candidate_id=candidate_id,
            content=content,
            output=deepcopy(output),
            objective=objective,
            context=deepcopy(context),
            contract=deepcopy(contract),
            evidence_ids=evidence_ids,
            observations=observations,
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
            if not all(isinstance(item, str) for item in (*decision.evidence_ids, *decision.diagnostics)):
                raise TypeError("Validator references and diagnostics must be strings")
            if decision.verdict == "accepted" and not set(decision.evidence_ids).issubset(evidence_ids):
                decision = AcceptanceResult("inconclusive", ("Validator cited unavailable or unsuccessful evidence.",))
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
        "policy_version": policy.version if policy else None,
        "missing_tools": missing,
        "evidence_ids": references,
        **({"evidence_revisions": {
            item.evidence_id: item.environment_revision for item in successful if item.environment_revision
        }} if any(item.environment_revision for item in successful) else {}),
        "validator_invoked": validator_duration is not None,
        "duration_seconds": validator_duration,
    }
    record_execution_event("candidate.validated", record, correlation_id=candidate_id)
    return {
        "outcome": outcome,
        "candidate_id": candidate_id,
        "acceptance": {**record, "diagnostics": diagnostics},
        **({"memory_updates": [asdict(item) for item in decision.memory_updates]}
           if outcome == "verified_success" and decision.memory_updates else {}),
        **({"termination_reason": capacity} if capacity is not None else {}),
    }


def candidate_output_digest(output: dict[str, Any] | None) -> str:
    return hashlib.sha256(json.dumps(output, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def verified_candidate(metadata: Mapping[str, Any], content: str, output: dict[str, Any] | None) -> bool:
    acceptance = metadata.get("acceptance")
    return (
        metadata.get("outcome") == "verified_success"
        and isinstance(acceptance, dict) and acceptance.get("verdict") == "accepted"
        and acceptance.get("strength") in {"deterministic", "external"}
        and acceptance.get("validator_invoked") is True
        and isinstance(metadata.get("candidate_id"), str)
        and acceptance.get("candidate_id") == metadata["candidate_id"]
        and acceptance.get("content_sha256") == hashlib.sha256(content.encode()).hexdigest()
        and acceptance.get("output_sha256") == candidate_output_digest(output)
    )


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
