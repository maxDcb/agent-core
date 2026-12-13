from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Literal, TypeVar
from uuid import uuid4

from agent_core.context_planner import (
    LLMContextOverflowError,
    active_llm_context_planner,
    estimate_llm_input_tokens,
    objective_message_index,
)
from agent_core.context_projection import LLMContextRequest, prepare_llm_context
from agent_core.execution_journal import active_execution_journal, record_execution_event
from agent_core.llm.base import (
    LLMCallOptions,
    LLMCompletionResult,
    LLMMessage,
    LLMTokenUsage,
    capture_llm_calls,
    publish_llm_completion,
)
from agent_core.llm.errors import LLMProviderError
from agent_core.llm.provider_contracts import (
    ProviderContinuation,
    accepts_provider_continuation,
    get_provider_capabilities,
)
from agent_core.tool_artifacts import artifact_descriptor_from_message

LLMBudgetMode = Literal["observe", "enforce"]
LLMCallCategory = Literal["actor", "supervisor", "validation"]
MAX_REPLAY_MODEL_RESPONSE_BYTES = 32 * 1024
LLMBudgetDimension = Literal[
    "calls", "provider_requests", "input_tokens", "output_tokens", "total_tokens", "duration", "deadline"
]


def _optional_non_negative_int(value: object, *, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer or None")
    return value


def _optional_positive_float(value: object, *, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field_name} must be a positive number or None")
    return float(value)


@dataclass(frozen=True, slots=True)
class LLMBudget:
    """Run-level limits shared by every LLM call made inside one execution."""

    max_calls: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    max_duration_seconds: float | None = None
    mode: LLMBudgetMode = "enforce"
    max_provider_requests: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_calls", _optional_non_negative_int(self.max_calls, field_name="max_calls"))
        object.__setattr__(
            self,
            "max_provider_requests",
            _optional_non_negative_int(self.max_provider_requests, field_name="max_provider_requests"),
        )
        object.__setattr__(
            self,
            "max_input_tokens",
            _optional_non_negative_int(self.max_input_tokens, field_name="max_input_tokens"),
        )
        object.__setattr__(
            self,
            "max_output_tokens",
            _optional_non_negative_int(self.max_output_tokens, field_name="max_output_tokens"),
        )
        object.__setattr__(
            self,
            "max_total_tokens",
            _optional_non_negative_int(self.max_total_tokens, field_name="max_total_tokens"),
        )
        object.__setattr__(
            self,
            "max_duration_seconds",
            _optional_positive_float(self.max_duration_seconds, field_name="max_duration_seconds"),
        )
        if self.mode not in {"observe", "enforce"}:
            raise ValueError(f"Unsupported LLM budget mode: {self.mode}")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "max_calls": self.max_calls,
            "max_input_tokens": self.max_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "max_total_tokens": self.max_total_tokens,
            "max_duration_seconds": self.max_duration_seconds,
            "mode": self.mode,
        }
        if self.max_provider_requests is not None:
            payload["max_provider_requests"] = self.max_provider_requests
        return payload

    @classmethod
    def from_any(cls, payload: object) -> LLMBudget | None:
        if payload is None:
            return None
        if isinstance(payload, LLMBudget):
            return payload
        if not isinstance(payload, dict):
            raise ValueError("LLM budget must be an LLMBudget, dictionary, or None")
        return cls(
            max_calls=payload.get("max_calls"),
            max_provider_requests=payload.get("max_provider_requests"),
            max_input_tokens=payload.get("max_input_tokens"),
            max_output_tokens=payload.get("max_output_tokens"),
            max_total_tokens=payload.get("max_total_tokens"),
            max_duration_seconds=payload.get("max_duration_seconds"),
            mode=payload.get("mode", "enforce"),
        )


@dataclass(slots=True)
class LLMBudgetUsage:
    calls_started: int = 0
    calls_completed: int = 0
    calls_failed: int = 0
    calls_rejected: int = 0
    calls_with_token_usage: int = 0
    accounted_input_tokens: int = 0
    accounted_output_tokens: int = 0
    reported_input_tokens: int = 0
    reported_output_tokens: int = 0
    duration_seconds: float = 0.0
    exhausted_dimension: LLMBudgetDimension | None = None
    observed_violations: list[LLMBudgetDimension] = field(default_factory=list)
    calls_by_purpose: dict[str, int] = field(default_factory=dict)
    rejected_calls_by_purpose: dict[str, int] = field(default_factory=dict)
    calls_by_category: dict[str, int] = field(default_factory=dict)
    provider_requests_started: int = 0
    provider_requests_completed: int = 0
    provider_requests_failed: int = 0
    provider_requests_rejected: int = 0
    calls_with_unknown_provider_requests: int = 0
    provider_requests_by_purpose: dict[str, int] = field(default_factory=dict)
    reported_reasoning_tokens: int | None = None
    reported_cached_input_tokens: int | None = None
    reported_cache_creation_input_tokens: int | None = None
    calls_with_retries: int = 0

    @property
    def accounted_total_tokens(self) -> int:
        return self.accounted_input_tokens + self.accounted_output_tokens

    @property
    def token_usage_complete(self) -> bool:
        return (
            self.calls_started == self.calls_completed == self.calls_with_token_usage
            and self.calls_failed == self.calls_with_retries == self.provider_requests_failed == 0
            and self.provider_requests_started <= self.calls_started
        )

    @property
    def provider_request_accounting_complete(self) -> bool:
        return (
            self.calls_with_unknown_provider_requests == 0
            and self.provider_requests_started == self.provider_requests_completed + self.provider_requests_failed
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls_started": self.calls_started,
            "calls_completed": self.calls_completed,
            "calls_failed": self.calls_failed,
            "calls_rejected": self.calls_rejected,
            "calls_with_token_usage": self.calls_with_token_usage,
            "calls_with_retries": self.calls_with_retries,
            "token_usage_complete": self.token_usage_complete,
            "accounted_input_tokens": self.accounted_input_tokens,
            "accounted_output_tokens": self.accounted_output_tokens,
            "accounted_total_tokens": self.accounted_total_tokens,
            "reported_input_tokens": self.reported_input_tokens,
            "reported_output_tokens": self.reported_output_tokens,
            "duration_seconds": self.duration_seconds,
            "exhausted_dimension": self.exhausted_dimension,
            "observed_violations": list(self.observed_violations),
            "calls_by_purpose": dict(self.calls_by_purpose),
            "rejected_calls_by_purpose": dict(self.rejected_calls_by_purpose),
            "calls_by_category": dict(self.calls_by_category),
            "provider_requests_started": self.provider_requests_started,
            "provider_requests_completed": self.provider_requests_completed,
            "provider_requests_failed": self.provider_requests_failed,
            "provider_requests_rejected": self.provider_requests_rejected,
            "provider_request_accounting_complete": self.provider_request_accounting_complete,
            "provider_token_usage_complete": (
                self.provider_request_accounting_complete
                and self.token_usage_complete
                and self.provider_requests_failed == 0
                and self.provider_requests_completed == self.calls_with_token_usage
            ),
            "calls_with_unknown_provider_requests": self.calls_with_unknown_provider_requests,
            "provider_requests_by_purpose": dict(self.provider_requests_by_purpose),
            "reported_reasoning_tokens": self.reported_reasoning_tokens,
            "reported_cached_input_tokens": self.reported_cached_input_tokens,
            "reported_cache_creation_input_tokens": self.reported_cache_creation_input_tokens,
        }

    @classmethod
    def from_any(cls, payload: object) -> LLMBudgetUsage:
        if isinstance(payload, LLMBudgetUsage):
            return replace(
                payload,
                observed_violations=list(payload.observed_violations),
                calls_by_purpose=dict(payload.calls_by_purpose),
                rejected_calls_by_purpose=dict(payload.rejected_calls_by_purpose),
                calls_by_category=dict(payload.calls_by_category),
                provider_requests_by_purpose=dict(payload.provider_requests_by_purpose),
            )
        if not isinstance(payload, dict):
            return cls()

        def optional_count(key: str) -> int | None:
            value = payload.get(key)
            return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

        def non_negative_int(key: str) -> int:
            return optional_count(key) or 0

        raw_duration = payload.get("duration_seconds")
        raw_exhausted = payload.get("exhausted_dimension")
        raw_violations = payload.get("observed_violations")
        raw_calls_by_purpose = payload.get("calls_by_purpose")
        raw_rejected_by_purpose = payload.get("rejected_calls_by_purpose")
        valid_dimensions = {"calls", "provider_requests", "input_tokens", "output_tokens", "total_tokens", "duration", "deadline"}

        def purpose_counts(value: object) -> dict[str, int]:
            if not isinstance(value, dict):
                return {}
            return {
                str(key): count
                for key, count in value.items()
                if isinstance(count, int) and not isinstance(count, bool) and count >= 0
            }

        return cls(
            calls_started=non_negative_int("calls_started"),
            calls_completed=non_negative_int("calls_completed"),
            calls_failed=non_negative_int("calls_failed"),
            calls_rejected=non_negative_int("calls_rejected"),
            calls_with_token_usage=non_negative_int("calls_with_token_usage"),
            calls_with_retries=non_negative_int("calls_with_retries"),
            accounted_input_tokens=non_negative_int("accounted_input_tokens"),
            accounted_output_tokens=non_negative_int("accounted_output_tokens"),
            reported_input_tokens=non_negative_int("reported_input_tokens"),
            reported_output_tokens=non_negative_int("reported_output_tokens"),
            duration_seconds=float(raw_duration) if isinstance(raw_duration, (int, float)) and raw_duration >= 0 else 0.0,
            exhausted_dimension=raw_exhausted if raw_exhausted in valid_dimensions else None,
            observed_violations=[item for item in raw_violations if item in valid_dimensions]
            if isinstance(raw_violations, list)
            else [],
            calls_by_purpose=purpose_counts(raw_calls_by_purpose),
            rejected_calls_by_purpose=purpose_counts(raw_rejected_by_purpose),
            calls_by_category=purpose_counts(payload.get("calls_by_category")),
            provider_requests_started=non_negative_int("provider_requests_started"),
            provider_requests_completed=non_negative_int("provider_requests_completed"),
            provider_requests_failed=non_negative_int("provider_requests_failed"),
            provider_requests_rejected=non_negative_int("provider_requests_rejected"),
            calls_with_unknown_provider_requests=(
                non_negative_int("calls_with_unknown_provider_requests")
                if "calls_with_unknown_provider_requests" in payload else non_negative_int("calls_started")
            ),
            provider_requests_by_purpose=purpose_counts(payload.get("provider_requests_by_purpose")),
            reported_reasoning_tokens=optional_count("reported_reasoning_tokens"),
            reported_cached_input_tokens=optional_count("reported_cached_input_tokens"),
            reported_cache_creation_input_tokens=optional_count("reported_cache_creation_input_tokens"),
        )


class LLMBudgetExceededError(LLMProviderError):
    def __init__(
        self,
        *,
        dimension: LLMBudgetDimension,
        detail: str,
        budget_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.dimension = dimension
        self.budget_metadata = dict(budget_metadata or {})
        super().__init__(
            kind="budget_exhausted",
            user_message=f"The run stopped because its LLM {dimension.replace('_', ' ')} budget was exhausted.",
            detail=detail,
            stop_reason="timeout" if dimension == "deadline" else "unknown",
        )


@dataclass(slots=True)
class _CallReservation:
    purpose: str
    estimated_input_tokens: int
    reserved_output_tokens: int
    started_at: float


class LLMBudgetController:
    """Account for and optionally enforce one budget across nested LLM calls."""

    def __init__(self, budget: LLMBudget, *, usage: LLMBudgetUsage | dict[str, Any] | None = None) -> None:
        self.budget = budget
        self.usage = LLMBudgetUsage.from_any(usage)

    def prepare_call(
        self,
        *,
        purpose: str,
        estimated_input_tokens: int,
        options: LLMCallOptions | None,
        category: LLMCallCategory = "actor",
    ) -> tuple[_CallReservation, LLMCallOptions | None]:
        purpose = purpose.strip() or "unspecified"
        estimated_input_tokens = max(1, estimated_input_tokens)
        self._check_limit(
            dimension="duration",
            proposed=self.usage.duration_seconds,
            maximum=self.budget.max_duration_seconds,
            purpose=purpose,
        )
        self._check_limit(
            dimension="calls",
            proposed=self.usage.calls_started + 1,
            maximum=self.budget.max_calls,
            purpose=purpose,
        )
        self._check_limit(
            dimension="input_tokens",
            proposed=self.usage.accounted_input_tokens + estimated_input_tokens,
            maximum=self.budget.max_input_tokens,
            purpose=purpose,
        )
        self._check_limit(
            dimension="total_tokens",
            proposed=self.usage.accounted_total_tokens + estimated_input_tokens,
            maximum=self.budget.max_total_tokens,
            purpose=purpose,
        )

        effective_options = replace(options) if options is not None else LLMCallOptions()
        output_caps = [cap for cap in [effective_options.max_output_tokens] if cap is not None]
        if self.budget.max_output_tokens is not None:
            output_caps.append(max(0, self.budget.max_output_tokens - self.usage.accounted_output_tokens))
        if self.budget.max_total_tokens is not None:
            output_caps.append(
                max(
                    0,
                    self.budget.max_total_tokens
                    - self.usage.accounted_total_tokens
                    - estimated_input_tokens,
                )
            )

        reserved_output_tokens = min(output_caps) if output_caps else 0
        if output_caps:
            self._check_limit(
                dimension="output_tokens",
                proposed=1,
                maximum=reserved_output_tokens,
                purpose=purpose,
            )
            if self.budget.mode == "enforce":
                effective_options.max_output_tokens = reserved_output_tokens

        self.usage.calls_started += 1
        self.usage.calls_by_purpose[purpose] = self.usage.calls_by_purpose.get(purpose, 0) + 1
        self.usage.calls_by_category[category] = self.usage.calls_by_category.get(category, 0) + 1
        self.usage.accounted_input_tokens += estimated_input_tokens
        self.usage.accounted_output_tokens += reserved_output_tokens
        return (
            _CallReservation(
                purpose=purpose,
                estimated_input_tokens=estimated_input_tokens,
                reserved_output_tokens=reserved_output_tokens,
                started_at=time.monotonic(),
            ),
            effective_options if options is not None or output_caps else None,
        )

    def complete_call(self, reservation: _CallReservation, usage: LLMTokenUsage | None) -> None:
        self.usage.calls_completed += 1
        self.usage.duration_seconds += max(0.0, time.monotonic() - reservation.started_at)
        if usage is not None:
            self.usage.calls_with_token_usage += 1
            self.usage.reported_input_tokens += usage.input_tokens
            self.usage.reported_output_tokens += usage.output_tokens
            if usage.reasoning_output_tokens is not None:
                self.usage.reported_reasoning_tokens = (
                    self.usage.reported_reasoning_tokens or 0
                ) + usage.reasoning_output_tokens
            if usage.cached_input_tokens is not None:
                self.usage.reported_cached_input_tokens = (
                    self.usage.reported_cached_input_tokens or 0
                ) + usage.cached_input_tokens
            if usage.cache_creation_input_tokens is not None:
                self.usage.reported_cache_creation_input_tokens = (
                    self.usage.reported_cache_creation_input_tokens or 0
                ) + usage.cache_creation_input_tokens
            self.usage.accounted_input_tokens += usage.input_tokens - reservation.estimated_input_tokens
            self.usage.accounted_output_tokens += usage.output_tokens - reservation.reserved_output_tokens
        self._observe_current_usage()

    def fail_call(self, reservation: _CallReservation) -> None:
        self.usage.calls_failed += 1
        self.usage.duration_seconds += max(0.0, time.monotonic() - reservation.started_at)
        self._observe_current_usage()

    def to_metadata(self) -> dict[str, Any]:
        return {
            "llm_budget": self.budget.to_dict(),
            "llm_budget_usage": self.usage.to_dict(),
        }

    def check_provider_request_limit(self) -> None:
        maximum = self.budget.max_provider_requests
        proposed = self.usage.provider_requests_started + 1
        if maximum is None or proposed <= maximum:
            return
        self._record_violation("provider_requests")
        if self.budget.mode == "enforce":
            self.usage.provider_requests_rejected += 1
            self.usage.exhausted_dimension = "provider_requests"
            raise LLMBudgetExceededError(
                dimension="provider_requests",
                detail=f"Physical provider request limit reached: proposed={proposed}, maximum={maximum}",
                budget_metadata=self.to_metadata(),
            )

    def start_provider_request(self, *, purpose: str, retry: _CallReservation | None = None) -> None:
        self.check_provider_request_limit()
        if retry is not None:
            # The previous transport attempt can have consumed tokens even when
            # no usage was reported. Carry its reservation into the next attempt.
            next_input = self.usage.accounted_input_tokens + retry.estimated_input_tokens
            next_output = self.usage.accounted_output_tokens + retry.reserved_output_tokens
            self._check_limit(
                dimension="input_tokens", proposed=next_input, maximum=self.budget.max_input_tokens,
                purpose=purpose, provider_request=True,
            )
            self._check_limit(
                dimension="output_tokens", proposed=next_output, maximum=self.budget.max_output_tokens,
                purpose=purpose, provider_request=True,
            )
            self._check_limit(
                dimension="total_tokens", proposed=next_input + next_output, maximum=self.budget.max_total_tokens,
                purpose=purpose, provider_request=True,
            )
            self.usage.accounted_input_tokens = next_input
            self.usage.accounted_output_tokens = next_output
        self.usage.provider_requests_started += 1
        counts = self.usage.provider_requests_by_purpose
        counts[purpose] = counts.get(purpose, 0) + 1

    def _check_limit(
        self,
        *,
        dimension: LLMBudgetDimension,
        proposed: int | float,
        maximum: int | float | None,
        purpose: str,
        provider_request: bool = False,
    ) -> None:
        if maximum is None or proposed <= maximum:
            return
        self._record_violation(dimension)
        if self.budget.mode == "enforce":
            if provider_request:
                self.usage.provider_requests_rejected += 1
            else:
                self.usage.calls_rejected += 1
                self.usage.rejected_calls_by_purpose[purpose] = (
                    self.usage.rejected_calls_by_purpose.get(purpose, 0) + 1
                )
            self.usage.exhausted_dimension = dimension
            raise LLMBudgetExceededError(
                dimension=dimension,
                detail=f"LLM budget exhausted for {dimension}: proposed={proposed}, maximum={maximum}",
                budget_metadata=self.to_metadata(),
            )

    def _observe_current_usage(self) -> None:
        limits: tuple[tuple[LLMBudgetDimension, int | float, int | float | None], ...] = (
            ("calls", self.usage.calls_started, self.budget.max_calls),
            ("provider_requests", self.usage.provider_requests_started, self.budget.max_provider_requests),
            ("input_tokens", self.usage.accounted_input_tokens, self.budget.max_input_tokens),
            ("output_tokens", self.usage.accounted_output_tokens, self.budget.max_output_tokens),
            ("total_tokens", self.usage.accounted_total_tokens, self.budget.max_total_tokens),
            ("duration", self.usage.duration_seconds, self.budget.max_duration_seconds),
        )
        for dimension, consumed, maximum in limits:
            if maximum is not None and consumed > maximum:
                self._record_violation(dimension)
                if self.usage.exhausted_dimension is None:
                    self.usage.exhausted_dimension = dimension

    def _record_violation(self, dimension: LLMBudgetDimension) -> None:
        if dimension not in self.usage.observed_violations:
            self.usage.observed_violations.append(dimension)


_ACTIVE_LLM_BUDGET: ContextVar[LLMBudgetController | None] = ContextVar("active_llm_budget", default=None)
_PROVIDER_DEADLINE: ContextVar[float | None] = ContextVar("provider_deadline", default=None)
_MODEL_CONTINUATIONS: ContextVar[dict[tuple[int, str], ProviderContinuation] | None] = ContextVar(
    "model_continuations", default=None,
)


@contextmanager
def model_continuation_scope() -> Iterator[None]:
    """Retain only compatible actor handles within this execution attempt."""
    token = _MODEL_CONTINUATIONS.set({})
    try:
        yield
    finally:
        _MODEL_CONTINUATIONS.reset(token)


@dataclass(slots=True)
class _LogicalCall:
    call_id: str
    purpose: str
    on_reserved: Callable[[], None] | None
    category: LLMCallCategory
    request_count: int = 0
    reservation: _CallReservation | None = None


_ACTIVE_LOGICAL_CALL: ContextVar[_LogicalCall | None] = ContextVar("active_logical_call", default=None)


@contextmanager
def llm_budget_scope(controller: LLMBudgetController | None) -> Iterator[LLMBudgetController | None]:
    token = _ACTIVE_LLM_BUDGET.set(controller)
    try:
        yield controller
    finally:
        _ACTIVE_LLM_BUDGET.reset(token)


def active_llm_budget_controller() -> LLMBudgetController | None:
    return _ACTIVE_LLM_BUDGET.get()


def can_spend_call(*, reserve: int = 0, input_tokens: int = 1) -> bool:
    """Check optional work without creating a failed reservation or spending the last call."""
    controller = active_llm_budget_controller()
    if controller is None or controller.budget.mode != "enforce":
        return True
    usage, budget = controller.usage, controller.budget
    return not usage.exhausted_dimension and all(
        limit is None or used < limit
        for used, limit in (
            (usage.calls_started + reserve, budget.max_calls),
            (usage.provider_requests_started + reserve, budget.max_provider_requests),
            (usage.accounted_input_tokens + input_tokens - 1 + reserve, budget.max_input_tokens),
            (usage.accounted_output_tokens + reserve, budget.max_output_tokens),
            (usage.accounted_total_tokens + input_tokens + 2 * reserve, budget.max_total_tokens),
            (usage.duration_seconds, budget.max_duration_seconds),
        )
    )


@contextmanager
def provider_deadline_scope(deadline_monotonic: float | None) -> Iterator[None]:
    current = _PROVIDER_DEADLINE.get()
    if deadline_monotonic is None:
        deadline_monotonic = current
    elif current is not None:
        deadline_monotonic = min(deadline_monotonic, current)
    token = _PROVIDER_DEADLINE.set(deadline_monotonic)
    try:
        yield
    finally:
        _PROVIDER_DEADLINE.reset(token)


def remaining_provider_seconds() -> float | None:
    deadline = _PROVIDER_DEADLINE.get()
    return max(0.0, deadline - time.monotonic()) if deadline is not None else None


def check_provider_deadline(*, minimum_seconds: float = 0.0) -> None:
    remaining = remaining_provider_seconds()
    if remaining is None or remaining > minimum_seconds:
        return
    controller = active_llm_budget_controller()
    if controller is not None:
        controller._record_violation("deadline")
        controller.usage.exhausted_dimension = "deadline"
    raise LLMBudgetExceededError(
        dimension="deadline",
        detail="The run deadline does not permit another operation.",
        budget_metadata=controller.to_metadata() if controller is not None else None,
    )


@contextmanager
def provider_request_attempt(
    *,
    provider: str,
    model: str | None,
    request_parameters: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Admit one transport request and count its outcome, including failed retries."""

    check_provider_deadline()
    controller = active_llm_budget_controller()
    logical_call = _ACTIVE_LOGICAL_CALL.get()
    call_id = logical_call.call_id if logical_call is not None else None
    purpose = logical_call.purpose if logical_call is not None else "unspecified"
    if controller is not None:
        retry = logical_call.reservation if logical_call is not None and logical_call.request_count else None
        controller.start_provider_request(purpose=purpose, retry=retry)
    if logical_call is not None:
        logical_call.request_count += 1
        if logical_call.on_reserved is not None:
            logical_call.on_reserved()
    attempt = {
        "provider": provider,
        "model": model,
        "purpose": purpose,
        "category": logical_call.category if logical_call is not None else None,
        "physical_attempt": logical_call.request_count if logical_call is not None else None,
    }
    if call_id is not None:
        record_execution_event(
            "model.attempt_started",
            {**attempt, "effective_parameters": request_parameters or {}},
            correlation_id=call_id,
        )
    started_at = time.monotonic()
    try:
        yield
    except Exception as exc:
        if controller is not None:
            controller.usage.provider_requests_failed += 1
        if call_id is not None:
            record_execution_event(
                "model.attempt_failed",
                {
                    **attempt,
                    "error_type": type(exc).__name__,
                    "status_code": getattr(exc, "status_code", None),
                    "duration_seconds": time.monotonic() - started_at,
                },
                correlation_id=call_id,
            )
        raise
    else:
        if controller is not None:
            controller.usage.provider_requests_completed += 1
        if call_id is not None:
            record_execution_event(
                "model.attempt_completed",
                {**attempt, "duration_seconds": time.monotonic() - started_at},
                correlation_id=call_id,
            )


def schedule_provider_retry(*, reason: str, delay_seconds: float = 0.0) -> None:
    check_provider_deadline(minimum_seconds=delay_seconds)
    controller = active_llm_budget_controller()
    if controller is not None:
        controller.check_provider_request_limit()
    logical_call = _ACTIVE_LOGICAL_CALL.get()
    if logical_call is not None:
        record_execution_event(
            "model.retry_scheduled",
            {"reason": reason, "delay_seconds": delay_seconds},
            correlation_id=logical_call.call_id,
        )


def _message_fingerprint(message: LLMMessage) -> str:
    payload = {**message.to_history_dict(), "semantic_role": message.semantic_role}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _record_context_projection(
    request: LLMContextRequest,
    *,
    call_id: str,
    projected: list[LLMMessage] | None,
    effective_options: LLMCallOptions | None,
) -> None:
    if active_execution_journal() is None:
        return
    planner = active_llm_context_planner()
    plan = planner.usage.last_plan if planner is not None else None
    source_hashes = [_message_fingerprint(message) for message in request.messages]
    selected_hashes = [_message_fingerprint(message) for message in projected] if projected is not None else None
    objective_index = objective_message_index(request.messages)
    objective_hash = source_hashes[objective_index] if objective_index >= 0 else None
    artifact_ids = list(dict.fromkeys(
        descriptor.artifact_id for message in projected or ()
        if (descriptor := artifact_descriptor_from_message(message)) is not None
    ))
    record_execution_event(
        "context.projected",
        {
            "status": "ready" if projected is not None else "context_exhaustion",
            "purpose": request.purpose,
            "context_window_tokens": planner.policy.max_context_tokens if planner is not None else None,
            "planner_mode": planner.policy.mode if planner is not None else None,
            "planner_summary": plan,
            "source_estimated_input_tokens": estimate_llm_input_tokens(
                messages=request.messages, tools=request.tools, options=request.options,
            ),
            "selected_estimated_input_tokens": (
                estimate_llm_input_tokens(messages=projected, tools=request.tools, options=effective_options)
                if projected is not None else None
            ),
            "source_message_hashes": source_hashes,
            "selected_message_hashes": selected_hashes,
            "omitted_source_message_hashes": (
                list((Counter(source_hashes) - Counter(selected_hashes)).elements())
                if selected_hashes is not None else None
            ),
            "introduced_message_hashes": (
                list((Counter(selected_hashes) - Counter(source_hashes)).elements())
                if selected_hashes is not None else None
            ),
            "selected_artifact_ids": artifact_ids,
            "objective_hash": objective_hash,
            "objective_semantic_role": (
                request.messages[objective_index].semantic_role if objective_index >= 0 else None
            ),
            "objective_retained": (
                objective_hash in selected_hashes if selected_hashes is not None and objective_hash is not None else None
            ),
        },
        correlation_id=call_id,
    )


def _recordable_model_response(
    completion: LLMCompletionResult | None,
    legacy_content: object,
) -> dict[str, Any]:
    scope = active_execution_journal()
    if scope is None or scope.evidence_policy is None or not scope.evidence_policy.retain_model_responses:
        return {}
    if completion is None and not isinstance(legacy_content, str):
        return {"replay_response_unavailable": "unsupported_completion_type"}
    payload: dict[str, Any] = {
        "content": completion.content if completion is not None else legacy_content,
        "tool_calls": [call.to_history_dict() for call in completion.tool_calls] if completion is not None else [],
    }
    size = len(json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8"))
    if size > MAX_REPLAY_MODEL_RESPONSE_BYTES:
        return {"replay_response_unavailable": "size_limit", "replay_response_bytes": size}
    return {"replay_response": payload, "replay_response_bytes": size}


T = TypeVar("T")


def run_budgeted_llm_call(
    *,
    messages: list[LLMMessage],
    tools: object = None,
    purpose: str,
    options: LLMCallOptions | None,
    invoke: Callable[[list[LLMMessage], LLMCallOptions | None], T],
    on_reserved: Callable[[], None] | None = None,
    provider: object | None = None,
    model: str | None = None,
    category: LLMCallCategory = "actor",
) -> T:
    controller = active_llm_budget_controller()
    logical_call = _LogicalCall(f"llm-{uuid4().hex}", purpose, on_reserved, category)
    journal_call_id = logical_call.call_id if active_execution_journal() is not None else None
    record_execution_event(
        "model.requested",
        {
            "purpose": purpose,
            "category": category,
            "model": model,
            "message_count": len(messages),
            "requested_max_output_tokens": options.max_output_tokens if options is not None else None,
            "requested_reasoning_effort": options.reasoning_effort if options is not None else None,
        },
        correlation_id=logical_call.call_id,
    )
    reservation: _CallReservation | None = None
    continuations = _MODEL_CONTINUATIONS.get() if category == "actor" else None
    continuation_key = (id(provider), model or "")
    token = _ACTIVE_LOGICAL_CALL.set(logical_call)
    try:
        check_provider_deadline()
        capabilities = get_provider_capabilities(provider, model=model)
        instrumented = capabilities.physical_request_admission == "supported"
        if controller is not None and controller.budget.max_provider_requests is not None:
            controller.check_provider_request_limit()
            if controller.budget.mode == "enforce" and not instrumented:
                raise LLMProviderError(
                    kind="configuration_error",
                    user_message="This provider cannot enforce a physical request limit.",
                    detail="Physical request admission is unavailable for the configured provider.",
                )
        continuation = options.continuation if options is not None else None
        if continuation is None and continuations is not None:
            continuation = continuations.get(continuation_key)
        if continuation is not None:
            compatible = accepts_provider_continuation(provider, model=model, continuation=continuation)
            options = replace(options or LLMCallOptions(), continuation=continuation if compatible else None)
        context_planner = active_llm_context_planner()
        context_request = LLMContextRequest(messages=messages, tools=tools, purpose=purpose, options=options)
        try:
            projected, effective_options = prepare_llm_context(context_request)
        except LLMContextOverflowError:
            _record_context_projection(
                context_request, call_id=logical_call.call_id, projected=None, effective_options=None,
            )
            raise
        _record_context_projection(
            context_request, call_id=logical_call.call_id,
            projected=projected, effective_options=effective_options,
        )
        if controller is not None:
            reservation, effective_options = controller.prepare_call(
                purpose=purpose,
                estimated_input_tokens=estimate_llm_input_tokens(
                    messages=projected, tools=tools, options=effective_options,
                ),
                options=effective_options,
                category=category,
            )
            logical_call.reservation = reservation
        if on_reserved is not None and (controller is not None or context_planner is not None):
            on_reserved()
        started = time.monotonic()
        try:
            # Providers may publish internally or only return a value. The runtime
            # owns one record per admitted invocation, including legacy text calls.
            with capture_llm_calls() as publications:
                result = invoke(projected, effective_options)
        except Exception as error:
            publish_llm_completion(LLMCompletionResult(
                content="", model=model, duration_seconds=time.monotonic() - started,
                provider_attempts=max(1, logical_call.request_count),
                stop_reason=error.stop_reason if isinstance(error, LLMProviderError) else "unknown",
            ), purpose=purpose, journal_call_id=journal_call_id, failed=True)
            raise
        finally:
            if controller is not None and not instrumented and logical_call.request_count == 0:
                controller.usage.calls_with_unknown_provider_requests += 1
    except Exception as exc:
        if controller is not None and reservation is not None:
            if logical_call.request_count > 1:
                controller.usage.calls_with_retries += 1
            controller.fail_call(reservation)
        record_execution_event(
            "model.failed",
            {
                "purpose": purpose,
                "category": category,
                "error_type": type(exc).__name__,
                "error_kind": exc.kind if isinstance(exc, LLMProviderError) else None,
                "stop_reason": exc.stop_reason if isinstance(exc, LLMProviderError) else None,
                "physical_requests_observed": logical_call.request_count,
            },
            correlation_id=logical_call.call_id,
        )
        raise
    finally:
        _ACTIVE_LOGICAL_CALL.reset(token)
    completion = result if isinstance(result, LLMCompletionResult) else None
    reported = publications[-1] if publications else None
    captured = completion or LLMCompletionResult(
        content="", model=model, usage=reported.usage if reported else None,
        provider=reported.provider if reported else None,
        provider_attempts=reported.provider_attempts if reported else 1,
        provider_request_id=reported.provider_request_id if reported else None,
        model_backend=reported.model_backend if reported else None,
        request_parameters=reported.request_parameters if reported else {},
        stop_reason=reported.stop_reason if reported else "unknown",
        provider_stop_reason=reported.provider_stop_reason if reported else None,
    )
    captured = replace(
        captured, model=captured.model or model,
        usage=captured.usage or (reported.usage if reported else None),
        provider_attempts=max(
            captured.provider_attempts, logical_call.request_count, reported.provider_attempts if reported else 1,
        ),
        duration_seconds=captured.duration_seconds if captured.duration_seconds is not None else time.monotonic() - started,
    )
    publish_llm_completion(captured, purpose=purpose, journal_call_id=journal_call_id)
    if continuations is not None:
        returned = completion.continuation if completion is not None else None
        if returned is not None and accepts_provider_continuation(provider, model=model, continuation=returned):
            continuations[continuation_key] = returned
        else:
            continuations.pop(continuation_key, None)
    usage = captured.usage
    if controller is not None and reservation is not None:
        if captured.provider_attempts > 1:
            controller.usage.calls_with_retries += 1
        controller.complete_call(reservation, usage)
    record_execution_event(
        "model.completed",
        {
            "purpose": purpose,
            "category": category,
            "stop_reason": captured.stop_reason,
            "provider": captured.provider,
            "model": captured.model,
            "provider_stop_reason": captured.provider_stop_reason,
            "provider_request_id": captured.provider_request_id,
            "physical_requests_observed": logical_call.request_count,
            "usage": usage.to_dict() if usage is not None else None,
            "request_parameters": captured.request_parameters,
            **_recordable_model_response(completion, result),
        },
        correlation_id=logical_call.call_id,
    )
    return result
