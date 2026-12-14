from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast, runtime_checkable

CapabilityStatus = Literal["supported", "unsupported", "unknown"]
OutputTokenSemantics = Literal["generated", "visible_and_reasoning", "model_dependent", "unknown"]
LLMStopReason = Literal[
    "natural_completion",
    "tool_request",
    "output_truncation",
    "refusal",
    "timeout",
    "transport_failure",
    "context_exhaustion",
    "continuation_required",
    "unknown",
]


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """A model-scoped description of behavior exposed through an adapter."""

    context_window_tokens: int | None = None
    token_accounting: CapabilityStatus = "unknown"
    native_tool_calling: CapabilityStatus = "unknown"
    multiple_tool_calls: CapabilityStatus = "unknown"
    structured_outputs: CapabilityStatus = "unknown"
    reasoning_effort: CapabilityStatus = "unknown"
    reasoning_token_budget: CapabilityStatus = "unknown"
    output_token_semantics: OutputTokenSemantics = "unknown"
    native_continuation: CapabilityStatus = "unknown"
    provider_stop_reasons: CapabilityStatus = "unknown"
    usage_reporting: CapabilityStatus = "unknown"
    cache_reporting: CapabilityStatus = "unknown"
    request_cancellation: CapabilityStatus = "unknown"
    per_request_timeout: CapabilityStatus = "unknown"
    physical_request_admission: CapabilityStatus = "unknown"
    constraints: tuple[str, ...] = ()
    model_profile: str | None = None
    thinking_mode: CapabilityStatus = "unknown"
    supported_reasoning_efforts: tuple[str, ...] = ()


@runtime_checkable
class CapabilityAwareProvider(Protocol):
    def describe_capabilities(self, *, model: str | None = None) -> ProviderCapabilities: ...


@dataclass(frozen=True, slots=True)
class ProviderContinuation:
    """Opaque state retained by a compatible adapter outside canonical messages."""

    adapter_id: str
    model: str
    opaque_state: object = field(repr=False, compare=False)


@runtime_checkable
class ContinuationCapableProvider(Protocol):
    def accepts_continuation(self, *, model: str, continuation: ProviderContinuation) -> bool: ...


def get_provider_capabilities(provider: object | None, *, model: str | None = None) -> ProviderCapabilities:
    if isinstance(provider, CapabilityAwareProvider):
        return provider.describe_capabilities(model=model)
    return ProviderCapabilities()


def accepts_provider_continuation(
    provider: object | None,
    *,
    model: str | None,
    continuation: ProviderContinuation,
) -> bool:
    return (
        model is not None
        and model == continuation.model
        and isinstance(provider, ContinuationCapableProvider)
        and get_provider_capabilities(provider, model=model).native_continuation == "supported"
        and provider.accepts_continuation(model=model, continuation=continuation)
    )


def normalize_provider_stop_reason(
    reason: object,
    *,
    has_tool_calls: bool = False,
    refused: bool = False,
) -> LLMStopReason:
    if refused or reason in ("content_filter", "refusal"):
        return "refusal"
    if reason in ("length", "max_tokens"):
        return "output_truncation"
    if reason in ("model_context_window_exceeded", "context_length_exceeded"):
        return "context_exhaustion"
    if reason == "pause_turn":
        return "continuation_required"
    if has_tool_calls or reason in ("tool_calls", "function_call", "tool_use"):
        return "tool_request"
    if reason in ("stop", "end_turn", "stop_sequence"):
        return "natural_completion"
    return "unknown"


def stored_stop_reason(value: object) -> LLMStopReason:
    for reason in (
        "natural_completion",
        "tool_request",
        "output_truncation",
        "refusal",
        "timeout",
        "transport_failure",
        "context_exhaustion",
        "continuation_required",
    ):
        if value == reason:
            return cast(LLMStopReason, reason)
    return "unknown"


def provider_rejection_reason(exc: BaseException) -> LLMStopReason:
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else {}
    error = error if isinstance(error, dict) else {}
    code = getattr(exc, "code", None) or error.get("code")
    if code in ("context_length_exceeded", "context_window_exceeded", "model_context_window_exceeded"):
        return "context_exhaustion"
    if code in ("content_filter", "content_policy_violation"):
        return "refusal"
    message = error.get("message", "")
    if isinstance(message, str) and message.lower().startswith("prompt is too long:"):
        return "context_exhaustion"
    return "unknown"


def request_parameter_snapshot(request: dict[str, Any]) -> dict[str, Any]:
    """Return scalar settings without request messages, headers, or schemas."""

    fields = (
        "model", "temperature", "max_tokens", "max_completion_tokens", "max_output_tokens", "reasoning_effort",
        "reasoning_summary", "reasoning_token_budget", "parallel_tool_calls", "timeout",
    )
    snapshot = {
        key: value for key in fields
        if isinstance((value := request.get(key)), (str, int, float, bool))
    }
    response_format = request.get("response_format")
    native_output = request.get("output_config")
    if isinstance(native_output, dict):
        response_format = native_output.get("format")
    if isinstance(response_format, dict) and isinstance(response_format.get("type"), str):
        snapshot["response_format"] = response_format["type"]
    return snapshot


@dataclass(slots=True)
class RequestParameterAudit:
    requested: dict[str, Any]
    adaptations: tuple[str, ...] = ()
    effective: dict[str, Any] = field(default_factory=dict)

    def record_effective(self, request: dict[str, Any]) -> None:
        self.effective = request_parameter_snapshot(request)

    def to_dict(self, *, reported_model: object = None) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "effective": self.effective,
            "reported_model": reported_model if isinstance(reported_model, str) else None,
            "adaptations": list(self.adaptations),
            "changed_parameters": sorted(
                key for key in self.requested.keys() | self.effective.keys()
                if self.requested.get(key) != self.effective.get(key)
            ),
        }
