from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from agent_core.llm.provider_contracts import LLMStopReason

ProviderErrorKind = Literal[
    "budget_exhausted",
    "configuration_error",
    "context_overflow",
    "request_error",
    "response_error",
    "rate_limit_error",
    "unexpected_error",
]


@dataclass(slots=True)
class LLMProviderError(Exception):
    kind: ProviderErrorKind
    user_message: str
    detail: str = ""
    stop_reason: LLMStopReason = "unknown"

    def __post_init__(self) -> None:
        if self.kind == "context_overflow" and self.stop_reason == "unknown":
            self.stop_reason = "context_exhaustion"

    def __str__(self) -> str:
        return self.detail or self.user_message

    @property
    def termination_reason(self) -> str:
        if self.kind == "budget_exhausted":
            return "deadline_exceeded" if getattr(self, "dimension", None) == "deadline" else "budget_exhausted"
        if self.stop_reason == "timeout":
            return "provider_timeout"
        if self.stop_reason == "context_exhaustion":
            return "context_capacity_exceeded"
        return self.stop_reason if self.stop_reason != "unknown" else "provider_failure"
