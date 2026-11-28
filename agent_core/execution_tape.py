"""Offline model responses and artifact handles from a recorded run."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast, get_args

from agent_core.execution_journal import ExecutionJournal, replay_execution
from agent_core.llm.base import (
    LLMCallOptions,
    LLMCompletionResult,
    LLMMessage,
    LLMTokenUsage,
    LLMToolCall,
    LLMToolDefinition,
)
from agent_core.llm.provider_contracts import ProviderCapabilities, stored_stop_reason
from agent_core.tool_artifacts import ArtifactStore
from agent_core.types import ToolFailureStatus, ToolResult


class ReplayUnavailableError(RuntimeError):
    """The recorded run lacks a result needed for an offline rerun."""


@dataclass(frozen=True, slots=True)
class RecordedModelCall:
    call_id: str
    purpose: str | None
    completion: LLMCompletionResult | None
    unavailable_reason: str | None = None


@dataclass(frozen=True, slots=True)
class RecordedToolObservation:
    operation_id: str
    tool_call_id: str | None
    tool_name: str
    status: str
    artifact_id: str | None
    content_sha256: str | None
    error_code: str | None = None
    retryable: bool = False


@dataclass(frozen=True, slots=True)
class ExecutionTape:
    namespace_id: str
    run_id: str
    model_calls: tuple[RecordedModelCall, ...]
    tool_observations: tuple[RecordedToolObservation, ...]

    def model_provider(self) -> RecordedModelProvider:
        return RecordedModelProvider(self.model_calls)

    def read_tool_result(self, *, operation_id: str, artifact_store: ArtifactStore) -> ToolResult:
        observation = next((item for item in self.tool_observations if item.operation_id == operation_id), None)
        if observation is None or observation.artifact_id is None or observation.status == "pending":
            raise ReplayUnavailableError(f"No recorded terminal artifact for tool operation {operation_id}.")
        try:
            content = artifact_store.read_all_text(namespace_id=self.namespace_id, artifact_id=observation.artifact_id)
        except (OSError, ValueError, LookupError) as exc:
            raise ReplayUnavailableError(f"Recorded tool artifact is unavailable for {operation_id}.") from exc
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if observation.content_sha256 is not None and observation.content_sha256 != digest:
            raise ReplayUnavailableError(f"Recorded tool artifact hash differs for {operation_id}.")
        failure_status = (
            cast(ToolFailureStatus, observation.status)
            if observation.status in get_args(ToolFailureStatus) else "tool_error"
        )
        return ToolResult(
            ok=observation.status == "ok",
            content=content,
            failure_status=failure_status,
            error_code=observation.error_code,
            retryable=observation.retryable,
        )


class RecordedModelProvider:
    """Consume visible completions in recorded order with no network fallback."""

    def __init__(self, calls: tuple[RecordedModelCall, ...]) -> None:
        self._calls = calls
        self._index = 0

    def describe_capabilities(self, *, model: str | None = None) -> ProviderCapabilities:
        return ProviderCapabilities(native_continuation="unsupported", physical_request_admission="supported")

    def complete_text(
        self, *, messages: list[LLMMessage], model: str, temperature: float, options: LLMCallOptions | None = None,
    ) -> LLMCompletionResult:
        if self._index >= len(self._calls):
            raise ReplayUnavailableError("The recorded model response sequence is exhausted.")
        call = self._calls[self._index]
        if call.completion is None:
            raise ReplayUnavailableError(f"Model response {call.call_id} is unavailable ({call.unavailable_reason}).")
        self._index += 1
        return deepcopy(call.completion)

    def complete_with_tools(
        self, *, messages: list[LLMMessage], tools: list[LLMToolDefinition], model: str,
        temperature: float, options: LLMCallOptions | None = None,
    ) -> LLMCompletionResult:
        return self.complete_text(messages=messages, model=model, temperature=temperature, options=options)


def load_execution_tape(journal: ExecutionJournal, *, namespace_id: str, run_id: str) -> ExecutionTape:
    replay = replay_execution(journal, namespace_id=namespace_id, run_id=run_id)
    calls = tuple(_recorded_model_call(call_id, entry) for call_id, entry in replay.models.items())
    observations = []
    for entry in replay.evidence.values():
        if entry.get("kind") != "tool_observation":
            continue
        operation_id = entry.get("source_id")
        if not isinstance(operation_id, str):
            continue
        diagnostics = replay.tools.get(operation_id, {})
        observations.append(RecordedToolObservation(
            operation_id=operation_id,
            tool_call_id=entry.get("tool_call_id"),
            tool_name=str(entry.get("source", "")),
            status=str(entry.get("status", "unknown")),
            artifact_id=entry.get("artifact_id"),
            content_sha256=entry.get("content_sha256"),
            error_code=diagnostics.get("error_code"),
            retryable=diagnostics.get("retryable") is True,
        ))
    return ExecutionTape(namespace_id, run_id, calls, tuple(observations))


def _recorded_model_call(call_id: str, entry: dict[str, Any]) -> RecordedModelCall:
    purpose = entry.get("purpose")
    if entry.get("event_kind") != "model.completed":
        return RecordedModelCall(call_id, purpose, None, "no_successful_completion")
    raw = entry.get("replay_response")
    if not isinstance(raw, dict):
        reason = entry.get("replay_response_unavailable") or "retention_disabled"
        return RecordedModelCall(call_id, purpose, None, str(reason))
    content = raw.get("content")
    tool_calls = raw.get("tool_calls")
    if not isinstance(content, str) or not isinstance(tool_calls, list):
        return RecordedModelCall(call_id, purpose, None, "invalid_recorded_response")
    calls = [
        call for item in tool_calls
        if isinstance(item, dict) and (call := LLMToolCall.from_history_dict(item)) is not None
    ]
    if len(calls) != len(tool_calls):
        return RecordedModelCall(call_id, purpose, None, "invalid_recorded_tool_call")
    completion = LLMCompletionResult(
        content=content,
        tool_calls=calls,
        usage=LLMTokenUsage.from_dict(entry.get("usage")),
        provider=entry.get("provider"),
        model=entry.get("model"),
        provider_request_id=entry.get("provider_request_id"),
        stop_reason=stored_stop_reason(entry.get("stop_reason")),
        provider_stop_reason=entry.get("provider_stop_reason"),
    )
    return RecordedModelCall(call_id, purpose, completion)
