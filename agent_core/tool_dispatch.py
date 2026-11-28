"""Common parsing, authorization and dispatch for model-proposed tools."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from time import monotonic
from typing import Any

from jsonschema import Draft202012Validator

from agent_core.context_projection import LLMContextRequest, context_payloads_need_reader, context_requests_fit
from agent_core.evidence import EVIDENCE_TOOL_NAME, evidence_tool_specs, execute_evidence_tool
from agent_core.execution_context import ExecutionContext
from agent_core.execution_journal import record_execution_event
from agent_core.llm.base import LLMCallOptions, LLMMessage, LLMToolDefinition
from agent_core.llm_budget import remaining_provider_seconds
from agent_core.policy_engine import PolicyEngine
from agent_core.tool_artifacts import READ_ARTIFACT_TOOL_NAME, active_tool_artifact_runtime
from agent_core.tool_registry import ToolRegistry
from agent_core.types import ToolExecutionStatus, ToolResult


@dataclass(slots=True)
class DispatchedTool:
    arguments: dict[str, Any]
    status: ToolExecutionStatus
    result: ToolResult
    operation_id: str
    duration_seconds: float = 0.0
    executed: bool = False

    def diagnostics(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "operation_id": self.operation_id,
            "duration_seconds": self.duration_seconds,
            "executed": self.executed,
            "retryable": self.result.retryable,
            **({"error_code": self.result.error_code} if self.result.error_code else {}),
        }


def visible_tool_specs(
    registry: ToolRegistry, messages: list[LLMMessage], options: LLMCallOptions | None, *, purpose: str,
) -> list[LLMToolDefinition]:
    specs = registry.get_tool_specs()
    for reserved in (READ_ARTIFACT_TOOL_NAME, EVIDENCE_TOOL_NAME):
        if registry.get_tool(reserved) is not None:
            raise ValueError(f"Tool name is reserved by agent-core: {reserved}")
    artifacts = active_tool_artifact_runtime()
    if artifacts is not None and context_payloads_need_reader(
        LLMContextRequest(messages=messages, tools=specs, options=options, purpose=purpose),
    ):
        specs.extend(artifacts.tool_specs())
    evidence = evidence_tool_specs()
    if evidence and context_requests_fit(
        LLMContextRequest(messages=messages, tools=[*specs, *evidence], options=options, purpose=purpose),
    ):
        specs.extend(evidence)
    return specs


def dispatch_tool(
    *,
    registry: ToolRegistry,
    policy: PolicyEngine,
    context: ExecutionContext,
    name: str,
    call_id: str,
    arguments_json: str,
    content_fits: Callable[[str], bool] | None = None,
    ordinal: str = "",
    on_dispatch: Callable[[], None] | None = None,
) -> DispatchedTool:
    operation_id = tool_operation_id(context, name, call_id, ordinal)
    is_runtime = name in {READ_ARTIFACT_TOOL_NAME, EVIDENCE_TOOL_NAME}
    fields = {"tool_name": name, "tool_call_id": call_id, "operation_id": operation_id,
              "tool_kind": "runtime" if is_runtime else "application",
              "scope_fingerprint": context.scope_fingerprint(),
              "environment_revision": context.environment_revision()}
    record_execution_event("tool.proposed", fields, correlation_id=operation_id)
    arguments: dict[str, Any] = {}

    def fail(status: ToolExecutionStatus, code: str, message: str) -> DispatchedTool:
        failure = DispatchedTool(arguments, status, ToolResult(False, message, error_code=code), operation_id)
        record_execution_event("tool.completed", {**fields, **failure.diagnostics()}, correlation_id=operation_id)
        return failure

    try:
        decoded = json.loads(arguments_json or "{}", parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        return fail("invalid_arguments", "invalid_json", f"Invalid JSON arguments for tool {name}.")
    if not isinstance(decoded, dict):
        return fail("invalid_arguments", "arguments_not_object", f"Tool {name} requires a JSON object.")
    arguments = decoded

    if not is_runtime:
        tool = registry.get_tool(name)
        if tool is None:
            return fail("unknown_tool", "unknown_tool", f"Unknown tool: {name}")
        try:
            schema = tool.schema().parameters
            validator = Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
            errors = [f"{error.validator} at {error.json_path}" for error in islice(validator.iter_errors(arguments), 5)]
            if errors:
                return fail("invalid_arguments", "argument_schema", "Tool arguments failed validation: " + ", ".join(errors))
            auth = policy.authorize(name, arguments, context)
        except Exception as exc:
            return fail("execution_failed", "authorization_error", f"Tool preparation failed ({type(exc).__name__}).")
        record_execution_event("tool.authorized", {**fields, "allowed": auth.allowed}, correlation_id=operation_id)
        if not auth.allowed:
            return fail("policy_denied", "policy_denied", f"Tool denied by policy: {auth.reason}")

    remaining = remaining_provider_seconds()
    if remaining is not None and remaining <= 0:
        return fail("timeout", "deadline_exceeded", "Execution deadline expired before tool dispatch.")

    if on_dispatch is not None:
        on_dispatch()
    fields["arguments_sha256"] = hashlib.sha256(
        json.dumps(arguments, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
    started = monotonic()
    record_execution_event("tool.started", fields, correlation_id=operation_id)
    try:
        if name == READ_ARTIFACT_TOOL_NAME:
            artifacts = active_tool_artifact_runtime()
            result = (
                artifacts.execute(tool_name=name, arguments=arguments, context=context, content_fits=content_fits)
                if artifacts is not None else ToolResult(False, "Artifact reader is unavailable.")
            )
        elif name == EVIDENCE_TOOL_NAME:
            result = execute_evidence_tool(name, arguments) or ToolResult(False, "Evidence reader is unavailable.")
        else:
            result = registry.execute(name, arguments, context)
        if not isinstance(result, ToolResult):
            raise TypeError("Tool must return ToolResult")
        status: ToolExecutionStatus = "pending" if result.pending else "ok" if result.ok else result.failure_status
    except TimeoutError:
        status = "timeout"
        result = ToolResult(False, "Tool execution timed out.", error_code="tool_timeout")
    except Exception as exc:
        status = "execution_failed"
        result = ToolResult(False, f"Tool execution failed ({type(exc).__name__}).", error_code="dispatch_exception")
    dispatched = DispatchedTool(arguments, status, result, operation_id, monotonic() - started, True)
    record_execution_event(
        "tool.completed",
        {**fields, **dispatched.diagnostics(), "environment_revision": context.environment_revision(result.metadata)},
        correlation_id=operation_id,
    )
    return dispatched


def tool_operation_id(context: ExecutionContext, name: str, call_id: str, ordinal: str) -> str:
    return "operation-" + hashlib.sha256(
        json.dumps([context.namespace_id, context.run_id, name, call_id, ordinal]).encode()
    ).hexdigest()


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {value}")
