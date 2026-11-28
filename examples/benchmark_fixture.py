"""Synthetic fixture usable from both the pinned predecessor and current runtime."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agent_core import AgentRunService, CoreSettings, JsonFileRunStore, RunContext, StructuredTaskSpec
from agent_core.llm.base import LLMCallOptions, LLMCompletionResult, LLMMessage, LLMToolCall, LLMToolDefinition
from agent_core.policy_engine import PolicyEngine
from agent_core.tool_registry import ToolRegistry
from agent_core.types import ToolResult


class MeasureTool:
    name = "measure"
    description = "Read the current synthetic measurement."

    def __init__(self, value: int) -> None:
        self.value = value

    def schema(self) -> LLMToolDefinition:
        return LLMToolDefinition(self.name, self.description, {"type": "object", "additionalProperties": False})

    def execute(self, arguments: dict[str, Any], context: object) -> ToolResult:
        return ToolResult(ok=True, content=str(self.value))


class ScriptedMeasurementProvider:
    """A scripted actor that obtains its value from the observed tool result."""

    def complete_with_tools(
        self, *, messages: list[LLMMessage], tools: list[LLMToolDefinition], model: str,
        temperature: float, options: LLMCallOptions | None = None,
    ) -> LLMCompletionResult:
        purpose = (options.metadata or {}).get("llm_call_purpose", "") if options else ""
        if purpose == "structured_investigation_plan":
            return LLMCompletionResult(content='{"plan":["Call measure, then report its result"]}')
        if purpose == "structured_investigation_reflection":
            return LLMCompletionResult(content='{"observation_summary":"Measurement read","should_continue":false}')
        if purpose == "structured_investigation_final_critique":
            return LLMCompletionResult(content='{"approved":true}')
        for message in reversed(messages):
            if message.role == "tool" and message.tool_call_id == "measurement":
                try:
                    envelope = json.loads(message.content)
                except json.JSONDecodeError:
                    envelope = None
                payload = envelope.get("content") if isinstance(envelope, dict) and envelope.get("kind") == "artifact_result" else None
                return LLMCompletionResult(content=payload if isinstance(payload, str) else message.content)
        return LLMCompletionResult(content="", tool_calls=[LLMToolCall("measurement", "measure", "{}")])


def setup_measurement(
    *, directory: Path, objective: str, value: int, model: str, budget: dict[str, Any],
    investigation: bool = False, **service_options: Any,
) -> tuple[AgentRunService, StructuredTaskSpec, RunContext]:
    registry = ToolRegistry()
    registry.register(MeasureTool(value))
    settings = CoreSettings(
        model=model, session_file=directory / "session.json", artifacts_directory=directory / "artifacts",
    )
    service = AgentRunService(
        settings=settings, provider=ScriptedMeasurementProvider(), tool_registry=registry, policy_engine=PolicyEngine(),
        run_store=JsonFileRunStore(directory / "runs"), **service_options,
    )
    spec = StructuredTaskSpec(
        task_id="measurement", system_prompt="Report a single integer equal to the measured value.", objective=objective,
        allowed_tools=["measure"], max_iterations=budget["iterations"], max_tool_calls=budget["tools"],
        investigation=investigation,
    )
    return service, spec, RunContext(namespace_id="synthetic-measurement")


def main() -> None:
    """JSON-in, JSON-out entrypoint for the historical-process bridge."""
    request = json.load(sys.stdin)
    with TemporaryDirectory(prefix="agent-core-legacy-fixture-") as directory:
        service, spec, context = setup_measurement(
            directory=Path(directory), objective=request["objective"], value=request["fixture"]["value"],
            model=request["model"]["version"], budget=request["budget"], investigation=request["investigation"],
        )
        print(json.dumps(service.execute(spec=spec, context=context).to_dict()))


if __name__ == "__main__":
    main()
