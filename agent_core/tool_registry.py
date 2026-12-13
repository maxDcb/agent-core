from __future__ import annotations

from dataclasses import replace
from typing import Any

from agent_core.execution_context import ExecutionContext
from agent_core.llm.base import LLMToolDefinition
from agent_core.logging_utils import get_logger
from agent_core.tools import BaseTool
from agent_core.types import ToolResult

logger = get_logger(__name__)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._independent_reads: set[str] = set()
        logger.debug("Initialized empty tool registry")

    def register(self, tool: BaseTool, *, independent_read: bool = False) -> None:
        """Opt in only for side-effect-free reads that support independent requests."""
        if not isinstance(independent_read, bool):
            raise TypeError("independent_read must be boolean")
        self._tools[tool.name] = tool
        self._independent_reads.discard(tool.name)
        if independent_read:
            self._independent_reads.add(tool.name)
        logger.info("Registered tool", extra={"tool_name": tool.name})

    def is_independent_read(self, name: str) -> bool:
        return name in self._independent_reads

    def get_tool_specs(self) -> list[LLMToolDefinition]:
        specs = []
        for tool in self._tools.values():
            spec = tool.schema()
            if self.is_independent_read(tool.name):
                spec = replace(spec, description=(
                    spec.description + " Group independent reads with known arguments into one assistant turn. "
                    "Wait for results before requesting dependent reads."
                ))
            specs.append(spec)
        logger.trace("Built tool schemas", extra={"tool_count": len(specs)})
        return specs

    def execute(self, tool_name: str, arguments: dict[str, Any], context: ExecutionContext) -> ToolResult:
        tool = self._tools.get(tool_name)
        if tool is None:
            logger.error("Attempted to execute unknown tool", extra={"tool_name": tool_name})
            return ToolResult(ok=False, content=f"Unknown tool: {tool_name}")
        logger.debug("Executing registry dispatch", extra={"tool_name": tool_name})
        return tool.execute(arguments, context)

    def get_tool(self, tool_name: str) -> BaseTool | None:
        return self._tools.get(tool_name)

    def build_subset(self, tool_names: list[str]) -> ToolRegistry:
        subset = ToolRegistry()
        for tool_name in tool_names:
            tool = self.get_tool(tool_name)
            if tool is None:
                raise KeyError(f"Unknown tool: {tool_name}")
            subset.register(tool, independent_read=self.is_independent_read(tool_name))
        return subset

    def list_tool_names(self) -> list[str]:
        return sorted(self._tools.keys())
