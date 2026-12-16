"""Stable public API for the autonomous agent-core run engine.

Extension contracts live in :mod:`agent_core.spi`. Optional conversation
adapters live in :mod:`agent_core.conversation`, and telemetry helpers live in
:mod:`agent_core.observability`. All other modules are implementation details.
"""

from agent_core.acceptance import AcceptancePolicy, AcceptanceResult, Candidate, TaskOutcome
from agent_core.context_planner import (
    LLMContextOverflowError,
    LLMContextPlan,
    LLMContextPolicy,
    LLMContextUsage,
)
from agent_core.execution_context import ExecutionContext
from agent_core.llm_budget import LLMBudget, LLMBudgetExceededError, LLMBudgetUsage
from agent_core.memory.facts import MemoryUpdate
from agent_core.output_contracts import (
    JSON_SCHEMA_DRAFT,
    FinalOutputMode,
    StructuredOutputContract,
    StructuredOutputValidationError,
    StructuredOutputValidationIssue,
)
from agent_core.run_context import ExecutionScope, RunContext
from agent_core.run_models import (
    AgentRunAttempt,
    AgentRunError,
    AgentRunResult,
    AgentRunState,
    RunCheckpoint,
    RunStatus,
    RunStrategy,
)
from agent_core.run_options import AgentRunMode, RunOptions
from agent_core.run_service import AgentRunService
from agent_core.run_store import JsonFileRunStore, RunExecutionBusyError, RunStore
from agent_core.settings import CoreSettings
from agent_core.structured_investigation import StructuredInvestigationRunner
from agent_core.structured_tasks import StructuredTaskResult, StructuredTaskRunner, StructuredTaskSpec
from agent_core.tool_artifacts import (
    ArtifactChunk,
    ArtifactResultEnvelope,
    ArtifactStore,
    JsonFileArtifactStore,
    ToolArtifactDescriptor,
    ToolArtifactPolicy,
    ToolArtifactUsage,
)

__version__ = "0.10.1"

__all__ = [
    "AcceptancePolicy",
    "AcceptanceResult",
    "AgentRunError",
    "AgentRunAttempt",
    "AgentRunMode",
    "AgentRunResult",
    "AgentRunService",
    "AgentRunState",
    "ArtifactChunk",
    "ArtifactResultEnvelope",
    "ArtifactStore",
    "Candidate",
    "CoreSettings",
    "ExecutionContext",
    "ExecutionScope",
    "FinalOutputMode",
    "JSON_SCHEMA_DRAFT",
    "LLMContextOverflowError",
    "LLMContextPlan",
    "LLMContextPolicy",
    "LLMContextUsage",
    "LLMBudget",
    "LLMBudgetExceededError",
    "LLMBudgetUsage",
    "JsonFileRunStore",
    "JsonFileArtifactStore",
    "MemoryUpdate",
    "RunContext",
    "RunCheckpoint",
    "RunExecutionBusyError",
    "RunOptions",
    "RunStatus",
    "RunStore",
    "RunStrategy",
    "StructuredOutputContract",
    "StructuredOutputValidationError",
    "StructuredOutputValidationIssue",
    "StructuredTaskResult",
    "StructuredTaskRunner",
    "StructuredInvestigationRunner",
    "StructuredTaskSpec",
    "TaskOutcome",
    "ToolArtifactDescriptor",
    "ToolArtifactPolicy",
    "ToolArtifactUsage",
    "__version__",
]
