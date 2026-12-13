from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from inspect import Parameter, signature
from time import monotonic, time
from typing import Any
from uuid import uuid4

from agent_core.acceptance import AcceptancePolicy, evaluate_candidate, repair_feedback
from agent_core.agent_graph.direct import build_direct_turn_kernel
from agent_core.context_planner import (
    LLMContextPlanner,
    LLMContextPolicy,
    LLMContextUsage,
    active_llm_context_planner,
    llm_context_scope,
)
from agent_core.context_projection import LLMContextRequest, context_requests_fit
from agent_core.conversation_state import (
    build_conversation_state_view,
    build_turn_memory_context_view,
)
from agent_core.domain_hooks import DomainHooks
from agent_core.evidence import (
    EVIDENCE_TOOL_NAME,
    EvidencePolicy,
    record_tool_evidence,
)
from agent_core.execution_context import (
    ExecutionContext,
    effective_allowed_http_hosts,
    effective_allowed_http_methods,
    effective_allowed_read_roots,
)
from agent_core.execution_journal import (
    ExecutionJournal,
    SqliteExecutionJournal,
    execution_journal_scope,
    record_execution_event,
)
from agent_core.investigation_controller import InvestigationController, with_investigation_guidance
from agent_core.investigation_models import StepReflection
from agent_core.investigation_prompts import DEFAULT_INVESTIGATION_PROMPTS, InvestigationPromptSet
from agent_core.investigation_state import InvestigationState
from agent_core.llm.base import BaseLLMProvider, LLMCallOptions, LLMCompletionResult, LLMMessage
from agent_core.llm.errors import LLMProviderError
from agent_core.llm_budget import (
    LLMBudget,
    LLMBudgetController,
    LLMBudgetExceededError,
    LLMBudgetUsage,
    active_llm_budget_controller,
    check_provider_deadline,
    llm_budget_scope,
    model_continuation_scope,
    provider_deadline_scope,
    run_budgeted_llm_call,
)
from agent_core.logging_utils import get_logger, safe_preview
from agent_core.memory.committer import TurnMemoryCommitter, TurnMemorySynthesisInput
from agent_core.memory.context_block import estimate_token_count
from agent_core.memory.deferred import DeferredMemory
from agent_core.memory.derivation import (
    derive_final_response_memory,
    derive_reflection_memory,
    derive_tool_exchange_memory,
)
from agent_core.memory.facts import (
    memory_answer,
    same_context,
    synthesis_route,
    turn_metadata,
    turn_revision,
    usable_outcome,
)
from agent_core.memory.journal import TurnMemory, build_fallback_turn_memory
from agent_core.memory.thread_state import (
    ThreadState,
    create_conversation_turn_block,
    create_tool_exchange_block,
)
from agent_core.output_contracts import StructuredOutputContract
from agent_core.policy_engine import PolicyEngine
from agent_core.prompt_builder import PromptBuilder
from agent_core.run_context import RunContext
from agent_core.run_options import RunOptions
from agent_core.run_trace import PromptSnapshot, RunTrace
from agent_core.session_manager import SessionManager
from agent_core.settings import CoreSettings
from agent_core.structured_synthesizer import StructuredSynthesizer
from agent_core.tool_artifacts import (
    ArtifactStore,
    JsonFileArtifactStore,
    ToolArtifactPolicy,
    ToolArtifactRuntime,
    ToolArtifactUsage,
    active_tool_artifact_runtime,
    artifact_descriptor_from_message,
    message_to_persistence_dict,
    tool_artifact_scope,
)
from agent_core.tool_dispatch import dispatch_tool, visible_tool_specs
from agent_core.tool_registry import ToolRegistry
from agent_core.turn_steps import PendingResumeState, ToolExecutionStepResult
from agent_core.types import AgentTurnResult, ToolExecutionStatus

logger = get_logger("core.orchestrator")


class AgentOrchestrator:
    """Coordinate one full user turn from prompt build to persisted memory.

    The orchestrator is the runtime entry point. It builds the prompt stack,
    runs the assistant/tool loop, persists the resulting conversation as
    context blocks, then refreshes structured memory objects after the turn.
    """

    PENDING_TURN_META_KEY = "pending_agent_turn"
    COMPLETED_PENDING_TURNS_META_KEY = "completed_pending_agent_turns"
    MAX_COMPLETED_PENDING_TURNS = 100

    def __init__(
        self,
        *,
        settings: CoreSettings,
        provider: BaseLLMProvider,
        memory_provider: BaseLLMProvider | None = None,
        registry: ToolRegistry,
        session_manager: SessionManager,
        policy_engine: PolicyEngine,
        domain_hooks: DomainHooks | None = None,
        artifact_store: ArtifactStore | None = None,
        acceptance: AcceptancePolicy | None = None,
        journal: ExecutionJournal | None = None,
        evidence_policy: EvidencePolicy | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.memory_provider = memory_provider if memory_provider is not None else provider
        self.registry = registry
        self.acceptance = acceptance
        self._memory_options: ContextVar[RunOptions] = ContextVar("memory_options")
        self._memory_status: ContextVar[dict[str, Any]] = ContextVar("memory_status")
        self.journal = journal or SqliteExecutionJournal(settings.session_file.resolve().parent / "execution.sqlite3")
        self.evidence_policy = evidence_policy
        self._deadline_timestamp: ContextVar[float | None] = ContextVar("conversation_deadline", default=None)
        if registry.get_tool(EVIDENCE_TOOL_NAME) is not None:
            raise ValueError(f"Tool name is reserved by agent-core: {EVIDENCE_TOOL_NAME}")
        self.session_manager = session_manager
        self.policy_engine = policy_engine
        self.domain_hooks = domain_hooks or DomainHooks()
        self.artifact_store = artifact_store or JsonFileArtifactStore(settings.artifacts_directory)
        self._run_context_var: ContextVar[RunContext | None] = ContextVar("agent_run_context", default=None)
        self.prompt_builder = PromptBuilder(
            settings=settings,
            session_manager=session_manager,
            domain_hooks=self.domain_hooks,
        )
        self.structured_synthesizer = StructuredSynthesizer(
            settings=settings,
            provider=self.memory_provider,
        )
        self.memory_committer = TurnMemoryCommitter.from_settings(settings, self.structured_synthesizer)
        self._deferred = (
            DeferredMemory(self.memory_committer, self.journal) if settings.memory_async else None
        )
        self._direct_turn_nodes, self._direct_turn_kernel = build_direct_turn_kernel(
            backend=settings.agent_kernel_backend,
            operations=self,
        )

    def _build_tool_history_item(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        tool_content: str,
        status: ToolExecutionStatus,
    ) -> dict[str, Any]:
        return {
            "tool_name": tool_name,
            "arguments": arguments,
            "status": status,
            "content_preview": tool_content[:500],
        }

    def _build_messages(self, user_input: str, *, context: RunContext) -> list[LLMMessage]:
        messages = self.prompt_builder.build_messages(
            user_input=user_input, context=context,
            updates=self._memory_options.get().memory_updates,
            policy=self.acceptance.fingerprint() if self.acceptance else None,
        )
        logger.trace(
            "Built LLM message list",
            extra={
                "message_count": len(messages),
                "history_block_count": len(self.session_manager.get_context_blocks()),
            },
        )
        return messages

    def _build_artifact_runtime(
        self,
        *,
        policy: ToolArtifactPolicy,
        context: RunContext,
        usage: ToolArtifactUsage | dict[str, Any] | None = None,
    ) -> ToolArtifactRuntime:
        if context.run_id is None:
            raise ValueError("RunContext must have a run_id before artifact storage")
        return ToolArtifactRuntime(
            policy=policy,
            store=self.artifact_store,
            namespace_id=context.namespace_id,
            run_id=context.run_id,
            usage=usage,
        )

    def _estimate_prompt_tokens(self, *, messages: list[LLMMessage]) -> int:
        return estimate_token_count([message.to_history_dict() for message in messages])

    def _start_run_trace(
        self,
        *,
        session_id: str,
        run_id: str,
        run_options: RunOptions,
        messages: list[LLMMessage],
        turn_index: int,
    ) -> RunTrace:
        return RunTrace.start(
            run_id=run_id,
            session_id=session_id,
            mode=run_options.mode,
            turn_index=turn_index,
            options={
                "run_options": (
                    asdict(run_options) if self.settings.capture_trace_payloads else {
                        "mode": run_options.mode,
                        "max_tool_calls": run_options.max_tool_calls,
                        "max_iterations": run_options.max_iterations,
                        "deadline_seconds": run_options.deadline_seconds,
                    }
                ),
                "agent_kernel_backend": self._direct_turn_kernel.backend,
                "model": self.settings.model,
                "max_active_context_tokens": self.settings.max_active_context_tokens,
                "max_tool_calls_per_turn": self.settings.max_tool_calls_per_turn,
            },
            prompt_snapshot=PromptSnapshot.from_messages(
                messages=messages,
                context_window_tokens=self.settings.max_active_context_tokens,
                include_content=self.settings.capture_trace_payloads,
            ),
        )

    def _record_trace_event(
        self,
        trace: RunTrace | None,
        *,
        event_type: str,
        summary: str,
        iteration: int | None = None,
        payload: dict[str, Any] | None = None,
        related_tool_call_id: str | None = None,
    ) -> None:
        if trace is None:
            return
        if payload and not self.settings.capture_trace_payloads:
            payload = {
                key: value for key, value in payload.items()
                if value is None or isinstance(value, (bool, int, float))
                or key in {
                    "kind", "status", "mode", "provider", "model", "model_backend",
                    "provider_request_id", "tool_name", "tool_names", "tool_statuses", "tool_calls",
                    "usage", "graph", "backend", "resume_node", "target", "metadata_keys",
                }
            }
        trace.add_event(
            event_type=event_type,
            summary=summary,
            iteration=iteration,
            payload=payload,
            related_tool_call_id=related_tool_call_id,
        )

    def _save_run_trace_safely(self, trace: RunTrace) -> None:
        try:
            self.session_manager.save_run_trace(trace)
        except Exception as exc:
            logger.warning(
                "Failed to persist run trace",
                extra={"run_id": trace.run_id, "error_preview": safe_preview(str(exc), limit=200)},
            )

    def _finalize_run_trace_result(
        self,
        *,
        trace: RunTrace,
        result: AgentTurnResult,
        expose_trace_id: bool,
    ) -> AgentTurnResult:
        budget_controller = active_llm_budget_controller()
        if budget_controller is not None:
            result.metadata = {**result.metadata, **budget_controller.to_metadata()}
        context_planner = active_llm_context_planner()
        if context_planner is not None:
            result.metadata = {**result.metadata, **context_planner.to_metadata()}
        artifact_runtime = active_tool_artifact_runtime()
        if artifact_runtime is not None:
            result.metadata = {**result.metadata, **artifact_runtime.to_metadata()}
        if self._memory_status.get(None):
            result.metadata["memory"] = dict(self._memory_status.get())
        if expose_trace_id:
            result.metadata = {**result.metadata, "run_trace_id": trace.run_id}
        failed = result.metadata.get("outcome") == "failed"
        event_type = "run_failed" if failed else "run_completed" if result.status == "completed" else "run_pending"
        acceptance = result.metadata.get("acceptance")
        reason = result.metadata.get("termination_reason")
        if not reason and isinstance(acceptance, dict):
            reason = (
                "acceptance_satisfied" if result.metadata.get("outcome") == "verified_success"
                else "acceptance_rejected" if acceptance.get("verdict") == "rejected" else None
            )
        record_execution_event(
            "run.pending" if result.is_pending else "run.terminated",
            {
                "status": "failed" if failed else "pending" if result.is_pending else "completed",
                "outcome": None if result.is_pending else result.metadata.get("outcome", "unverified_result"),
                "reason": reason or result.metadata.get("stop_reason"),
                "candidate_id": result.metadata.get("candidate_id"),
                "pending_id": result.pending_id,
            },
        )
        self._record_trace_event(
            trace,
            event_type=event_type,
            summary="Run completed" if result.status == "completed" else "Run is pending tool result",
            payload={
                "status": result.status,
                "content_length": len(result.content),
                "metadata_keys": sorted(result.metadata.keys()),
            },
        )
        final_metadata: dict[str, Any] = result.metadata if self.settings.capture_trace_payloads else {
            key: result.metadata[key]
            for key in ("mode", "stop_reason", "outcome", "candidate_id", "iterations_used", "tool_calls_used", "run_trace_id")
            if key in result.metadata
        }
        trace.complete(status="failed" if failed else result.status, final_metadata=final_metadata)
        self._save_run_trace_safely(trace)
        return result

    def _fail_run_trace(self, trace: RunTrace, exc: Exception) -> None:
        details = {"exception_type": type(exc).__name__}
        if self.settings.capture_trace_payloads:
            details["error_preview"] = safe_preview(str(exc), limit=300)
        record_execution_event(
            "run.terminated",
            {"status": "failed", "outcome": "failed", "reason": "runtime_error", **details},
        )
        self._record_trace_event(
            trace,
            event_type="run_failed",
            summary="Run failed with an unhandled exception",
            payload=details,
        )
        trace.complete(status="failed", final_metadata=details)
        self._save_run_trace_safely(trace)

    def _refresh_memory_after_turn(
        self,
        *,
        turn_index: int,
        controller_state: dict[str, Any] | None = None,
    ) -> None:
        """Commit one bounded turn record and replacement handoff."""

        thread_state = self.session_manager.get_thread_state()
        journal = thread_state.memory_journal
        if journal is None:
            raise RuntimeError("Thread state has no incremental memory journal")
        if journal.turn_for_index(turn_index) is not None:
            self._finish_post_turn_memory(turn_index=turn_index)
            return

        turn_blocks = [block for block in thread_state.context_blocks if block.metadata.get("turn_index") == turn_index]
        conversation_block = next(
            (block for block in turn_blocks if block.kind == "conversation_turn"),
            None,
        )
        if conversation_block is None:
            logger.warning(
                "Skipping turn memory commit because the conversation block is missing",
                extra={"turn_index": turn_index},
            )
            self._finish_post_turn_memory(turn_index=turn_index)
            return

        user_intent = self._message_content(conversation_block.content.get("user_message"))
        validation = conversation_block.metadata.get("validation", {})
        assistant_outcome = memory_answer(self._message_content(conversation_block.content.get("assistant_message")), validation)
        exchanges = journal.exchanges_for_turn(turn_index)
        view = thread_state.session_view
        previous = next((block for block in reversed(thread_state.context_blocks)
                         if block.kind == "conversation_turn" and block.metadata.get("turn_index") == view.through_turn_index), None)
        invalidated, conflict = turn_revision(conversation_block, thread_state.context_blocks)
        previous_handoff = "" if invalidated else view.content
        if previous and not same_context(
            previous.metadata.get("validation", {}), validation.get("scope", ""),
            validation.get("environment_revision"), validation.get("policy_fingerprint"),
        ):
            previous_handoff = ""

        local_reason = synthesis_route(
            validation, conflict=conflict, changed=bool(conversation_block.metadata.get("memory_updates")),
            mode=self.settings.memory_synthesis,
            action=self._memory_options.get().memory_action, user_intent=user_intent,
            simple=len(exchanges) == 1 and not controller_state,
        )
        status = self._memory_status.get()
        request = None
        turn_memory = None
        job_id = None
        if local_reason is None:
            try:
                memory_context = build_turn_memory_context_view(
                    thread_state, turn_index=turn_index, exchange_memories=tuple(item.to_dict() for item in exchanges),
                    previous_handoff=previous_handoff,
                )
                request = TurnMemorySynthesisInput(
                    thread_id=thread_state.thread_id, turn_index=turn_index, user_intent=user_intent,
                    assistant_outcome=assistant_outcome, validation=validation,
                    exchange_memories=exchanges, source_block_ids=[block.block_id for block in turn_blocks],
                    previous_handoff=previous_handoff,
                    runtime_context=self._memory_runtime_context_payload(context=self._active_run_context()),
                    controller_state=controller_state,
                    domain_payload=self.domain_hooks.extend_turn_memory_payload(memory_context=memory_context),
                    domain_guidance=self.domain_hooks.turn_memory_guidance(memory_context=memory_context),
                )
                if self._deferred:
                    job_id = f"memory-{uuid4().hex}"
                    local_reason = "pending"
                else:
                    with provider_deadline_scope(monotonic() + self.settings.memory_timeout_seconds):
                        synthesized = self.memory_committer.synthesize(request)
                        check_provider_deadline()
                        turn_memory = synthesized
                    status.update(mode="model", degraded=False)
            except Exception as exc:
                logger.warning("Turn memory synthesis failed", extra={"exception_type": type(exc).__name__})
                status.update(mode="fallback", degraded=True, reason=type(exc).__name__)
        if turn_memory is None:
            turn_memory = build_fallback_turn_memory(
                thread_id=thread_state.thread_id, turn_index=turn_index, user_intent=user_intent,
                assistant_outcome=assistant_outcome, exchanges=exchanges,
                source_block_ids=[block.block_id for block in turn_blocks],
                previous_handoff=previous_handoff, controller_state=controller_state if usable_outcome(validation) else None,
                max_handoff_chars=self.settings.memory_max_handoff_chars,
                max_turn_summary_chars=self.settings.memory_max_turn_summary_chars,
            )
            if local_reason:
                turn_memory.origin = "runtime"
                turn_memory.degraded = False
                if job_id:
                    turn_memory.memory_id = job_id
                if local_reason == "structured_update":
                    turn_memory.handoff_after_turn = previous_handoff or (
                        "Use the current structured records for this task."[:self.settings.memory_max_handoff_chars]
                    )
                elif local_reason in {"acknowledgement", "withheld"} and previous_handoff:
                    turn_memory.handoff_after_turn = previous_handoff
                status.update(mode="local", reason=local_reason, degraded=False)
        try:
            self.session_manager.commit_turn_memory(
                turn_memory, max_handoff_chars=self.settings.memory_max_handoff_chars,
                max_turn_summary_chars=self.settings.memory_max_turn_summary_chars,
                max_active_tokens=self.settings.max_active_context_tokens,
            )
        except Exception as exc:
            status.update(mode="recovery", degraded=True, reason=type(exc).__name__)
            logger.warning("Turn memory persistence failed. Raw turn remains recoverable.",
                           extra={"turn_index": turn_index, "exception_type": type(exc).__name__})
            self._finish_post_turn_memory(turn_index=turn_index)
            return
        self._run_post_turn_hooks(turn_index=turn_index)
        if job_id and request and self._deferred:
            try:
                namespace = self._active_run_context().namespace_id
                revision = self.session_manager.state.get("meta", {}).get("revision")

                def publish(memory: TurnMemory) -> bool:
                    with self.session_manager.session_scope(memory.thread_id, namespace_id=namespace):
                        check_provider_deadline()
                        return self.session_manager.refine_turn_memory(memory, revision=revision)

                queued = self._deferred.submit(
                    request=request, job_id=job_id, namespace=namespace, publish=publish,
                    timeout=self.settings.memory_timeout_seconds,
                )
                if queued:
                    status.update(mode="deferred", job_id=job_id)
                else:
                    status.update(reason="queue_full", degraded=True)
            except Exception as exc:
                status.update(reason=type(exc).__name__, degraded=True)

    def wait_for_memory(self, timeout: float | None = None) -> list[dict[str, Any]]:
        """Drain completed asynchronous memory reports, including their separate provider costs."""
        return self._deferred.wait(timeout) if self._deferred else []

    def close(self) -> None:
        if self._deferred:
            self._deferred.close()

    def _active_run_context(self) -> RunContext:
        context = self._run_context_var.get()
        if context is None:
            raise RuntimeError("No active RunContext")
        return context

    def _run_post_turn_hooks(self, *, turn_index: int) -> None:
        try:
            self.domain_hooks.after_turn(
                session_manager=self.session_manager,
                thread_state=build_conversation_state_view(self.session_manager.get_thread_state()),
                turn_index=turn_index,
            )
        except Exception as exc:
            logger.warning(
                "Domain post-turn hook failed",
                extra={"error_preview": safe_preview(str(exc), limit=200)},
            )

    def _finish_post_turn_memory(self, *, turn_index: int) -> None:
        try:
            self._compact_history_after_turn()
        except Exception as exc:
            logger.warning(
                "History-window persistence failed; raw history remains available",
                extra={
                    "turn_index": turn_index,
                    "exception_type": type(exc).__name__,
                    "error_preview": safe_preview(str(exc), limit=200),
                },
            )
        self._run_post_turn_hooks(turn_index=turn_index)

    def _compact_history_after_turn(self) -> ThreadState:
        return self.session_manager.compact_history(
            max_active_tokens=self.settings.max_active_context_tokens,
        )

    def _memory_runtime_context_payload(self, *, context: RunContext) -> dict[str, Any]:
        return {
            "namespace_id": context.namespace_id,
            "run_id": context.run_id,
            "thread_id": context.thread_id,
            "scope": effective_allowed_http_hosts(self.settings, context.scope),
            "source_code_locations": [
                str(path.resolve()) for path in effective_allowed_read_roots(self.settings, context.scope)
            ],
            "allowed_http_methods": effective_allowed_http_methods(self.settings, context.scope),
        }

    @staticmethod
    def _message_content(payload: object) -> str:
        if not isinstance(payload, dict):
            return ""
        content = payload.get("content")
        if isinstance(content, str):
            return content
        return "" if content is None else str(content)

    def _persist_conversation_turn_once(
        self,
        *,
        turn_index: int,
        user_input: str,
        assistant_content: str,
        provider_failure: bool = False,
        result_metadata: dict[str, Any] | None = None,
    ) -> None:
        # The provider still receives flat messages, but persisted history now
        # stores one whole user/assistant turn as a single atomic block.
        conversation_block = create_conversation_turn_block(
            turn_index=turn_index,
            user_message=LLMMessage(role="user", content=user_input).to_history_dict(),
            assistant_message=LLMMessage(role="assistant", content=assistant_content).to_history_dict(),
        )
        context = self._active_run_context()
        execution = ExecutionContext.from_run_context(context=context, settings=self.settings)
        conversation_block.metadata.update(turn_metadata(
            {"outcome": "failed"} if provider_failure else result_metadata or {},
            run_id=execution.run_id, scope=execution.scope_fingerprint(), revision=execution.environment_revision(),
            updates=self._memory_options.get().memory_updates,
            policy=self.acceptance.fingerprint() if self.acceptance else None,
        ))
        exchange_index = (
            max(
                (
                    item.exchange_index
                    for item in self.session_manager.get_memory_journal().exchanges_for_turn(turn_index)
                ),
                default=-1,
            )
            + 1
        )
        final_memory = derive_final_response_memory(
            thread_id=self.session_manager.session_id,
            turn_index=turn_index,
            exchange_index=exchange_index,
            assistant_content=assistant_content,
            source_block_id=conversation_block.block_id,
            provider_failure=provider_failure,
            validation=conversation_block.metadata["validation"],
        )
        self.session_manager.commit_conversation_turn(
            block=conversation_block,
            memory=final_memory,
        )

    def _persist_tool_exchange_once(
        self,
        *,
        turn_index: int,
        exchange_index: int,
        assistant_message: LLMMessage,
        tool_messages: list[LLMMessage],
        tool_names: list[str] | None = None,
        tool_statuses: list[ToolExecutionStatus] | None = None,
    ) -> None:
        tool_exchange_block = create_tool_exchange_block(
            turn_index=turn_index,
            exchange_index=exchange_index,
            assistant_message=message_to_persistence_dict(assistant_message),
            tool_messages=[message_to_persistence_dict(message) for message in tool_messages],
        )
        execution = ExecutionContext.from_run_context(context=self._active_run_context(), settings=self.settings)
        tool_exchange_block.metadata["validation"] = {
            "scope": execution.scope_fingerprint(), "environment_revision": execution.environment_revision(),
            "policy_fingerprint": self.acceptance.fingerprint() if self.acceptance else None,
        }
        exchange_memory = derive_tool_exchange_memory(
            thread_id=self.session_manager.session_id,
            turn_index=turn_index,
            exchange_index=exchange_index,
            assistant_message=assistant_message,
            tool_messages=tool_messages,
            tool_names=tool_names,
            tool_statuses=tool_statuses,
            source_block_id=tool_exchange_block.block_id,
        )
        self.session_manager.commit_tool_exchange(
            block=tool_exchange_block,
            memory=exchange_memory,
        )

    def _persist_conversation_turn(
        self,
        *,
        turn_index: int,
        user_input: str,
        assistant_content: str,
        provider_failure: bool = False,
        result_metadata: dict[str, Any] | None = None,
    ) -> None:
        self._persist_conversation_turn_once(
            turn_index=turn_index,
            user_input=user_input,
            assistant_content=assistant_content,
            provider_failure=provider_failure,
            result_metadata=result_metadata,
        )

    def _record_exchange_reflection(
        self,
        *,
        turn_index: int,
        exchange_index: int,
        reflection: StepReflection,
        relevant_artifacts: list[str],
    ) -> None:
        self.session_manager.append_exchange_memory(
            derive_reflection_memory(
                thread_id=self.session_manager.session_id,
                turn_index=turn_index,
                exchange_index=exchange_index,
                reflection=reflection,
                relevant_artifacts=relevant_artifacts,
                source_block_id=f"turn-{turn_index:04d}-exchange-{exchange_index:02d}",
            )
        )

    def _append_budget_exhausted_tool_messages(
        self,
        *,
        messages: list[LLMMessage],
        tool_calls: list[Any],
        tool_messages: list[LLMMessage],
        tool_names: list[str],
        tool_statuses: list[ToolExecutionStatus],
        trace: RunTrace | None = None,
        iteration: int | None = None,
    ) -> None:
        artifact_runtime = active_tool_artifact_runtime()
        if artifact_runtime is None:
            raise RuntimeError("Tool artifact runtime is required during tool execution")
        for tool_call in tool_calls:
            tool_content = f"Tool call skipped: maximum tool-call budget reached before executing {tool_call.name}."
            tool_message = artifact_runtime.externalize(
                tool_name=tool_call.name,
                content=tool_content,
                tool_call_id=tool_call.id,
                status="budget_exhausted",
                metadata={"status": "budget_exhausted", "synthetic": True},
            )
            messages.append(tool_message)
            tool_messages.append(tool_message)
            tool_names.append(tool_call.name)
            tool_statuses.append("budget_exhausted")
            try:
                decoded = json.loads(tool_call.arguments_json or "{}")
                arguments = decoded if isinstance(decoded, dict) else {}
            except (ValueError, RecursionError):
                arguments = {}
            history_item = self._build_tool_history_item(
                tool_name=tool_call.name,
                arguments=arguments,
                tool_content=tool_content,
                status="budget_exhausted",
            )
            descriptor = artifact_descriptor_from_message(tool_message)
            if descriptor is not None:
                history_item["artifact_id"] = descriptor.artifact_id
            record_execution_event(
                "tool.skipped", {"tool_name": tool_call.name, "tool_call_id": tool_call.id, "status": "budget_exhausted"}
            )
            self.session_manager.append_tool_history(history_item)
            self._record_trace_event(
                trace,
                event_type="tool_call_skipped_budget_exhausted",
                summary=f"Tool call skipped due to budget: {tool_call.name}",
                iteration=iteration,
                payload={"tool_name": tool_call.name, "content_length": len(tool_content)},
                related_tool_call_id=tool_call.id,
            )

    def _handle_provider_failure(self, *, error: LLMProviderError, user_input: str, turn_index: int) -> AgentTurnResult:
        logger.error(
            "LLM provider failure",
            extra={"error_kind": error.kind, "detail_preview": safe_preview(error.detail or error.user_message)},
        )
        self._persist_conversation_turn(
            turn_index=turn_index,
            user_input=user_input,
            assistant_content=error.user_message,
            provider_failure=True,
        )
        self._refresh_memory_after_turn(turn_index=turn_index)
        stop_reasons = {
            "budget_exhausted": "llm_budget_exhausted",
            "context_overflow": "llm_context_overflow",
        }
        stop_reason = stop_reasons.get(error.kind, "provider_failure")
        if isinstance(error, LLMBudgetExceededError) and error.dimension == "deadline":
            stop_reason = "deadline_exceeded"
        elif error.stop_reason == "timeout":
            stop_reason = "provider_timeout"
        return AgentTurnResult(
            status="completed",
            content=error.user_message,
            metadata={
                "outcome": "failed", "stop_reason": stop_reason,
                "termination_reason": error.termination_reason, "provider_error_kind": error.kind,
            },
        )

    def _build_pending_id(
        self,
        *,
        session_id: str,
        turn_index: int,
        exchange_index: int,
        tool_call_id: str,
    ) -> str:
        return f"{session_id}:turn-{turn_index:04d}:exchange-{exchange_index:02d}:{tool_call_id}"

    def _persist_pending_turn(
        self,
        *,
        pending_id: str,
        user_input: str,
        messages: list[LLMMessage],
        turn_index: int,
        exchange_index: int,
        tool_calls_used: int,
        assistant_message: LLMMessage,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        result_metadata: dict[str, Any],
        tool_messages: list[LLMMessage] | None = None,
        tool_statuses: list[ToolExecutionStatus] | None = None,
        tool_names: list[str] | None = None,
        next_tool_call_index: int | None = None,
        pending_metadata_extra: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            "schema_version": "2",
            "pending_id": pending_id,
            "deadline_timestamp": self._deadline_timestamp.get(),
            "user_input": user_input,
            "messages": [message_to_persistence_dict(message) for message in messages],
            "turn_index": turn_index,
            "exchange_index": exchange_index,
            "tool_calls_used": tool_calls_used,
            "assistant_message": message_to_persistence_dict(assistant_message),
            "tool_messages": [message_to_persistence_dict(message) for message in tool_messages or []],
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "arguments": arguments,
            "metadata": result_metadata,
            "tool_statuses": list(tool_statuses or []),
            "tool_names": list(tool_names or []),
            "next_tool_call_index": next_tool_call_index,
        }
        if pending_metadata_extra:
            payload.update(pending_metadata_extra)
        budget_controller = active_llm_budget_controller()
        if budget_controller is not None:
            payload.update(budget_controller.to_metadata())
        context_planner = active_llm_context_planner()
        if context_planner is not None:
            payload.update(context_planner.to_metadata())
        artifact_runtime = active_tool_artifact_runtime()
        if artifact_runtime is not None:
            payload.update(artifact_runtime.to_metadata())
        self.session_manager.set_meta_value(self.PENDING_TURN_META_KEY, payload)

    def run_turn(self, *, user_input: str, thread_id: str, context: RunContext) -> str:
        return self.run_turn_result(user_input=user_input, thread_id=thread_id, context=context).content

    def run_turn_result(
        self,
        *,
        user_input: str,
        thread_id: str,
        context: RunContext,
        options: RunOptions | None = None,
    ) -> AgentTurnResult:
        run_id = context.run_id or f"run-{uuid4().hex}"
        bound_context = context.with_run_id(run_id)
        if bound_context.thread_id != thread_id:
            bound_context = RunContext(
                namespace_id=bound_context.namespace_id,
                run_id=bound_context.run_id,
                parent_id=bound_context.parent_id,
                thread_id=thread_id,
                scope=bound_context.scope,
                correlation=bound_context.correlation,
                application_context=bound_context.application_context,
            )
        run_options = options or RunOptions.direct(max_tool_calls=self.settings.max_tool_calls_per_turn)
        budget = run_options.llm_budget or self.settings.llm_budget
        budget_controller = LLMBudgetController(budget) if budget is not None else None
        context_policy = run_options.llm_context_policy or self.settings.llm_context_policy
        context_planner = LLMContextPlanner(context_policy) if context_policy is not None else None
        artifact_policy = run_options.tool_artifact_policy or self.settings.tool_artifact_policy
        artifact_runtime = self._build_artifact_runtime(policy=artifact_policy, context=bound_context)
        token = self._run_context_var.set(bound_context)
        try:
            expires = time() + run_options.deadline_seconds if run_options.deadline_seconds is not None else None
            with (
                self._run_scope(bound_context, expires, run_options),
                tool_artifact_scope(artifact_runtime),
                llm_context_scope(context_planner),
                llm_budget_scope(budget_controller),
                self.session_manager.session_scope(thread_id, namespace_id=context.namespace_id),
            ):
                record_execution_event("run.started", {"strategy": run_options.mode, "thread_id": thread_id})
                record_execution_event(
                    "objective.bound", {"objective_sha256": hashlib.sha256(user_input.encode()).hexdigest()}
                )
                return self._run_turn_result_active(user_input=user_input, context=bound_context, options=run_options)
        finally:
            self._run_context_var.reset(token)

    def _run_turn_result_active(
        self,
        user_input: str,
        context: RunContext,
        options: RunOptions | None,
    ) -> AgentTurnResult:
        run_options = options or RunOptions.direct(max_tool_calls=self.settings.max_tool_calls_per_turn)
        logger.info(
            "Starting run_turn",
            extra={
                "namespace_id": context.namespace_id,
                "run_id": context.run_id,
                "thread_id": context.thread_id,
                "user_input_length": len(user_input),
                "mode": run_options.mode,
                "agent_kernel_backend": self._direct_turn_kernel.backend,
            },
        )
        state = self.session_manager.get_state()
        execution_context = ExecutionContext.from_run_context(context=context, settings=self.settings)

        messages = self._build_messages(user_input, context=context)
        turn_index = self.session_manager.get_next_turn_index()
        investigation_prompt_set: InvestigationPromptSet | None = None
        if run_options.mode in {"investigate", "deep_investigate"}:
            investigation_prompt_set = self._build_investigation_prompt_set(options=run_options)
            messages = with_investigation_guidance(
                messages,
                options=run_options,
                prompt_set=investigation_prompt_set,
            )
        trace = self._start_run_trace(
            session_id=context.thread_id or context.namespace_id,
            run_id=context.run_id or f"run-{uuid4().hex}",
            run_options=run_options,
            messages=messages,
            turn_index=turn_index,
        )
        expose_trace_id = True
        try:
            if run_options.mode in {"investigate", "deep_investigate"}:
                result = self._build_investigation_controller(
                    trace=trace,
                    prompt_set=investigation_prompt_set,
                ).run(
                    user_input=user_input,
                    session_id=context.namespace_id,
                    context=execution_context,
                    messages=messages,
                    turn_index=turn_index,
                    options=run_options,
                )
                return self._finalize_run_trace_result(
                    trace=trace,
                    result=result,
                    expose_trace_id=expose_trace_id,
                )

            tool_history_start_count = (
                len(state.get("tool_history", [])) if isinstance(state.get("tool_history"), list) else 0
            )
            result = self._continue_turn(
                user_input=user_input,
                session_id=context.namespace_id,
                context=execution_context,
                messages=messages,
                turn_index=turn_index,
                tool_calls_used=0,
                exchange_index=0,
                trace=trace,
                options=run_options,
            )
            result.metadata = {
                "tool_calls_used": self._tool_history_delta(start_count=tool_history_start_count),
                **result.metadata,
                "mode": run_options.mode,
                "stop_reason": result.metadata.get("stop_reason", result.status),
            }
            return self._finalize_run_trace_result(
                trace=trace,
                result=result,
                expose_trace_id=expose_trace_id,
            )
        except Exception as exc:
            self._fail_run_trace(trace, exc)
            raise

    def resume_turn(
        self,
        *,
        pending_id: str,
        tool_content: str,
        thread_id: str,
        context: RunContext,
        ok: bool = True,
    ) -> AgentTurnResult:
        token = self._run_context_var.set(context)
        try:
            with self.session_manager.session_scope(thread_id, namespace_id=context.namespace_id):
                cached_result = self._load_completed_pending_result(pending_id)
                if cached_result is not None:
                    return cached_result

                state = self.session_manager.get_state()
                pending = state.get("meta", {}).get(self.PENDING_TURN_META_KEY)
                if not isinstance(pending, dict) or pending.get("pending_id") != pending_id:
                    return AgentTurnResult(
                        status="completed",
                        content=f"No pending agent turn found for pending_id={pending_id}",
                    )
                if pending.get("schema_version") != "2":
                    return AgentTurnResult(
                        status="completed",
                        content="Pending agent turn is incompatible with the current artifact contract.",
                    )
                graph_checkpoint_error = self._validate_pending_graph_checkpoint(pending)
                if graph_checkpoint_error is not None:
                    return AgentTurnResult(status="completed", content=graph_checkpoint_error)

                pending_run_id = pending.get("run_trace_id")
                bound_context = context.with_run_id(
                    pending_run_id if isinstance(pending_run_id, str) else (context.run_id or f"run-{uuid4().hex}")
                )
                self._run_context_var.set(bound_context)
                budget = LLMBudget.from_any(pending.get("llm_budget")) or self.settings.llm_budget
                budget_controller = (
                    LLMBudgetController(
                        budget,
                        usage=LLMBudgetUsage.from_any(pending.get("llm_budget_usage")),
                    )
                    if budget is not None
                    else None
                )
                context_policy = (
                    LLMContextPolicy.from_any(pending.get("llm_context_policy")) or self.settings.llm_context_policy
                )
                context_planner = (
                    LLMContextPlanner(
                        context_policy,
                        usage=LLMContextUsage.from_any(pending.get("llm_context_usage")),
                    )
                    if context_policy is not None
                    else None
                )
                artifact_policy = ToolArtifactPolicy.from_any(pending.get("tool_artifact_policy"))
                artifact_runtime = self._build_artifact_runtime(
                    policy=artifact_policy,
                    context=bound_context,
                    usage=ToolArtifactUsage.from_any(pending.get("tool_artifact_usage")),
                )
                expires = pending.get("deadline_timestamp")
                with (
                    self._run_scope(
                        bound_context, expires if isinstance(expires, (int, float)) else None,
                        self._run_options_from_pending(pending),
                    ),
                    tool_artifact_scope(artifact_runtime),
                ):
                    record_execution_event("run.resumed", {"thread_id": thread_id, "pending_id": pending_id})
                    with llm_context_scope(context_planner):
                        with llm_budget_scope(budget_controller):
                            result = self._resume_turn_active(
                                pending_id=pending_id,
                                tool_content=tool_content,
                                ok=ok,
                                context=bound_context,
                            )
                            active_controller = active_llm_budget_controller()
                            if active_controller is not None:
                                result.metadata = {**result.metadata, **active_controller.to_metadata()}
                            active_planner = active_llm_context_planner()
                            if active_planner is not None:
                                result.metadata = {**result.metadata, **active_planner.to_metadata()}
                            active_artifacts = active_tool_artifact_runtime()
                            if active_artifacts is not None:
                                result.metadata = {**result.metadata, **active_artifacts.to_metadata()}
                            self._store_completed_pending_result(pending_id=pending_id, result=result)
                            return result
        finally:
            self._run_context_var.reset(token)

    def _load_completed_pending_result(self, pending_id: str) -> AgentTurnResult | None:
        meta = self.session_manager.get_state().get("meta", {})
        completed = meta.get(self.COMPLETED_PENDING_TURNS_META_KEY) if isinstance(meta, dict) else None
        payload = completed.get(pending_id) if isinstance(completed, dict) else None
        if not isinstance(payload, dict):
            return None
        status = payload.get("status")
        if status not in {"completed", "pending_tool_result"}:
            return None
        raw_tool_arguments = payload.get("tool_arguments")
        raw_metadata = payload.get("metadata")
        return AgentTurnResult(
            status=status,
            content=str(payload.get("content") or ""),
            pending_id=payload.get("pending_id") if isinstance(payload.get("pending_id"), str) else None,
            tool_name=payload.get("tool_name") if isinstance(payload.get("tool_name"), str) else None,
            tool_arguments=dict(raw_tool_arguments) if isinstance(raw_tool_arguments, dict) else {},
            metadata=dict(raw_metadata) if isinstance(raw_metadata, dict) else {},
        )

    def _store_completed_pending_result(self, *, pending_id: str, result: AgentTurnResult) -> None:
        meta = self.session_manager.get_state().get("meta", {})
        raw_completed = meta.get(self.COMPLETED_PENDING_TURNS_META_KEY) if isinstance(meta, dict) else None
        completed = dict(raw_completed) if isinstance(raw_completed, dict) else {}
        completed[pending_id] = {
            "status": result.status,
            "content": result.content,
            "pending_id": result.pending_id,
            "tool_name": result.tool_name,
            "tool_arguments": result.tool_arguments,
            "metadata": result.metadata,
        }
        while len(completed) > self.MAX_COMPLETED_PENDING_TURNS:
            completed.pop(next(iter(completed)))
        self.session_manager.set_meta_value(self.COMPLETED_PENDING_TURNS_META_KEY, completed)

    def _resume_turn_active(
        self,
        *,
        pending_id: str,
        tool_content: str,
        ok: bool,
        context: RunContext,
    ) -> AgentTurnResult:
        state = self.session_manager.get_state()
        pending = state.get("meta", {}).get(self.PENDING_TURN_META_KEY)
        if not isinstance(pending, dict) or pending.get("pending_id") != pending_id:
            return AgentTurnResult(status="completed", content="Pending agent turn disappeared before resume.")

        trace = self._load_run_trace_from_pending(pending)
        graph_checkpoint = pending.get("agent_graph_checkpoint")
        if isinstance(graph_checkpoint, dict):
            self._record_trace_event(
                trace,
                event_type="agent_graph_checkpoint_restored",
                summary="Agent graph checkpoint restored",
                payload={
                    "graph": graph_checkpoint.get("graph"),
                    "backend": graph_checkpoint.get("backend"),
                    "resume_node": graph_checkpoint.get("resume_node"),
                },
            )
        self._record_trace_event(
            trace,
            event_type="pending_tool_result_received",
            summary="External pending tool result received",
            payload={"ok": ok, "content_length": len(tool_content)},
        )
        resumed = self._handle_pending_tool_result_once(pending=pending, tool_content=tool_content, ok=ok, trace=trace)
        if isinstance(resumed, AgentTurnResult):
            return (
                self._finalize_run_trace_result(trace=trace, result=resumed, expose_trace_id=bool(resumed.metadata))
                if trace is not None
                else resumed
            )

        execution_context = ExecutionContext.from_run_context(context=context, settings=self.settings)
        tool_step = self._continue_pending_tool_exchange(
            pending=resumed,
            session_id=context.namespace_id,
            context=execution_context,
            trace=trace,
        )
        if tool_step.pending_result is not None:
            return (
                self._finalize_run_trace_result(
                    trace=trace,
                    result=tool_step.pending_result,
                    expose_trace_id=bool(tool_step.pending_result.metadata),
                )
                if trace is not None
                else tool_step.pending_result
            )

        self.session_manager.set_meta_value(self.PENDING_TURN_META_KEY, None)
        mode = resumed.pending_payload.get("mode")
        if mode in {"investigate", "deep_investigate"}:
            run_options = self._run_options_from_pending(resumed.pending_payload)
            investigation_prompt_set = self._build_investigation_prompt_set(options=run_options)
            investigation_state = InvestigationState.from_any(resumed.pending_payload.get("investigation_state"))
            if investigation_state is None:
                investigation_state = InvestigationState.create_template(objective=resumed.user_input)
            iterations_used = resumed.pending_payload.get("iterations_used")
            no_progress_iterations = resumed.pending_payload.get("no_progress_iterations")
            result = self._build_investigation_controller(
                trace=trace,
                prompt_set=investigation_prompt_set,
            ).resume_after_pending(
                pending=resumed,
                session_id=context.namespace_id,
                context=execution_context,
                options=run_options,
                state=investigation_state,
                iterations_used=iterations_used if isinstance(iterations_used, int) else 1,
                no_progress_iterations=no_progress_iterations if isinstance(no_progress_iterations, int) else 0,
                tool_step=tool_step,
            )
            return (
                self._finalize_run_trace_result(trace=trace, result=result, expose_trace_id=True)
                if trace is not None
                else result
            )

        result = self._continue_turn(
            user_input=resumed.user_input,
            session_id=context.namespace_id,
            context=execution_context,
            messages=tool_step.messages,
            turn_index=resumed.turn_index,
            tool_calls_used=tool_step.tool_calls_used,
            exchange_index=tool_step.exchange_index,
            trace=trace,
            options=self._run_options_from_pending(resumed.pending_payload),
            resume_tool_step=tool_step,
        )
        return (
            self._finalize_run_trace_result(trace=trace, result=result, expose_trace_id=bool(result.metadata))
            if trace is not None
            else result
        )

    @staticmethod
    def _validate_pending_graph_checkpoint(pending: dict[str, Any]) -> str | None:
        raw_checkpoint = pending.get("agent_graph_checkpoint")
        if raw_checkpoint is None:
            return None
        if not isinstance(raw_checkpoint, dict):
            return "Pending agent graph checkpoint is corrupt."
        expected_graph = (
            "investigation" if pending.get("mode") in {"investigate", "deep_investigate"} else "direct"
        )
        if (
            raw_checkpoint.get("schema_version") != "1"
            or raw_checkpoint.get("graph") != expected_graph
            or raw_checkpoint.get("backend") not in {"native", "langgraph"}
            or raw_checkpoint.get("resume_node") != "resume_tool_exchange"
        ):
            return "Pending agent graph checkpoint is incompatible with the current graph contract."
        return None

    def _build_investigation_prompt_set(self, *, options: RunOptions) -> InvestigationPromptSet:
        return self.domain_hooks.customize_investigation_prompts(
            prompt_set=DEFAULT_INVESTIGATION_PROMPTS,
            settings=self.settings,
            options=options,
        )

    def _build_investigation_controller(
        self,
        *,
        trace: RunTrace | None = None,
        prompt_set: InvestigationPromptSet | None = None,
    ) -> InvestigationController:
        return InvestigationController(
            settings=self.settings,
            independent_validation=self.acceptance is not None and self.acceptance.strength != "model",
            structured_synthesizer=self.structured_synthesizer,
            call_model_once=self._call_model_once,
            call_final_model_once=self._call_final_model_once,
            execute_tool_calls_once=lambda **kwargs: self._execute_tool_calls_once(**kwargs, trace=trace),
            persist_conversation_turn_once=self._persist_conversation_turn_once,
            refresh_memory_after_turn=self._refresh_memory_after_turn,
            record_exchange_reflection=self._record_exchange_reflection,
            handle_provider_failure=self._handle_provider_failure,
            record_event=lambda **kwargs: self._record_trace_event(trace, **kwargs),
            prompt_set=prompt_set,
            review_candidate=self._evaluate_conversation_candidate,
        )

    def _load_run_trace_from_pending(self, pending: dict[str, Any]) -> RunTrace | None:
        run_trace_id = pending.get("run_trace_id")
        if not isinstance(run_trace_id, str) or not run_trace_id:
            return None
        payload = self.session_manager.load_run_trace(run_trace_id)
        trace = RunTrace.from_any(payload)
        if trace is None:
            logger.warning("Pending run trace could not be loaded", extra={"run_trace_id": run_trace_id})
        return trace

    def _call_model_once(
        self,
        *,
        messages: list[LLMMessage],
        options: LLMCallOptions | None = None,
    ) -> LLMCompletionResult:
        purpose = (
            str(options.metadata.get("target"))
            if options is not None and options.metadata.get("target")
            else "conversation_tool_loop"
        )
        tool_specs = visible_tool_specs(self.registry, messages, options, purpose=purpose)

        def invoke(projected: list[LLMMessage], effective_options: LLMCallOptions | None) -> LLMCompletionResult:
            if effective_options is not None and self._provider_accepts_options("complete_with_tools"):
                return self.provider.complete_with_tools(
                    messages=projected,
                    tools=tool_specs,
                    model=self.settings.model,
                    temperature=self.settings.temperature,
                    options=effective_options,
                )
            return self.provider.complete_with_tools(
                messages=projected,
                tools=tool_specs,
                model=self.settings.model,
                temperature=self.settings.temperature,
            )

        return run_budgeted_llm_call(
            messages=messages,
            tools=tool_specs,
            purpose=purpose,
            options=options,
            invoke=invoke,
            provider=self.provider,
            model=self.settings.model,
        )

    def _call_final_model_once(
        self,
        *,
        messages: list[LLMMessage],
        options: LLMCallOptions | None = None,
    ) -> LLMCompletionResult:
        purpose = (
            str(options.metadata.get("target"))
            if options is not None and options.metadata.get("target")
            else "conversation_finalization"
        )

        def invoke(projected: list[LLMMessage], effective_options: LLMCallOptions | None) -> LLMCompletionResult:
            kwargs: dict[str, Any] = {
                "messages": projected,
                "tools": [],
                "model": self.settings.model,
                "temperature": self.settings.temperature,
            }
            if effective_options is not None and self._provider_accepts_options("complete_with_tools"):
                kwargs["options"] = effective_options
            return self.provider.complete_with_tools(**kwargs)

        return run_budgeted_llm_call(
            messages=messages,
            tools=[],
            purpose=purpose,
            options=options,
            invoke=invoke,
            provider=self.provider,
            model=self.settings.model,
        )

    def _direct_finalization_request(self, messages: list[LLMMessage]) -> LLMContextRequest:
        return LLMContextRequest(
            messages=[
                *messages,
                LLMMessage(
                    role="system",
                    content=(
                        "The remaining model context cannot safely continue the task. No more tools are available. "
                        "Return the best supported partial answer from observed evidence. State unresolved questions "
                        "and omitted or unread evidence explicitly. Do not infer missing results."
                    ),
                ),
            ],
            purpose="conversation_context_finalization",
            tools=[],
            options=LLMCallOptions(context_finalization=True, max_output_tokens=self.settings.llm_max_output_tokens),
        )

    def _complete_capacity_exhausted(
        self,
        *,
        messages: list[LLMMessage],
        user_input: str,
        turn_index: int,
        stop_reason: str,
    ) -> AgentTurnResult:
        request = self._direct_finalization_request(messages)
        try:
            completion = self._call_final_model_once(messages=request.messages, options=request.options)
            content = completion.content.strip()
            if completion.tool_calls or not content:
                raise ValueError("Context finalization returned no usable text")
        except (LLMProviderError, ValueError):
            content = "The investigation stopped at its context limit. Saved evidence remains available; the answer is incomplete."
        self._persist_conversation_turn(
            turn_index=turn_index, user_input=user_input, assistant_content=content,
            result_metadata={"outcome": "partial_result"},
        )
        self._refresh_memory_after_turn(turn_index=turn_index)
        return AgentTurnResult(status="completed", content=content, metadata={"stop_reason": stop_reason, "outcome": "partial_result"})

    def _artifact_read_content_fits(
        self,
        *,
        messages: list[LLMMessage],
        tool_call_id: str,
        content: str,
        trailing_tool_calls: list[Any],
        user_input: str,
        pending_metadata: dict[str, Any],
    ) -> bool:
        candidate = [
            *messages,
            LLMMessage(role="tool", tool_call_id=tool_call_id, content=content),
            *[
                LLMMessage(role="tool", tool_call_id=call.id, content="Tool call skipped: context capacity reached.")
                for call in trailing_tool_calls
            ],
        ]
        runtime = active_tool_artifact_runtime()
        if runtime is None:
            raise RuntimeError("Tool artifact runtime is required during context admission")
        tool_specs = [*self.registry.get_tool_specs(), *runtime.tool_specs()]
        if pending_metadata.get("mode") in {"investigate", "deep_investigate"}:
            options = RunOptions(**pending_metadata["run_options"])
            state = InvestigationState.from_any(pending_metadata.get("investigation_state"))
            if state is None:
                raise ValueError("Investigation context admission requires controller state")
            controller = self._build_investigation_controller(
                prompt_set=self._build_investigation_prompt_set(options=options)
            )
            continuation = controller._messages_with_iteration_state(messages=candidate, state=state, iteration=1)
            final = controller.final_context_request(
                user_input=user_input,
                content="",
                messages=candidate,
                options=options,
                state=state,
                stop_reason="llm_context_exhausted",
                fallback_complete=False,
            )
        else:
            continuation = candidate
            final = self._direct_finalization_request(candidate)
        return context_requests_fit(
            LLMContextRequest(messages=continuation, tools=tool_specs, purpose="conversation_tool_loop"),
            final,
        )

    def _execute_tool_calls_once(
        self,
        *,
        user_input: str,
        session_id: str,
        context: ExecutionContext,
        messages: list[LLMMessage],
        turn_index: int,
        exchange_index: int,
        tool_calls_used: int,
        assistant_message: LLMMessage,
        max_tool_calls: int,
        start_tool_call_index: int = 0,
        existing_tool_messages: list[LLMMessage] | None = None,
        existing_tool_statuses: list[ToolExecutionStatus] | None = None,
        existing_tool_names: list[str] | None = None,
        reuse_exchange_index: bool = False,
        pending_metadata_extra: dict[str, Any] | None = None,
        trace: RunTrace | None = None,
    ) -> ToolExecutionStepResult:
        tool_messages = list(existing_tool_messages or [])
        tool_statuses = list(existing_tool_statuses or [])
        tool_names = list(existing_tool_names or [])
        tool_budget_exhausted = False
        tool_capacity_reason: str | None = None
        current_exchange_index = exchange_index if reuse_exchange_index else exchange_index + 1
        effective_pending_metadata_extra = dict(pending_metadata_extra or {})
        if trace is not None:
            effective_pending_metadata_extra["run_trace_id"] = trace.run_id

        remaining_tool_calls = assistant_message.tool_calls[start_tool_call_index:]
        for relative_offset, tc in enumerate(remaining_tool_calls):
            tool_call_offset = start_tool_call_index + relative_offset
            # The live provider transcript keeps growing inside the loop, but
            # persisted storage records each tool phase as an atomic
            # tool-exchange block once execution completes.
            artifact_runtime = active_tool_artifact_runtime()
            if artifact_runtime is None:
                raise RuntimeError("Tool artifact runtime is required during tool execution")
            is_internal = artifact_runtime.is_internal_tool(tc.name) or tc.name == EVIDENCE_TOOL_NAME
            if tool_capacity_reason is not None:
                tool_messages.append(LLMMessage(role="tool", tool_call_id=tc.id, content="Tool call skipped: context capacity reached."))
                messages.append(tool_messages[-1])
                tool_names.append(tc.name)
                tool_statuses.append("budget_exhausted")
                self.session_manager.append_tool_history(self._build_tool_history_item(
                    tool_name=tc.name, arguments={}, tool_content=tool_messages[-1].content, status="budget_exhausted",
                ))
                continue
            if not is_internal and tool_calls_used >= max_tool_calls:
                logger.error("Tool-call budget exhausted before executing remaining tool calls")
                tool_budget_exhausted = True
                self._record_trace_event(
                    trace,
                    event_type="tool_budget_exhausted",
                    summary="Tool-call budget exhausted before executing remaining tool calls",
                    payload={"tool_calls_used": tool_calls_used, "max_tool_calls": max_tool_calls},
                )
                self._append_budget_exhausted_tool_messages(
                    messages=messages,
                    tool_calls=[tc],
                    tool_messages=tool_messages,
                    tool_names=tool_names,
                    tool_statuses=tool_statuses,
                    trace=trace,
                )
                continue

            if not is_internal:
                tool_calls_used += 1
            tool_names.append(tc.name)
            logger.info(
                "Executing tool call",
                extra={"tool_name": tc.name, "tool_call_index": tool_calls_used},
            )
            self._record_trace_event(
                trace,
                event_type="tool_call_started",
                summary=f"Tool call started: {tc.name}",
                payload={
                    "tool_name": tc.name,
                    "tool_call_index": tool_calls_used,
                    "arguments_length": len(tc.arguments_json or ""),
                },
                related_tool_call_id=tc.id,
            )

            def content_fits(
                content: str, call_id: str = tc.id,
                trailing: tuple[Any, ...] = tuple(remaining_tool_calls[relative_offset + 1:]),
            ) -> bool:
                return self._artifact_read_content_fits(
                    messages=messages, tool_call_id=call_id, content=content,
                    trailing_tool_calls=list(trailing), user_input=user_input,
                    pending_metadata=effective_pending_metadata_extra,
                )

            dispatched = dispatch_tool(
                registry=self.registry, policy=self.policy_engine, context=context, name=tc.name, call_id=tc.id,
                arguments_json=tc.arguments_json, content_fits=content_fits if is_internal else None,
                ordinal=f"{turn_index}/{current_exchange_index}/{tool_call_offset}",
            )
            result = dispatched.result
            arguments = dispatched.arguments
            tool_content = result.content
            tool_status = dispatched.status
            if result.metadata.get("artifact_read_context_exhausted") is True:
                tool_capacity_reason = "llm_context_exhausted"
                tool_budget_exhausted = True
            elif result.metadata.get("artifact_read_budget_exhausted") is True:
                tool_capacity_reason = "artifact_read_budget_exhausted"
                tool_budget_exhausted = True
            elif result.metadata.get("evidence_read_budget_exhausted") is True:
                tool_capacity_reason = "evidence_read_budget_exhausted"
                tool_budget_exhausted = True
            if result.pending:
                pending_id = result.pending_id or self._build_pending_id(
                    session_id=session_id, turn_index=turn_index, exchange_index=current_exchange_index, tool_call_id=tc.id,
                )
                self.session_manager.append_tool_history({
                    **self._build_tool_history_item(
                        tool_name=tc.name, arguments=arguments, tool_content=tool_content, status="pending",
                    ),
                    **dispatched.diagnostics(),
                    "tool_call_id": tc.id,
                })
                self._persist_pending_turn(
                    pending_id=pending_id, user_input=user_input, messages=messages, turn_index=turn_index,
                    exchange_index=current_exchange_index, tool_calls_used=tool_calls_used,
                    assistant_message=assistant_message, tool_call_id=tc.id, tool_name=tc.name,
                    arguments=arguments, result_metadata=result.metadata, tool_messages=tool_messages,
                    tool_statuses=tool_statuses + ["pending"], tool_names=tool_names,
                    next_tool_call_index=tool_call_offset + 1,
                    pending_metadata_extra={**effective_pending_metadata_extra, "operation_id": dispatched.operation_id},
                )
                self._record_trace_event(
                    trace, event_type="tool_call_pending", summary=f"Tool call pending: {tc.name}",
                    payload={"tool_name": tc.name, "pending_id": pending_id, "content_length": len(tool_content)},
                    related_tool_call_id=tc.id,
                )
                return ToolExecutionStepResult(
                    messages=messages, tool_messages=tool_messages, exchange_index=current_exchange_index,
                    tool_calls_used=tool_calls_used, tool_statuses=tool_statuses + ["pending"], tool_names=tool_names,
                    pending_result=AgentTurnResult(
                        status="pending_tool_result", content=tool_content, pending_id=pending_id,
                        tool_name=tc.name, tool_arguments=arguments,
                        metadata={**result.metadata, "tool_calls_used": tool_calls_used},
                    ),
                )

            tool_message = (
                artifact_runtime.externalize(
                    tool_name=tc.name,
                    content=tool_content,
                    tool_call_id=tc.id,
                    status=tool_status,
                    metadata={**result.metadata, **dispatched.diagnostics()},
                )
                if not is_internal
                else LLMMessage(role="tool", tool_call_id=tc.id, content=tool_content, metadata=result.metadata)
            )
            messages.append(tool_message)
            tool_messages.append(tool_message)
            tool_statuses.append(tool_status)
            history_item = self._build_tool_history_item(
                tool_name=tc.name,
                arguments=arguments,
                tool_content=tool_content,
                status=tool_status,
            )
            history_item.update(dispatched.diagnostics())
            history_item["tool_call_id"] = tc.id
            history_item["tool_kind"] = "runtime" if is_internal else "application"
            if result.metadata:
                history_item["tool_metadata"] = result.metadata
            descriptor = artifact_descriptor_from_message(tool_message)
            if descriptor is not None:
                history_item["artifact_id"] = descriptor.artifact_id
            if not is_internal:
                evidence = record_tool_evidence(
                    tool_name=tc.name, tool_call_id=tc.id, status=tool_status, content=tool_content,
                    artifact_id=history_item.get("artifact_id"), arguments=arguments, operation_id=dispatched.operation_id,
                    scope_fingerprint=context.scope_fingerprint(),
                    environment_revision=context.environment_revision(result.metadata),
                )
                if evidence is not None:
                    history_item["evidence_id"] = evidence.evidence_id
            self.session_manager.append_tool_history(history_item)
            self._record_trace_event(
                trace,
                event_type="tool_call_completed",
                summary=f"Tool call completed: {tc.name}",
                payload={
                    "tool_name": tc.name,
                    "status": tool_status,
                    "content_length": len(tool_content),
                },
                related_tool_call_id=tc.id,
            )

        self._persist_tool_exchange_once(
            turn_index=turn_index,
            exchange_index=current_exchange_index,
            assistant_message=assistant_message,
            tool_messages=tool_messages,
            tool_names=tool_names,
            tool_statuses=tool_statuses,
        )
        self._record_trace_event(
            trace,
            event_type="tool_exchange_completed",
            summary="Tool exchange persisted",
            payload={
                "exchange_index": current_exchange_index,
                "tool_names": list(tool_names),
                "tool_statuses": list(tool_statuses),
                "budget_exhausted": tool_budget_exhausted,
            },
        )
        return ToolExecutionStepResult(
            messages=messages,
            tool_messages=tool_messages,
            exchange_index=current_exchange_index,
            tool_calls_used=tool_calls_used,
            budget_exhausted=tool_budget_exhausted,
            finalization_reason=tool_capacity_reason,
            tool_statuses=tool_statuses,
            tool_names=tool_names,
        )

    def _handle_pending_tool_result_once(
        self,
        *,
        pending: dict[str, Any],
        tool_content: str,
        ok: bool,
        trace: RunTrace | None = None,
    ) -> PendingResumeState | AgentTurnResult:
        raw_messages = pending.get("messages")
        if not isinstance(raw_messages, list):
            return AgentTurnResult(status="completed", content="Pending agent turn is corrupt: missing messages.")

        messages = [LLMMessage.from_history_dict(item) for item in raw_messages if isinstance(item, dict)]
        objective = str(pending.get("user_input") or "")
        if not any(message.semantic_role == "objective" and message.content == objective for message in messages):
            messages.insert(
                next((index for index, message in enumerate(messages) if message.role != "system"), len(messages)),
                LLMMessage(role="user", content=objective, semantic_role="objective"),
            )
        tool_call_id = pending.get("tool_call_id")
        if not isinstance(tool_call_id, str) or not tool_call_id:
            return AgentTurnResult(status="completed", content="Pending agent turn is corrupt: missing tool call id.")

        pending_tool_name = str(pending.get("tool_name") or "unknown")
        artifact_runtime = active_tool_artifact_runtime()
        if artifact_runtime is None:
            raise RuntimeError("Tool artifact runtime is required while resuming tool execution")
        tool_message = artifact_runtime.externalize(
            tool_name=pending_tool_name,
            content=tool_content,
            tool_call_id=tool_call_id,
            status="ok" if ok else "tool_error",
            metadata={"status": "ok" if ok else "tool_error", "pending_result": True},
        )
        messages.append(tool_message)

        turn_index = pending.get("turn_index")
        exchange_index = pending.get("exchange_index")
        tool_calls_used = pending.get("tool_calls_used")
        if (
            not isinstance(turn_index, int)
            or not isinstance(exchange_index, int)
            or not isinstance(tool_calls_used, int)
        ):
            return AgentTurnResult(status="completed", content="Pending agent turn is corrupt: invalid turn counters.")

        raw_tool_messages = pending.get("tool_messages")
        previous_tool_messages = (
            [LLMMessage.from_history_dict(item) for item in raw_tool_messages if isinstance(item, dict)]
            if isinstance(raw_tool_messages, list)
            else []
        )
        persisted_tool_messages = [*previous_tool_messages, tool_message]
        pending_arguments = pending.get("arguments")
        descriptor = artifact_descriptor_from_message(tool_message)
        operation_id = pending.get("operation_id")
        context = ExecutionContext.from_run_context(context=self._active_run_context(), settings=self.settings)
        record_tool_evidence(
            tool_name=pending_tool_name, tool_call_id=tool_call_id, status="ok" if ok else "tool_error",
            content=tool_content, artifact_id=descriptor.artifact_id if descriptor else None,
            arguments=pending_arguments if isinstance(pending_arguments, dict) else None,
            operation_id=operation_id if isinstance(operation_id, str) else None,
            scope_fingerprint=context.scope_fingerprint(), environment_revision=context.environment_revision(),
        )
        record_execution_event(
            "tool.completed",
            {"tool_name": pending_tool_name, "tool_call_id": tool_call_id, "status": "ok" if ok else "tool_error",
             "operation_id": operation_id, "external": True},
            correlation_id=operation_id if isinstance(operation_id, str) else None,
        )
        self.session_manager.append_tool_history(
            self._build_tool_history_item(
                tool_name=pending_tool_name,
                arguments=dict(pending_arguments) if isinstance(pending_arguments, dict) else {},
                tool_content=tool_content,
                status="ok" if ok else "tool_error",
            )
        )
        self._record_trace_event(
            trace,
            event_type="pending_tool_result_persisted",
            summary="Pending tool result persisted",
            payload={
                "tool_name": str(pending.get("tool_name") or "unknown"),
                "status": "ok" if ok else "tool_error",
                "content_length": len(tool_content),
            },
            related_tool_call_id=tool_call_id,
        )
        resolved_status: ToolExecutionStatus = "ok" if ok else "tool_error"
        raw_tool_statuses = pending.get("tool_statuses")
        tool_statuses: list[ToolExecutionStatus] = []
        if isinstance(raw_tool_statuses, list):
            valid_statuses = {
                "ok",
                "pending",
                "tool_error",
                "policy_denied",
                "invalid_arguments",
                "execution_failed",
                "budget_exhausted", "unknown_tool", "constraint_failed", "transient_failure",
                "permanent_failure", "timeout", "cancelled", "ambiguous_effect",
            }
            tool_statuses = [status for status in raw_tool_statuses if status in valid_statuses]
        if tool_statuses and tool_statuses[-1] == "pending":
            tool_statuses[-1] = resolved_status
        else:
            tool_statuses.append(resolved_status)
        raw_tool_names = pending.get("tool_names")
        tool_names = (
            [name for name in raw_tool_names if isinstance(name, str)] if isinstance(raw_tool_names, list) else []
        )
        if not tool_names:
            tool_names.append(str(pending.get("tool_name") or "unknown"))
        return PendingResumeState(
            user_input=str(pending.get("user_input") or ""),
            messages=messages,
            turn_index=turn_index,
            exchange_index=exchange_index,
            tool_calls_used=tool_calls_used,
            tool_messages=persisted_tool_messages,
            tool_status=resolved_status,
            tool_statuses=tool_statuses,
            tool_names=tool_names,
            pending_payload=dict(pending),
        )

    def _continue_pending_tool_exchange(
        self,
        *,
        pending: PendingResumeState,
        session_id: str,
        context: ExecutionContext,
        trace: RunTrace | None,
    ) -> ToolExecutionStepResult:
        assistant_payload = pending.pending_payload.get("assistant_message")
        assistant_message = (
            LLMMessage.from_history_dict(assistant_payload)
            if isinstance(assistant_payload, dict)
            else LLMMessage(role="assistant", content="")
        )
        next_tool_call_index = pending.pending_payload.get("next_tool_call_index")
        if not isinstance(next_tool_call_index, int):
            resolved_tool_call_id = pending.pending_payload.get("tool_call_id")
            resolved_index = next(
                (
                    index
                    for index, tool_call in enumerate(assistant_message.tool_calls)
                    if tool_call.id == resolved_tool_call_id
                ),
                len(assistant_message.tool_calls) - 1,
            )
            next_tool_call_index = resolved_index + 1

        if next_tool_call_index < len(assistant_message.tool_calls):
            pending_metadata_extra: dict[str, Any] = {
                key: pending.pending_payload[key]
                for key in ("mode", "run_options", "investigation_state", "iterations_used", "no_progress_iterations", "agent_graph_checkpoint")
                if key in pending.pending_payload
            }
            return self._execute_tool_calls_once(
                user_input=pending.user_input,
                session_id=session_id,
                context=context,
                messages=pending.messages,
                turn_index=pending.turn_index,
                exchange_index=pending.exchange_index,
                tool_calls_used=pending.tool_calls_used,
                assistant_message=assistant_message,
                max_tool_calls=min(
                    self._run_options_from_pending(pending.pending_payload).max_tool_calls,
                    self.settings.max_tool_calls_per_turn,
                ),
                start_tool_call_index=next_tool_call_index,
                existing_tool_messages=pending.tool_messages,
                existing_tool_statuses=pending.tool_statuses,
                existing_tool_names=pending.tool_names,
                reuse_exchange_index=True,
                pending_metadata_extra=pending_metadata_extra or None,
                trace=trace,
            )

        self._persist_tool_exchange_once(
            turn_index=pending.turn_index,
            exchange_index=pending.exchange_index,
            assistant_message=assistant_message,
            tool_messages=pending.tool_messages,
            tool_names=pending.tool_names,
            tool_statuses=pending.tool_statuses,
        )
        return ToolExecutionStepResult(
            messages=pending.messages,
            tool_messages=pending.tool_messages,
            exchange_index=pending.exchange_index,
            tool_calls_used=pending.tool_calls_used,
            tool_statuses=pending.tool_statuses,
            tool_names=pending.tool_names,
        )

    def _run_options_from_pending(self, pending: dict[str, Any]) -> RunOptions:
        raw_options = pending.get("run_options")
        if isinstance(raw_options, dict):
            allowed_keys = set(RunOptions.__dataclass_fields__.keys())
            try:
                return RunOptions(**{key: value for key, value in raw_options.items() if key in allowed_keys})
            except (TypeError, ValueError):
                logger.warning("Pending investigation run options were invalid; falling back to mode defaults")

        mode = pending.get("mode")
        if mode == "deep_investigate":
            return RunOptions.deep_investigate()
        if mode == "investigate":
            return RunOptions.investigate(require_initial_plan=False)
        return RunOptions.direct(max_tool_calls=self.settings.max_tool_calls_per_turn)

    def _provider_accepts_options(self, method_name: str) -> bool:
        method = getattr(self.provider, method_name)
        try:
            parameters = signature(method).parameters.values()
        except (TypeError, ValueError):
            return True
        return any(parameter.kind == Parameter.VAR_KEYWORD or parameter.name == "options" for parameter in parameters)

    def _tool_history_delta(self, *, start_count: int) -> int:
        history = self.session_manager.get_state().get("tool_history", [])
        if not isinstance(history, list):
            return 0
        return sum(
            1
            for item in history[start_count:]
            if isinstance(item, dict) and item.get("tool_kind", "application") != "runtime"
        )

    @contextmanager
    def _run_scope(self, context: RunContext, expires: float | None, options: RunOptions) -> Iterator[None]:
        assert context.run_id is not None
        deadline = monotonic() + expires - time() if expires is not None else None
        token = self._deadline_timestamp.set(expires)
        memory_token = self._memory_options.set(options)
        status_token = self._memory_status.set({})
        try:
            with (
                execution_journal_scope(
                    self.journal, namespace_id=context.namespace_id, run_id=context.run_id,
                    evidence_policy=self.evidence_policy,
                ),
                provider_deadline_scope(deadline),
                model_continuation_scope(),
            ):
                yield
        finally:
            self._memory_status.reset(status_token)
            self._memory_options.reset(memory_token)
            self._deadline_timestamp.reset(token)

    def _evaluate_conversation_candidate(
        self, *, objective: str, content: str, messages: list[LLMMessage], tool_calls_used: int,
        partial: bool = False, output: dict[str, Any] | None = None,
        contract: StructuredOutputContract | None = None,
    ) -> tuple[dict[str, Any], LLMMessage | None]:
        metadata = evaluate_candidate(
            policy=self.acceptance, objective=objective, content=content, output=output, contract=contract,
            context=self._active_run_context(),
            execution_state={"tool_calls_used": tool_calls_used}, partial=partial,
        )
        feedback = None
        if (
            self.acceptance is not None
            and metadata["acceptance"]["verdict"] == "rejected"
            and sum(bool(message.metadata.get("acceptance_feedback")) for message in messages)
            < self.acceptance.max_repairs
        ):
            feedback = repair_feedback(metadata)
        return metadata, feedback

    def _continue_turn(
        self,
        *,
        user_input: str,
        session_id: str,
        context: ExecutionContext,
        messages: list[LLMMessage],
        turn_index: int,
        tool_calls_used: int,
        exchange_index: int,
        options: RunOptions,
        trace: RunTrace | None = None,
        resume_tool_step: ToolExecutionStepResult | None = None,
    ) -> AgentTurnResult:
        state = self._direct_turn_nodes.initial_state(
            user_input=user_input,
            session_id=session_id,
            context=context,
            messages=messages,
            turn_index=turn_index,
            tool_calls_used=tool_calls_used,
            exchange_index=exchange_index,
            trace=trace,
            options=options,
            resume_tool_step=resume_tool_step,
        )
        return self._direct_turn_kernel.run(state)
