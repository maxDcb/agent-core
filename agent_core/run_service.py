from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from time import monotonic, time
from typing import Any
from uuid import uuid4

from agent_core.acceptance import AcceptancePolicy
from agent_core.context_planner import LLMContextPlanner, llm_context_scope
from agent_core.evidence import EvidenceLedger, EvidencePolicy, record_tool_evidence
from agent_core.execution_context import ExecutionContext
from agent_core.execution_journal import (
    ExecutionJournal,
    SqliteExecutionJournal,
    execution_journal_scope,
    record_execution_event,
)
from agent_core.llm.base import BaseLLMProvider, LLMCallRecord
from agent_core.llm_budget import (
    LLMBudgetController,
    check_provider_deadline,
    llm_budget_scope,
    provider_deadline_scope,
)
from agent_core.logging_utils import safe_preview
from agent_core.memory.committer import TurnMemorySynthesisInput
from agent_core.memory.deferred import DeferredMemory
from agent_core.memory.journal import TurnMemory
from agent_core.memory.task import TaskMemory, binding
from agent_core.policy_engine import PolicyEngine
from agent_core.run_context import RunContext
from agent_core.run_models import (
    AgentRunAttempt,
    AgentRunError,
    AgentRunResult,
    AgentRunState,
    RunCheckpoint,
)
from agent_core.run_store import RunStore
from agent_core.settings import CoreSettings
from agent_core.structured_investigation import StructuredInvestigationRunner
from agent_core.structured_tasks import (
    StructuredTaskCheckpoint,
    StructuredTaskRecoveryError,
    StructuredTaskResult,
    StructuredTaskRunner,
    StructuredTaskSpec,
)
from agent_core.tool_artifacts import (
    ArtifactStore,
    ToolArtifactRuntime,
    ToolArtifactUsage,
    artifact_descriptor_from_message,
)
from agent_core.tool_registry import ToolRegistry
from agent_core.types import ToolExecutionStatus, ToolResult


class AgentRunService:
    """Persisted autonomous run service with lossless checkpoint recovery."""

    def __init__(
        self,
        *,
        settings: CoreSettings,
        provider: BaseLLMProvider,
        tool_registry: ToolRegistry,
        policy_engine: PolicyEngine,
        run_store: RunStore,
        artifact_store: ArtifactStore | None = None,
        acceptance: AcceptancePolicy | None = None,
        journal: ExecutionJournal | None = None,
        evidence_policy: EvidencePolicy | None = None,
        memory_provider: BaseLLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.acceptance_fingerprint = acceptance.fingerprint() if acceptance else None
        self.run_store = run_store
        directory = Path(getattr(run_store, "root_directory", settings.session_file.parent))
        self.journal = journal or SqliteExecutionJournal(directory / "execution.sqlite3")
        self.evidence = EvidenceLedger(self.journal)
        self.evidence_policy = evidence_policy
        self.executor = StructuredTaskRunner(
            settings=settings,
            provider=provider,
            tool_registry=tool_registry,
            policy_engine=policy_engine,
            artifact_store=artifact_store,
            acceptance=acceptance,
            memory_provider=memory_provider,
        )
        self.investigation_executor = StructuredInvestigationRunner(
            settings=settings,
            provider=provider,
            tool_registry=tool_registry,
            policy_engine=policy_engine,
            artifact_store=self.executor.artifact_store,
            acceptance=acceptance,
            memory_provider=memory_provider,
        )
        self._deferred = DeferredMemory(self.executor.memory_committer, self.journal) if settings.memory_async else None
        self.executor._defer_memory = self.investigation_executor._defer_memory = self._deferred is not None

    def wait_for_memory(self, timeout: float | None = None) -> list[dict[str, Any]]:
        """Drain reports for refinements, whose costs are separate from the returned run."""
        return self._deferred.wait(timeout) if self._deferred else []

    def close(self) -> None:
        if self._deferred:
            self._deferred.close()

    def _executor_for(self, spec: StructuredTaskSpec) -> StructuredTaskRunner:
        return self.investigation_executor if spec.investigation else self.executor

    def execute(
        self,
        *,
        spec: StructuredTaskSpec,
        context: RunContext,
        run_id: str | None = None,
        on_started: Callable[[str], None] | None = None,
    ) -> AgentRunResult:
        resolved_run_id = (run_id or context.run_id or f"run-{uuid4().hex}").strip()
        bound_context = context.with_run_id(resolved_run_id)
        with ExitStack() as after_run, self.run_store.acquire_execution(
            namespace_id=bound_context.namespace_id,
            run_id=resolved_run_id,
        ):
            existing = self.run_store.load(namespace_id=bound_context.namespace_id, run_id=resolved_run_id)
            if existing is not None:
                self._validate_binding(state=existing, spec=spec, context=bound_context)
                if not self._checkpoint_matches_spec(state=existing, spec=spec):
                    raise ValueError(f"Run id is already bound to a different specification: {resolved_run_id}")
                if existing.result is not None and existing.status in {
                    "pending",
                    "completed",
                    "failed",
                    "cancelled",
                    "blocked",
                }:
                    return existing.result
                raise RuntimeError(f"Run already exists in non-terminal state: {resolved_run_id} ({existing.status})")

            state = AgentRunState(
                run_id=resolved_run_id,
                strategy="structured",
                spec_id=spec.task_id,
                options_fingerprint=spec.fingerprint(),
                acceptance_fingerprint=self.acceptance_fingerprint,
                context=bound_context,
            )
            self.run_store.create(state)
            if on_started is not None:
                on_started(resolved_run_id)
            return self._start_or_resume_locked(state=state, spec=spec, resume_checkpoint=None, after_run=after_run)

    def continue_run(
        self,
        *,
        source_run_id: str,
        instruction: str,
        spec: StructuredTaskSpec,
        context: RunContext,
        run_id: str | None = None,
        on_started: Callable[[str], None] | None = None,
    ) -> AgentRunResult:
        """Create a new structured run that continues a completed run's task history."""
        source_run_id = source_run_id.strip()
        instruction = instruction.strip()
        if not source_run_id or not instruction:
            raise ValueError("Continuation requires a source run and a new instruction")
        resolved_run_id = (run_id or context.run_id or f"run-{uuid4().hex}").strip()
        if resolved_run_id == source_run_id:
            raise ValueError("A continuation must use a new run id")
        bound_context = context.with_run_id(resolved_run_id)
        instruction_hash = hashlib.sha256(instruction.encode("utf-8")).hexdigest()
        with ExitStack() as after_run, self.run_store.acquire_execution(
            namespace_id=bound_context.namespace_id, run_id=resolved_run_id,
        ):
            existing = self.run_store.load(namespace_id=bound_context.namespace_id, run_id=resolved_run_id)
            if existing is not None:
                self._validate_binding(state=existing, spec=spec, context=bound_context)
                if (
                    existing.continued_from_run_id != source_run_id
                    or existing.continuation_instruction_hash != instruction_hash
                    or not self._checkpoint_matches_spec(state=existing, spec=spec)
                ):
                    raise ValueError(f"Run id is already bound to a different continuation: {resolved_run_id}")
                if existing.result is not None and existing.status in {"pending", "completed", "failed", "cancelled", "blocked"}:
                    return existing.result
                checkpoint = self._continuation_checkpoint_from_state(existing)
                if existing.status in {"running", "pending"}:
                    self._mark_active_attempt_interrupted(existing)
                    existing.transition("interrupted")
                    self.run_store.save(existing)
                return self._start_or_resume_locked(state=existing, spec=spec, resume_checkpoint=checkpoint, after_run=after_run)

            source = self.run_store.load(namespace_id=bound_context.namespace_id, run_id=source_run_id)
            if source is None:
                raise KeyError(f"Unknown source run: {source_run_id}")
            if source.status != "completed" or source.result is None:
                raise ValueError("Only a completed run can be continued")
            if (
                source.strategy != "structured"
                or source.context.parent_id != bound_context.parent_id
                or source.context.thread_id != bound_context.thread_id
            ):
                raise ValueError("Continuation must stay within the source structured task's parent and thread")
            if source.context.scope != bound_context.scope:
                raise ValueError("Continuation cannot change the source execution scope")
            source_checkpoint = self._continuation_checkpoint_from_state(source)
            memory = source_checkpoint.task_memory
            original = ExecutionContext.from_run_context(context=source.context, settings=self.settings)
            if memory is not None:
                if memory.binding != binding(original, source.acceptance_fingerprint):
                    raise ValueError("Source memory does not match the stored run or effective execution scope")
                if (
                    memory.validation.get("outcome") != source.result.outcome
                    or memory.validation.get("candidate_id") != source.result.metadata.get("candidate_id")
                ):
                    raise ValueError("Source memory does not match the completed result")
            elif source_checkpoint.candidate_record is not None:
                # Schema 7 predates task records. Recover only the bound final candidate,
                # never its unlabelled, potentially multi-generation tool transcript.
                source_checkpoint.task_memory = TaskMemory.from_result(
                    source.result, original, source.acceptance_fingerprint,
                )
                for message in source_checkpoint.messages[:-1]:
                    message.semantic_role = "history"
            execution_context = ExecutionContext.from_run_context(context=bound_context, settings=self.settings)
            checkpoint = self._executor_for(spec).continuation_checkpoint(
                spec=spec, context=execution_context, source=source_checkpoint, instruction=instruction,
            )
            state = AgentRunState(
                run_id=resolved_run_id,
                strategy="structured",
                spec_id=spec.task_id,
                options_fingerprint=spec.fingerprint(),
                acceptance_fingerprint=self.acceptance_fingerprint,
                context=bound_context,
                checkpoint=RunCheckpoint(kind="structured_task", sequence=checkpoint.sequence, payload=checkpoint.to_dict()),
                continued_from_run_id=source_run_id,
                continuation_instruction_hash=instruction_hash,
            )
            self.run_store.create(state)
            if on_started is not None:
                on_started(resolved_run_id)
            return self._start_or_resume_locked(state=state, spec=spec, resume_checkpoint=checkpoint, after_run=after_run)

    @staticmethod
    def _continuation_checkpoint_from_state(state: AgentRunState) -> StructuredTaskCheckpoint:
        checkpoint = state.checkpoint
        if checkpoint is None or checkpoint.kind != "structured_task":
            raise ValueError("Run has no structured checkpoint")
        structured = StructuredTaskCheckpoint.from_dict(checkpoint.payload)
        if structured is None:
            raise ValueError("Run has an invalid structured checkpoint")
        return structured

    def resume(
        self,
        *,
        spec: StructuredTaskSpec,
        context: RunContext,
        run_id: str,
    ) -> AgentRunResult:
        resolved_run_id = run_id.strip()
        bound_context = context.with_run_id(resolved_run_id)
        with ExitStack() as after_run, self.run_store.acquire_execution(
            namespace_id=bound_context.namespace_id,
            run_id=resolved_run_id,
        ):
            state = self.run_store.load(namespace_id=bound_context.namespace_id, run_id=resolved_run_id)
            if state is None:
                raise KeyError(f"Unknown run: {resolved_run_id}")
            self._validate_binding(state=state, spec=spec, context=bound_context)
            if not self._checkpoint_matches_spec(state=state, spec=spec):
                if state.status in {"created", "completed", "failed", "cancelled", "pending"}:
                    raise ValueError("Run id is already bound to a different specification")
                return self._block_recovery(
                    state=state,
                    kind="spec_mismatch",
                    message="The structured task specification does not match the persisted run checkpoint.",
                )
            if state.result is not None and state.status in {"pending", "completed", "failed", "cancelled", "blocked"}:
                return state.result

            if state.status in {"running", "pending"}:
                self._mark_active_attempt_interrupted(state)
                state.transition("interrupted")
                self.run_store.save(state)

            resume_checkpoint: StructuredTaskCheckpoint | None = None
            if state.checkpoint is not None:
                if state.checkpoint.kind != "structured_task":
                    return self._block_recovery(
                        state=state,
                        kind="invalid_checkpoint_kind",
                        message="Run checkpoint is not a structured-task checkpoint.",
                    )
                resume_checkpoint = StructuredTaskCheckpoint.from_dict(state.checkpoint.payload)
                if resume_checkpoint is None:
                    return self._block_recovery(
                        state=state,
                        kind="invalid_checkpoint",
                        message="Run checkpoint is invalid or uses an unsupported schema version.",
                    )
            elif state.status != "created":
                return self._block_recovery(
                    state=state,
                    kind="missing_checkpoint",
                    message="Interrupted run has no checkpoint from which it can safely resume.",
                )

            return self._start_or_resume_locked(
                after_run=after_run,
                state=state,
                spec=spec,
                resume_checkpoint=resume_checkpoint,
            )

    def get(self, *, namespace_id: str, run_id: str) -> AgentRunState | None:
        return self.run_store.load(namespace_id=namespace_id, run_id=run_id)

    def list(self, *, namespace_id: str, parent_id: str | None = None) -> list[AgentRunState]:
        return self.run_store.list(namespace_id=namespace_id, parent_id=parent_id)

    def resolve_ambiguous_tool(
        self,
        *,
        spec: StructuredTaskSpec,
        context: RunContext,
        run_id: str,
        tool_call_id: str,
        result: ToolResult,
    ) -> AgentRunResult:
        """Resume a blocked run after the host reconciles an ambiguous tool effect."""

        resolved_run_id = run_id.strip()
        bound_context = context.with_run_id(resolved_run_id)
        with ExitStack() as after_run, self.run_store.acquire_execution(
            namespace_id=bound_context.namespace_id,
            run_id=resolved_run_id,
        ):
            state = self.run_store.load(namespace_id=bound_context.namespace_id, run_id=resolved_run_id)
            if state is None:
                raise KeyError(f"Unknown run: {resolved_run_id}")
            self._validate_binding(state=state, spec=spec, context=bound_context)
            if state.status != "blocked" or state.error is None or state.error.kind != "ambiguous_tool_execution":
                raise ValueError(f"Run is not blocked on an ambiguous tool execution: {resolved_run_id}")
            if state.checkpoint is None or state.checkpoint.kind != "structured_task":
                raise ValueError("Blocked run has no structured-task checkpoint")
            checkpoint = StructuredTaskCheckpoint.from_dict(state.checkpoint.payload)
            if checkpoint is None or checkpoint.spec_fingerprint != spec.fingerprint():
                raise ValueError("Blocked run checkpoint does not match the supplied specification")
            pending_index = checkpoint.next_tool_call_index
            if pending_index >= len(checkpoint.pending_tool_calls):
                raise ValueError("Blocked run has no pending tool call to reconcile")
            pending = checkpoint.pending_tool_calls[pending_index]
            if pending.tool_call_id != tool_call_id or pending.status != "running":
                raise ValueError(f"Tool call is not the ambiguous execution recorded by the run: {tool_call_id}")

            self._commit_external_tool_result(
                state=state, checkpoint=checkpoint, tool_call_id=tool_call_id,
                result=result, reconciled=True,
            )
            return self._start_or_resume_locked(
                after_run=after_run,
                state=state,
                spec=spec,
                resume_checkpoint=checkpoint,
            )

    def resume_pending_tool(
        self,
        *,
        spec: StructuredTaskSpec,
        context: RunContext,
        run_id: str,
        pending_id: str,
        tool_content: str,
        ok: bool = True,
    ) -> AgentRunResult:
        """Inject an external result into a deliberately pending structured tool call."""

        resolved_run_id = run_id.strip()
        bound_context = context.with_run_id(resolved_run_id)
        with ExitStack() as after_run, self.run_store.acquire_execution(
            namespace_id=bound_context.namespace_id, run_id=resolved_run_id,
        ):
            state = self.run_store.load(namespace_id=bound_context.namespace_id, run_id=resolved_run_id)
            if state is None:
                raise KeyError(f"Unknown run: {resolved_run_id}")
            self._validate_binding(state=state, spec=spec, context=bound_context)
            if not self._checkpoint_matches_spec(state=state, spec=spec):
                raise ValueError("Pending run checkpoint does not match the supplied specification")
            if state.result is not None and state.status in {"completed", "failed", "cancelled", "blocked"}:
                return state.result
            if state.status != "pending" or state.checkpoint is None or state.checkpoint.kind != "structured_task":
                raise ValueError(f"Run is not pending a structured tool result: {resolved_run_id}")
            checkpoint = StructuredTaskCheckpoint.from_dict(state.checkpoint.payload)
            if checkpoint is None or checkpoint.phase != "tools":
                raise ValueError("Pending run has no valid structured-task checkpoint")
            index = checkpoint.next_tool_call_index
            if index >= len(checkpoint.pending_tool_calls):
                raise ValueError("Pending run has no tool call to resume")
            pending = checkpoint.pending_tool_calls[index]
            if pending.status != "pending" or pending.pending_id != pending_id:
                raise ValueError(f"Pending id does not match the structured tool call: {pending_id}")
            self._commit_external_tool_result(
                state=state, checkpoint=checkpoint, tool_call_id=pending.tool_call_id,
                result=ToolResult(ok=ok, content=tool_content), reconciled=False,
            )
            return self._start_or_resume_locked(state=state, spec=spec, resume_checkpoint=checkpoint, after_run=after_run)

    def _commit_external_tool_result(
        self,
        *,
        state: AgentRunState,
        checkpoint: StructuredTaskCheckpoint,
        tool_call_id: str,
        result: ToolResult,
        reconciled: bool,
    ) -> None:
        context = ExecutionContext.from_run_context(context=state.context, settings=self.settings)
        if checkpoint.task_memory and checkpoint.task_memory.binding != binding(context, self.acceptance_fingerprint):
            raise ValueError("Task memory belongs to a different execution scope")
        pending = checkpoint.pending_tool_calls[checkpoint.next_tool_call_index]
        try:
            loaded_arguments = json.loads(pending.arguments_json or "{}")
            arguments = loaded_arguments if isinstance(loaded_arguments, dict) else {}
        except json.JSONDecodeError:
            arguments = {}
        status: ToolExecutionStatus = "ok" if result.ok else result.failure_status
        artifact_runtime = ToolArtifactRuntime(
            policy=checkpoint.tool_artifact_policy,
            store=self.executor.artifact_store,
            namespace_id=state.context.namespace_id,
            run_id=state.run_id,
            usage=checkpoint.tool_artifact_usage,
        )
        tool_message = artifact_runtime.externalize(
            tool_name=pending.tool_name, content=result.content, tool_call_id=tool_call_id,
            status=status,
            metadata={**result.metadata, "status": status, "reconciled_after_interruption": reconciled},
        )
        checkpoint.messages.append(tool_message)
        checkpoint.tool_artifact_usage = ToolArtifactUsage.from_any(artifact_runtime.usage)
        history_item: dict[str, Any] = {
            "tool_name": pending.tool_name,
            "tool_call_id": tool_call_id,
            "arguments": arguments,
            "status": status,
            "content_preview": safe_preview(result.content, limit=500),
        }
        if reconciled:
            history_item["reconciled_after_interruption"] = True
        descriptor = artifact_descriptor_from_message(tool_message)
        if descriptor is not None:
            history_item["artifact_id"] = descriptor.artifact_id
        operation_id = pending.operation_id or pending.pending_metadata.get("operation_id")
        if isinstance(operation_id, str):
            history_item["operation_id"] = operation_id
        with execution_journal_scope(
            self.journal, namespace_id=state.context.namespace_id, run_id=state.run_id,
            evidence_policy=self.evidence_policy,
        ):
            evidence = record_tool_evidence(
                tool_name=pending.tool_name, tool_call_id=tool_call_id, status=status, content=result.content,
                artifact_id=descriptor.artifact_id if descriptor else None, arguments=arguments,
                operation_id=operation_id if isinstance(operation_id, str) else None,
                scope_fingerprint=context.scope_fingerprint(),
                environment_revision=context.environment_revision(result.metadata),
            )
            if evidence is not None:
                history_item["evidence_id"] = evidence.evidence_id
            record_execution_event(
                "tool.completed",
                {"tool_name": pending.tool_name, "tool_call_id": tool_call_id, "status": status,
                 "operation_id": operation_id, "external": True, "reconciled": reconciled},
                correlation_id=operation_id if isinstance(operation_id, str) else None,
            )
        checkpoint.tool_history.append(history_item)
        pending.status = "completed"
        pending.pending_id = None
        pending.pending_metadata = {}
        checkpoint.next_tool_call_index += 1
        checkpoint.sequence += 1
        state.checkpoint = RunCheckpoint(
            kind="structured_task", sequence=checkpoint.sequence, payload=checkpoint.to_dict(),
        )
        state.result = None
        state.error = None
        self.run_store.save(state)

    def _start_or_resume_locked(
        self,
        *,
        state: AgentRunState,
        spec: StructuredTaskSpec,
        resume_checkpoint: StructuredTaskCheckpoint | None,
        after_run: ExitStack,
    ) -> AgentRunResult:
        starting_new_run = state.status == "created"
        if starting_new_run:
            state.objective_digest = hashlib.sha256(spec.objective.encode()).hexdigest()
        if state.status in {"created", "pending", "interrupted", "blocked"}:
            state.transition("running")
        attempt = AgentRunAttempt(
            attempt_id=f"attempt-{uuid4().hex}",
            resumed_from_sequence=(
                resume_checkpoint.sequence if resume_checkpoint is not None and not starting_new_run else None
            ),
        )
        state.attempts.append(attempt)
        self.run_store.save(state)

        def persist_checkpoint(checkpoint: StructuredTaskCheckpoint) -> None:
            state.checkpoint = RunCheckpoint(
                kind="structured_task",
                sequence=checkpoint.sequence,
                payload=checkpoint.to_dict(),
            )
            self.run_store.save(state)

        with execution_journal_scope(
            self.journal, namespace_id=state.context.namespace_id, run_id=state.run_id,
            attempt_id=attempt.attempt_id, evidence_policy=self.evidence_policy,
        ):
            record_execution_event(
                "run.started" if starting_new_run else "run.resumed",
                {"strategy": "structured_investigation" if spec.investigation else "structured",
                 "checkpoint_sequence": attempt.resumed_from_sequence},
            )
            if starting_new_run:
                record_execution_event(
                    "objective.bound",
                    {"objective_sha256": state.objective_digest,
                     "spec_fingerprint": spec.fingerprint()},
                )
            result = self._execute_attempt(
                state=state, spec=spec, attempt=attempt, resume_checkpoint=resume_checkpoint,
                persist_checkpoint=persist_checkpoint, after_run=after_run,
            )
            record_execution_event(
                "run.pending" if result.status == "pending" else "run.terminated",
                {"status": result.status, "outcome": result.outcome, "reason": result.termination_reason,
                 "candidate_id": result.metadata.get("candidate_id")},
            )
            return result

    def _execute_attempt(
        self, *, state: AgentRunState, spec: StructuredTaskSpec, attempt: AgentRunAttempt,
        resume_checkpoint: StructuredTaskCheckpoint | None,
        persist_checkpoint: Callable[[StructuredTaskCheckpoint], None],
        after_run: ExitStack,
    ) -> AgentRunResult:
        execution_context = ExecutionContext.from_run_context(context=state.context, settings=self.settings)
        executor = self._executor_for(spec)
        active_checkpoint = resume_checkpoint

        def track_checkpoint(checkpoint: StructuredTaskCheckpoint) -> None:
            nonlocal active_checkpoint
            active_checkpoint = checkpoint
            persist_checkpoint(checkpoint)

        try:
            if resume_checkpoint is None:
                task_result = executor.run(
                    spec=spec,
                    context=execution_context,
                    on_checkpoint=track_checkpoint,
                )
            else:
                task_result = executor.resume(
                    spec=spec,
                    context=execution_context,
                    checkpoint=resume_checkpoint,
                    on_checkpoint=track_checkpoint,
                )
        except StructuredTaskRecoveryError as exc:
            attempt.finish("blocked", failure_reason=str(exc))
            return self._block_recovery(
                state=state,
                kind=exc.kind,
                message=str(exc),
                metadata={"tool_call_id": exc.tool_call_id} if exc.tool_call_id else {},
            )
        except Exception as exc:
            checkpoint = StructuredTaskCheckpoint.from_dict(state.checkpoint.payload) if state.checkpoint else None
            if checkpoint is not None and checkpoint.phase == "tools":
                pending = checkpoint.pending_tool_calls[checkpoint.next_tool_call_index:]
                if pending and pending[0].status == "running":
                    return self._block_recovery(
                        state=state,
                        kind="ambiguous_tool_execution",
                        message="Tool dispatch was recorded without a committed result. Reconcile the external effect.",
                        metadata={"tool_call_id": pending[0].tool_call_id, "operation_id": pending[0].operation_id},
                    )
            error = AgentRunError(
                kind="run_execution_error",
                message="Agent run execution failed.",
                detail=str(exc),
            )
            result = AgentRunResult(
                run_id=state.run_id, status="failed", error=error,
                llm_calls=list(active_checkpoint.llm_calls) if active_checkpoint else [],
            )
            state.error = error
            state.result = result
            attempt.finish("failed", failure_reason=error.message)
            state.transition("failed")
            self.run_store.save(state)
            return result

        result = self._commit_task_result(state=state, attempt=attempt, task_result=task_result, spec=spec)
        if task_result._deferred_memory and active_checkpoint and result.status == "completed":
            # Even an immediately completed worker must see the durable result and an unlocked run.
            after_run.callback(
                self._schedule_memory, state.context, active_checkpoint, task_result._deferred_memory,
                result.metadata["memory"]["job_id"],
            )
        return result

    def _schedule_memory(
        self, context: RunContext, checkpoint: StructuredTaskCheckpoint,
        request: TurnMemorySynthesisInput, job_id: str,
    ) -> None:
        if self._deferred is None:
            return
        namespace, run_id = context.namespace_id, request.runtime_context["run_id"]
        sequence = checkpoint.sequence

        def publish(refined: TurnMemory) -> bool:
            with self.run_store.acquire_execution(namespace_id=namespace, run_id=run_id):
                state = self.run_store.load(namespace_id=namespace, run_id=run_id)
                if (
                    state is None or state.status != "completed" or state.context != context
                    or state.checkpoint is None or state.checkpoint.sequence != sequence
                    or state.result is None or state.result.metadata.get("memory", {}).get("job_id") != job_id
                ):
                    return False
                stored = self._continuation_checkpoint_from_state(state)
                memory = stored.task_memory
                if memory is None or memory.status.get("job_id") != job_id or memory.validation != request.validation:
                    return False
                check_provider_deadline()
                memory.refine(refined)
                stored.sequence += 1
                state.checkpoint = RunCheckpoint(kind="structured_task", sequence=stored.sequence, payload=stored.to_dict())
                self.run_store.save(state)
                return True

        budget = checkpoint.llm_budget
        policy = checkpoint.llm_context_policy
        timestamp = checkpoint.deadline_timestamp
        with (
            llm_budget_scope(LLMBudgetController(budget, usage=checkpoint.llm_budget_usage) if budget else None),
            llm_context_scope(LLMContextPlanner(policy) if policy else None),
            provider_deadline_scope(monotonic() + timestamp - time() if timestamp else None),
        ):
            self._deferred.submit(
                request=request, job_id=job_id, namespace=namespace, timeout=self.settings.memory_timeout_seconds,
                publish=publish,
            )

    def _commit_task_result(
        self,
        *,
        state: AgentRunState,
        attempt: AgentRunAttempt,
        task_result: StructuredTaskResult,
        spec: StructuredTaskSpec,
    ) -> AgentRunResult:
        if task_result.pending:
            result = AgentRunResult(
                run_id=state.run_id,
                status="pending",
                raw_content=task_result.raw_content,
                tool_history=list(task_result.tool_history),
                iterations=task_result.iterations,
                tool_calls_used=task_result.tool_calls_used,
                llm_calls=list(task_result.llm_calls),
                metadata={
                    **task_result.metadata,
                    "spec_id": spec.task_id,
                    "pending_id": task_result.pending_id,
                    "tool_name": task_result.pending_tool_name,
                },
            )
            state.result = result
            attempt.finish("pending")
            state.transition("pending")
            self.run_store.save(state)
            return result
        if task_result.ok or task_result.metadata.get("outcome") in {"partial_result", "inconclusive", "needs_input"}:
            result = AgentRunResult(
                run_id=state.run_id,
                status="completed",
                output=task_result.output,
                raw_content=task_result.raw_content,
                tool_history=list(task_result.tool_history),
                iterations=task_result.iterations,
                tool_calls_used=task_result.tool_calls_used,
                llm_calls=list(task_result.llm_calls),
                metadata={**task_result.metadata, "spec_id": spec.task_id},
            )
            state.result = result
            attempt.finish("completed")
            state.transition("completed")
        else:
            error = AgentRunError(
                kind=str(task_result.metadata.get("termination_reason") or "structured_run_failed"),
                message=task_result.failure_reason or "Structured run failed.",
                detail=task_result.raw_content,
            )
            result = AgentRunResult(
                run_id=state.run_id,
                status="failed",
                output=task_result.output,
                raw_content=task_result.raw_content,
                error=error,
                tool_history=list(task_result.tool_history),
                iterations=task_result.iterations,
                tool_calls_used=task_result.tool_calls_used,
                llm_calls=list(task_result.llm_calls),
                metadata={**task_result.metadata, "spec_id": spec.task_id},
            )
            state.error = error
            state.result = result
            attempt.finish("failed", failure_reason=error.message)
            state.transition("failed")
        self.run_store.save(state)
        return result

    def _block_recovery(
        self,
        *,
        state: AgentRunState,
        kind: str,
        message: str,
        metadata: dict[str, object] | None = None,
    ) -> AgentRunResult:
        error = AgentRunError(
            kind=kind,
            message=message,
            retryable=False,
        )
        raw_calls = state.checkpoint.payload.get("llm_calls") if state.checkpoint is not None else None
        result = AgentRunResult(
            run_id=state.run_id,
            status="blocked",
            llm_calls=[
                call for raw in raw_calls if (call := LLMCallRecord.from_dict(raw)) is not None
            ] if isinstance(raw_calls, list) else [],
            error=error,
            metadata={"recovery_blocked": True, **(metadata or {})},
        )
        state.error = error
        state.result = result
        active = next((attempt for attempt in reversed(state.attempts) if attempt.status == "running"), None)
        if active is not None:
            active.finish("blocked", failure_reason=message)
        if state.status != "blocked":
            state.transition("blocked")
        self.run_store.save(state)
        return result

    @staticmethod
    def _mark_active_attempt_interrupted(state: AgentRunState) -> None:
        active = next((attempt for attempt in reversed(state.attempts) if attempt.status == "running"), None)
        if active is not None:
            active.finish(
                "interrupted",
                failure_reason="Execution ownership was lost before the run reached a terminal state.",
            )

    def _validate_binding(self, *, state: AgentRunState, spec: StructuredTaskSpec, context: RunContext) -> None:
        if state.acceptance_fingerprint != self.acceptance_fingerprint:
            raise ValueError("Run id is already bound to a different acceptance policy")
        if state.strategy != "structured" or state.spec_id != spec.task_id or state.context != context:
            raise ValueError(f"Run id is already bound to a different request: {state.run_id}")

    @staticmethod
    def _checkpoint_matches_spec(*, state: AgentRunState, spec: StructuredTaskSpec) -> bool:
        fingerprint = spec.fingerprint()
        if state.options_fingerprint is not None and state.options_fingerprint != fingerprint:
            return False
        checkpoint = state.checkpoint
        if checkpoint is not None and checkpoint.kind == "structured_task":
            persisted = StructuredTaskCheckpoint.from_dict(checkpoint.payload)
            return persisted is None or persisted.spec_fingerprint == fingerprint
        return True
