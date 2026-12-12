"""Bounded best-effort refinements of already durable local memory."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from threading import Condition
from time import monotonic
from typing import Any

from agent_core.context_planner import LLMContextPlanner, active_llm_context_planner, llm_context_scope
from agent_core.execution_journal import ExecutionJournal, execution_journal_scope, record_execution_event
from agent_core.llm.base import capture_llm_calls
from agent_core.llm_budget import (
    LLMBudget,
    LLMBudgetController,
    active_llm_budget_controller,
    check_provider_deadline,
    llm_budget_scope,
    model_continuation_scope,
    provider_deadline_scope,
    remaining_provider_seconds,
)
from agent_core.memory.committer import TurnMemoryCommitter, TurnMemorySynthesisInput
from agent_core.memory.journal import TurnMemory


class DeferredMemory:
    def __init__(self, committer: TurnMemoryCommitter, journal: ExecutionJournal) -> None:
        self.committer = committer
        self.journal = journal
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn-memory")
        self._condition = Condition()
        self._closed = False
        self._pending = 0
        self._results: deque[dict[str, Any]] = deque(maxlen=64)

    def submit(
        self, *, request: TurnMemorySynthesisInput, job_id: str, namespace: str, timeout: float,
        publish: Callable[[TurnMemory], bool],
    ) -> bool:
        parent = active_llm_budget_controller()
        budget = (LLMBudgetController(parent.budget, usage=parent.usage) if parent
                  else LLMBudgetController(LLMBudget(max_calls=1)))
        planner = active_llm_context_planner()
        remaining = remaining_provider_seconds()
        deadline = monotonic() + (timeout if remaining is None else min(remaining, timeout))
        with self._condition:
            if self._pending >= 8 or self._closed:
                self._results.append({
                    "job_id": job_id, "status": "failed", "parent_run_id": request.runtime_context["run_id"],
                    "error": "queue_closed" if self._closed else "queue_full",
                    "llm_calls": [], "combined_budget_usage": budget.usage.to_dict(),
                })
                return False
            future = self._pool.submit(
                self._run, deepcopy(request), job_id, namespace, publish,
                budget, LLMContextPlanner(planner.policy) if planner else None, deadline,
            )
            self._pending += 1
            future.add_done_callback(self._finish)
        return True

    def _finish(self, future: Future[dict[str, Any]]) -> None:
        with self._condition:
            try:
                self._results.append(future.result())
            except Exception as exc:
                self._results.append({"status": "failed", "error": type(exc).__name__})
            finally:
                self._pending -= 1
                self._condition.notify_all()

    def wait(self, timeout: float | None = None) -> list[dict[str, Any]]:
        with self._condition:
            if not self._condition.wait_for(lambda: not self._pending, timeout):
                raise TimeoutError("Deferred memory is still running")
            results = list(self._results)
            self._results.clear()
            return results

    def close(self) -> None:
        with self._condition:
            self._closed = True
        self._pool.shutdown(wait=True)

    def _run(
        self, request: TurnMemorySynthesisInput, job_id: str, namespace: str, publish: Callable[[TurnMemory], bool],
        budget: LLMBudgetController, planner: LLMContextPlanner | None, deadline: float,
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {"job_id": job_id, "parent_run_id": request.runtime_context["run_id"]}
        with (
            execution_journal_scope(self.journal, namespace_id=namespace, run_id=job_id),
            llm_budget_scope(budget), llm_context_scope(planner),
            provider_deadline_scope(deadline), model_continuation_scope(), capture_llm_calls() as calls,
        ):
            try:
                check_provider_deadline()
                memory = self.committer.synthesize(request)
                memory.memory_id = job_id
                check_provider_deadline()
                applied = publish(memory)
                summary["status"] = "applied" if applied else "stale"
            except Exception as exc:
                summary.update(status="failed", error=type(exc).__name__)
            summary["llm_calls"] = [call.to_dict() for call in calls]
            summary["combined_budget_usage"] = budget.usage.to_dict()
            record_execution_event("memory." + summary["status"], summary)
        return summary
