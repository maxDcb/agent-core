from __future__ import annotations

from agent_core.execution_context import ExecutionContext
from agent_core.progress import ActionObservation, record_action_progress
from agent_core.run_context import RunContext
from agent_core.settings import CoreSettings


def test_reordered_arguments_and_result_variation_do_not_mask_repeated_actions() -> None:
    def context(revision: str) -> ExecutionContext:
        return ExecutionContext.from_run_context(
            context=RunContext(namespace_id="tenant", run_id="run", application_context={"environment_revision": revision}),
            settings=CoreSettings(),
        )

    metadata = {}
    initial_action = ActionObservation("lookup", {"slot": 1, "limit": 2}, "ok", "result-1")
    repeated_action = ActionObservation("lookup", {"limit": 2, "slot": 1}, "ok", "result-2")
    first = record_action_progress(
        metadata=metadata, context=context("r1"), observations=[initial_action], repeated_batches=0, threshold=1,
    )
    replay = record_action_progress(
        metadata=metadata, context=context("r1"), observations=[repeated_action], repeated_batches=first, threshold=1,
    )
    assert replay == 1
    assert metadata["latest_progress"]["distinct_observations"] == 1
    assert metadata["latest_progress"]["repeated_action_signal"] is True

    new_environment = record_action_progress(
        metadata=metadata, context=context("r2"), observations=[repeated_action], repeated_batches=replay, threshold=1,
    )
    assert new_environment == 0
    assert metadata["latest_progress"]["new_action_or_status"] is True
