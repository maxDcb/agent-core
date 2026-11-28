from __future__ import annotations

import pytest

from agent_core.evidence import EvidencePolicy, record_tool_evidence
from agent_core.execution_journal import SqliteExecutionJournal, execution_journal_scope, record_execution_event
from agent_core.execution_tape import ReplayUnavailableError, load_execution_tape
from agent_core.llm.base import LLMCompletionResult, LLMMessage, LLMToolCall
from agent_core.llm.provider_contracts import ProviderContinuation
from agent_core.llm_budget import MAX_REPLAY_MODEL_RESPONSE_BYTES, run_budgeted_llm_call
from agent_core.tool_artifacts import JsonFileArtifactStore

MESSAGES = [LLMMessage(role="user", content="Replay the synthetic fixture.")]
SCOPE = {"namespace_id": "fixture", "run_id": "run-1"}


def _record_completion(completion):
    return run_budgeted_llm_call(
        messages=MESSAGES, purpose="fixture_actor", options=None,
        invoke=lambda messages, opts: completion,
    )


@pytest.mark.parametrize("policy", [None, EvidencePolicy()])
def test_model_response_retention_is_disabled_by_default(tmp_path, policy):
    journal = SqliteExecutionJournal(tmp_path / "journal.sqlite")
    with execution_journal_scope(journal, **SCOPE, evidence_policy=policy):
        _record_completion(LLMCompletionResult(content="private fixture content"))

    events = journal.read(**SCOPE)
    assert "private fixture content" not in str([event.payload for event in events])
    tape = load_execution_tape(journal, **SCOPE)
    assert tape.model_calls[0].unavailable_reason == "retention_disabled"
    with pytest.raises(ReplayUnavailableError, match="retention_disabled"):
        tape.model_provider().complete_text(messages=MESSAGES, model="offline", temperature=0.0)


def test_opt_in_tape_supplies_visible_completions_and_artifacts_without_dispatch(tmp_path, monkeypatch):
    journal = SqliteExecutionJournal(tmp_path / "journal.sqlite")
    store = JsonFileArtifactStore(tmp_path / "artifacts")
    artifact = store.put_text(
        **SCOPE, tool_name="read_fixture", content="retained fixture result", metadata={},
    )
    original_calls = []
    first = LLMCompletionResult(
        content="call fixture reader",
        tool_calls=[LLMToolCall(id="call-1", name="read_fixture", arguments_json='{"value":"fixture"}')],
        stop_reason="tool_request",
        continuation=ProviderContinuation("fixture", "model", "opaque-fixture-provider-state"),
    )
    second = LLMCompletionResult(content="done", stop_reason="natural_completion")

    def invoke(messages, options):
        original_calls.append(messages)
        return first if len(original_calls) == 1 else second

    with execution_journal_scope(journal, **SCOPE, evidence_policy=EvidencePolicy(retain_model_responses=True)):
        run_budgeted_llm_call(messages=MESSAGES, purpose="actor", options=None, invoke=invoke)
        action = {"operation_id": "op-1", "tool_call_id": "call-1", "tool_name": "read_fixture"}
        record_execution_event("tool.proposed", action, correlation_id="op-1")
        record_execution_event("tool.completed", {**action, "status": "ok"}, correlation_id="op-1")
        record_tool_evidence(
            tool_name="read_fixture", tool_call_id="call-1", operation_id="op-1",
            status="ok", content="retained fixture result", artifact_id=artifact.artifact_id,
        )
        run_budgeted_llm_call(messages=MESSAGES, purpose="actor", options=None, invoke=invoke)

    tape = load_execution_tape(journal, **SCOPE)
    assert len(tape.model_calls) == 2
    assert tape.tool_observations[0].operation_id == "op-1"
    assert "opaque-fixture-provider-state" not in str([event.payload for event in journal.read(**SCOPE)])

    provider = tape.model_provider()
    replayed = provider.complete_with_tools(messages=MESSAGES, tools=[], model="offline", temperature=0.0)
    assert replayed.content == first.content
    assert replayed.tool_calls == first.tool_calls
    assert replayed.stop_reason == "tool_request"
    assert replayed.continuation is None
    result = tape.read_tool_result(operation_id="op-1", artifact_store=store)
    assert result.ok and result.content == "retained fixture result"
    assert provider.complete_text(messages=MESSAGES, model="offline", temperature=0.0).content == "done"
    assert len(original_calls) == 2
    with pytest.raises(ReplayUnavailableError, match="exhausted"):
        provider.complete_text(messages=MESSAGES, model="offline", temperature=0.0)

    monkeypatch.setattr(store, "read_all_text", lambda **kwargs: "changed artifact")
    with pytest.raises(ReplayUnavailableError, match="hash differs"):
        tape.read_tool_result(operation_id="op-1", artifact_store=store)


def test_oversized_response_is_unavailable_instead_of_silently_truncated(tmp_path):
    journal = SqliteExecutionJournal(tmp_path / "journal.sqlite")
    with execution_journal_scope(journal, **SCOPE, evidence_policy=EvidencePolicy(retain_model_responses=True)):
        _record_completion(LLMCompletionResult(content="private " * MAX_REPLAY_MODEL_RESPONSE_BYTES))
        _record_completion(LLMCompletionResult(content="later fixture completion"))

    event = journal.read(**SCOPE, kind="model.completed")[0]
    assert event.payload["replay_response_unavailable"] == "size_limit"
    assert event.payload["replay_response_bytes"] > MAX_REPLAY_MODEL_RESPONSE_BYTES
    assert "replay_response" not in event.payload
    tape = load_execution_tape(journal, **SCOPE)
    provider = tape.model_provider()
    for _ in range(2):
        with pytest.raises(ReplayUnavailableError, match="size_limit"):
            provider.complete_text(messages=MESSAGES, model="offline", temperature=0.0)
