from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_core.evidence import (
    EVIDENCE_TOOL_NAME,
    EvidenceLedger,
    EvidencePolicy,
    active_evidence_ids,
    evidence_tool_specs,
    execute_evidence_tool,
    record_tool_evidence,
)
from agent_core.execution_journal import (
    SqliteExecutionJournal,
    execution_journal_scope,
    record_execution_event,
    replay_execution,
)


def test_evidence_read_allowance_persists_across_scopes(tmp_path):
    journal = SqliteExecutionJournal(tmp_path / "execution.sqlite3")
    policy = EvidencePolicy(max_reads_per_run=1)
    with execution_journal_scope(journal, namespace_id="desk", run_id="run", evidence_policy=policy):
        record_tool_evidence(tool_name="lookup", tool_call_id="call", status="ok", content="value")
        first = execute_evidence_tool(EVIDENCE_TOOL_NAME, {})
        assert first is not None and first.ok
    with execution_journal_scope(journal, namespace_id="desk", run_id="run", evidence_policy=policy):
        second = execute_evidence_tool(EVIDENCE_TOOL_NAME, {})
        assert second is not None and second.error_code == "evidence_read_budget_exhausted"


def test_journal_persists_scoped_sequences_under_concurrent_append(tmp_path):
    path = tmp_path / "events.sqlite3"
    first_writer = SqliteExecutionJournal(path)
    second_writer = SqliteExecutionJournal(path)

    def append(index):
        journal = first_writer if index % 2 else second_writer
        return journal.append(namespace_id="ns", run_id="run", kind="item", payload={"index": index}).sequence

    with ThreadPoolExecutor(max_workers=4) as workers:
        allocated = list(workers.map(append, range(24)))

    other = first_writer.append(namespace_id="private", run_id="run", kind="item", payload={})
    assert other.sequence == 1
    reopened = SqliteExecutionJournal(path)
    assert sorted(allocated) == list(range(1, 25))
    replay = list(reopened.replay(namespace_id="ns", run_id="run"))
    assert [event.sequence for event in replay] == list(range(1, 25))
    assert sorted(event.payload["index"] for event in replay) == list(range(24))
    assert reopened.read(namespace_id="ns", run_id="other") == []


def test_namespace_purge_is_scoped_idempotent_and_allows_fresh_run(tmp_path):
    journal = SqliteExecutionJournal(tmp_path / "events.sqlite3")
    for namespace_id, run_id in (("assessment-a", "run-1"), ("assessment-a", "run-2"), ("assessment-b", "run-1")):
        journal.append(namespace_id=namespace_id, run_id=run_id, kind="run.started", payload={})

    assert journal.purge_namespace(namespace_id="assessment-a") == 2
    assert journal.purge_namespace(namespace_id="assessment-a") == 0
    assert journal.read(namespace_id="assessment-a", run_id="run-1") == []
    assert journal.read(namespace_id="assessment-a", run_id="run-2") == []
    assert len(journal.read(namespace_id="assessment-b", run_id="run-1")) == 1
    assert journal.append(namespace_id="assessment-a", run_id="run-1", kind="run.started", payload={}).sequence == 1
    with pytest.raises(ValueError, match="namespace"):
        journal.purge_namespace(namespace_id="")


def test_replay_reconstructs_lifecycle_and_flags_unmatched_completion(tmp_path):
    journal = SqliteExecutionJournal(tmp_path / "events.sqlite3")
    assert record_execution_event("run.started", {}) is None
    with execution_journal_scope(journal, namespace_id="ns", run_id="run", attempt_id="attempt1"):
        record_execution_event("run.started", {})
        record_execution_event("model.requested", {"purpose": "actor"}, correlation_id="model1")
        record_execution_event("model.attempt_started", {"physical_attempt": 1, "provider": "stub"}, correlation_id="model1")
        record_execution_event("model.attempt_failed", {"physical_attempt": 1, "status_code": 503}, correlation_id="model1")
        record_execution_event("model.retry_scheduled", {"reason": "retryable"}, correlation_id="model1")
        record_execution_event("model.attempt_started", {"physical_attempt": 2}, correlation_id="model1")
        record_execution_event("model.attempt_completed", {"physical_attempt": 2}, correlation_id="model1")
        record_execution_event("model.completed", {"stop_reason": "tool_request"}, correlation_id="model1")
        record_execution_event("tool.started", {"tool_name": "measure", "tool_call_id": "call1"}, correlation_id="op1")
        record_execution_event("run.checkpointed", {"checkpoint_sequence": 3, "phase": "tools"})
        record_execution_event("run.pending", {"pending_id": "p1"})

    pending = replay_execution(journal, namespace_id="ns", run_id="run")
    assert pending.status == "pending"
    assert pending.pending == {"pending_id": "p1"}
    assert pending.checkpoint_sequence == 3
    assert pending.phase == "tools"
    assert pending.models["model1"]["stop_reason"] == "tool_request"
    assert pending.models["model1"]["attempts"]["1"]["status_code"] == 503
    assert pending.models["model1"]["attempts"]["2"]["event_kind"] == "model.attempt_completed"
    assert pending.models["model1"]["retries"][0]["reason"] == "retryable"

    with execution_journal_scope(journal, namespace_id="ns", run_id="run", attempt_id="attempt2"):
        record_execution_event("run.resumed", {})
        evidence = record_tool_evidence(tool_name="measure", tool_call_id="call1", status="ok", operation_id="op1")
        assert evidence is not None
        record_execution_event("tool.completed", {"status": "ok"}, correlation_id="op1")
        record_execution_event("candidate.submitted", {"candidate_id": "c1", "content_sha256": "hash"})
        record_execution_event("candidate.validated", {
            "candidate_id": "c1", "verdict": "passed", "evidence_ids": [evidence.evidence_id],
        })
        record_execution_event("model.failed", {}, correlation_id="absent")
        record_execution_event("run.terminated", {"status": "completed", "outcome": "verified", "reason": "accepted"})

    iterator = journal.replay(namespace_id="ns", run_id="run")
    started = next(iterator)
    journal.append(namespace_id="ns", run_id="run", kind="diagnostic", payload={})
    remaining = list(iterator)
    assert started.attempt_id == "attempt1"
    assert remaining[-1].kind == "run.terminated"
    assert remaining[-1].attempt_id == "attempt2"

    replay = replay_execution(journal, namespace_id="ns", run_id="run")
    assert replay.status == "completed"
    assert replay.outcome == "verified"
    assert replay.stop_reason == "accepted"
    assert replay.pending is None
    assert replay.tools["op1"]["tool_name"] == "measure"
    assert replay.tools["op1"]["status"] == "ok"
    assert replay.tools["op1"]["evidence_id"] == evidence.evidence_id
    assert replay.candidates["c1"]["content_sha256"] == "hash"
    assert replay.candidates["c1"]["verdict"] == "passed"
    assert replay.evidence[evidence.evidence_id]["source_id"] == "op1"
    assert len(replay.issues) == 1 and "no matching start" in replay.issues[0]
    assert replay.last_sequence == remaining[-1].sequence + 1


def test_evidence_revisions_are_stable_and_payloads_are_private_by_default(tmp_path):
    journal = SqliteExecutionJournal(tmp_path / "events.sqlite3")
    ledger = EvidenceLedger(journal)
    values = {
        "namespace_id": "ns", "run_id": "run", "kind": "hypothesis", "source": "agent",
        "source_id": "H1", "status": "proposed", "content": "PRIVATE hypothesis",
        "arguments": {"example": "PRIVATE arguments"},
    }
    proposed = ledger.record(**values)
    duplicate = ledger.record(**values)
    rejected = ledger.record(**{**values, "status": "rejected", "related_evidence_ids": ["other-evidence"]})
    reopened = SqliteExecutionJournal(journal.path)

    assert duplicate == proposed
    assert rejected.evidence_id == proposed.evidence_id
    assert rejected.sequence == proposed.sequence + 1
    assert proposed.arguments_sha256 and proposed.content_sha256
    assert proposed.arguments is None and proposed.preview is None
    assert "PRIVATE" not in str([event.to_dict() for event in reopened.replay(namespace_id="ns", run_id="run")])
    assert EvidenceLedger(reopened).get(namespace_id="ns", run_id="run", evidence_id=proposed.evidence_id) == rejected
    assert ledger.get(namespace_id="other", run_id="run", evidence_id=proposed.evidence_id) is None
    assert ledger.get(namespace_id="ns", run_id="other", evidence_id=proposed.evidence_id) is None


def test_actor_lookup_is_bounded_scope_local_and_omits_retained_arguments(tmp_path):
    journal = SqliteExecutionJournal(tmp_path / "events.sqlite3")
    assert evidence_tool_specs() == []
    with execution_journal_scope(journal, namespace_id="ns", run_id="run", evidence_policy=EvidencePolicy(
        include_arguments=True, preview_bytes=512,
    )):
        assert evidence_tool_specs() == []
        ids = []
        for index in range(4):
            record = record_tool_evidence(
                tool_name="Read", tool_call_id=f"call{index}", status="ok", content="μ" * 256,
                arguments={"private": "never show retained args"}, scope_fingerprint="scope-v1",
                artifact_id=f"artifact{index}", environment_revision="snapshot-v1",
            )
            assert record is not None
            ids.append(record.evidence_id)
            assert record.arguments == {"private": "never show retained args"}
        assert [definition.name for definition in evidence_tool_specs()] == [EVIDENCE_TOOL_NAME]
        assert active_evidence_ids(limit=2) == tuple(reversed(ids[-2:]))
        lookup = execute_evidence_tool(EVIDENCE_TOOL_NAME, {"evidence_id": ids[0]})
        assert lookup and lookup.ok
        actual = json.loads(lookup.content)["records"][0]
        assert actual["artifact_id"] == "artifact0"
        assert actual["scope_fingerprint"] == "scope-v1"
        assert actual["environment_revision"] == "snapshot-v1"
        assert "arguments" not in actual and "never show retained args" not in lookup.content

        request = {"query": "read", "limit": 2, "max_bytes": 512}
        page_one = execute_evidence_tool(EVIDENCE_TOOL_NAME, request)
        assert page_one and page_one.ok and len(page_one.content.encode("utf-8")) <= 512
        next_page = json.loads(page_one.content)
        assert [item["evidence_id"] for item in next_page["records"]] == [ids[3]]
        assert next_page["records"][0]["record_truncated"]
        page_two = execute_evidence_tool(EVIDENCE_TOOL_NAME, {**request, "before_sequence": next_page["next_before_sequence"]})
        assert page_two and page_two.ok and len(page_two.content.encode("utf-8")) <= 512
        assert [item["evidence_id"] for item in json.loads(page_two.content)["records"]] == [ids[2]]

        invalid = execute_evidence_tool(EVIDENCE_TOOL_NAME, {"limit": True})
        assert invalid and not invalid.ok
        with execution_journal_scope(journal, namespace_id="ns", run_id="different"):
            assert evidence_tool_specs() == []
            other_run = execute_evidence_tool(EVIDENCE_TOOL_NAME, {"evidence_id": ids[0]})
            assert other_run and not other_run.ok
        assert len(evidence_tool_specs()) == 1
    assert execute_evidence_tool("other", {}) is None
    assert active_evidence_ids() == ()


def test_evidence_search_has_a_resumable_cursor_after_a_nonmatching_window(tmp_path):
    journal = SqliteExecutionJournal(tmp_path / "events.sqlite3")
    ledger = EvidenceLedger(journal)
    for index in range(34):
        ledger.record(
            namespace_id="ns", run_id="run", kind="validation", source="oracle", source_id=f"check{index}",
            status="passed" if index == 0 else "failed",
        )
    first = ledger.retrieve(namespace_id="ns", run_id="run", status="passed", limit=1)
    assert first.records == () and first.next_before_sequence is not None
    second = ledger.retrieve(
        namespace_id="ns", run_id="run", status="passed", limit=1, before_sequence=first.next_before_sequence,
    )
    assert [item["source_id"] for item in second.records] == ["check0"]
    assert second.next_before_sequence is None
    with pytest.raises(ValueError, match="max_bytes"):
        ledger.retrieve(namespace_id="ns", run_id="run", max_bytes=511)
