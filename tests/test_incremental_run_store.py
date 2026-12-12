import json
import sqlite3

import pytest

from agent_core import JsonFileRunStore, RunContext
from agent_core.execution_journal import SqliteExecutionJournal, execution_journal_scope
from agent_core.run_models import AgentRunState, RunCheckpoint

IDS = dict(namespace_id="demo", run_id="long")


def running_state():
    return AgentRunState(
        run_id="long", strategy="structured", spec_id="cells", context=RunContext(**IDS), status="running",
        checkpoint=RunCheckpoint(kind="structured_task", sequence=1, payload={
            "messages": [{"i": i, "content": "é" * 200} for i in range(12)],
            "llm_calls": [], "tool_history": [], "phase": "model_request",
        }),
    )


@pytest.mark.parametrize("incremental", [False, True])
def test_atomic_head_roundtrip_and_compaction(tmp_path, incremental):
    store = JsonFileRunStore(tmp_path, incremental=incremental)
    reader = JsonFileRunStore(tmp_path)
    state = running_state()
    store.create(state)
    head = next(tmp_path.rglob("state.json"))
    with store.acquire_execution(**IDS):
        store.save(state)
        assert bool(list(tmp_path.rglob("history-*.json"))) is incremental
        payload = state.checkpoint.payload
        assert len(payload["messages"]) == 12
        payload["tool_history"].append({"name": "read"})
        payload["llm_calls"].append({"purpose": "actor"})
        payload["messages"].append({"content": "tail"})
        store.save(state)
        assert reader.load(**IDS).to_dict() == state.to_dict()
        assert reader.list(namespace_id="demo")[0].to_dict() == state.to_dict()
        if incremental:
            head_json = json.loads(head.read_bytes())
            assert head_json["state_v1"]["checkpoint"]["payload"]["messages"] == [{"content": "tail"}]
        payload["messages"][1]["i"] = True
        store.save(state)
        assert reader.load(**IDS).checkpoint.payload["messages"][1]["i"] is True
        state.transition("completed")
        store.save(state)
        assert not list(tmp_path.rglob("history-*.json"))
        assert json.loads(head.read_bytes()) == state.to_dict()


@pytest.mark.parametrize("missing", [False, True])
def test_unavailable_prefix_never_yields_a_truncated_run(tmp_path, missing):
    store = JsonFileRunStore(tmp_path)
    with store.acquire_execution(**IDS):
        store.save(running_state())
    prefix = next(tmp_path.rglob("history-*.json"))
    if missing:
        prefix.unlink()
    else:
        prefix.write_bytes(b"{}")
    with pytest.raises(ValueError, match="history prefix"):
        store.load(**IDS)


def test_failed_head_replacement_keeps_previous_generation_recoverable(tmp_path, monkeypatch):
    store = JsonFileRunStore(tmp_path)
    state = running_state()
    original_write = store._atomic_write

    def interrupt_head(path, payload):
        if path.name == "state.json":
            raise OSError("simulated failure")
        original_write(path, payload)

    with store.acquire_execution(**IDS):
        store.save(state)
        previous = store.load(**IDS)
        state.checkpoint.payload["messages"].extend({"i": i} for i in range(12, 24))
        monkeypatch.setattr(store, "_atomic_write", interrupt_head)
        with pytest.raises(OSError, match="simulated failure"):
            store.save(state)
    assert JsonFileRunStore(tmp_path).load(**IDS).to_dict() == previous.to_dict()
    assert len(list(tmp_path.rglob("history-*.json"))) == 2
    new_owner = JsonFileRunStore(tmp_path)
    with new_owner.acquire_execution(**IDS):
        new_owner.save(previous)
    assert len(list(tmp_path.rglob("history-*.json"))) == 1


def test_task_facts_reuse_prefix_until_validation_without_mutating_live_state(tmp_path):
    store = JsonFileRunStore(tmp_path)
    state = running_state()
    payload = state.checkpoint.payload
    payload["messages"] = []
    facts = {str(i): {"value": str(i)} for i in range(32)}
    payload["task_memory"] = {"facts": facts}
    with store.acquire_execution(**IDS):
        store.save(state)
        head = next(tmp_path.rglob("state.json"))
        prefix = next(tmp_path.rglob("history-*.json"))
        assert json.loads(head.read_bytes())["state_v1"]["checkpoint"]["payload"]["task_memory"]["facts"] == {}
        assert len(payload["task_memory"]["facts"]) == 32
        payload["messages"].append({"content": "observed"})
        store.save(state)
        assert next(tmp_path.rglob("history-*.json")) == prefix
        assert store.load(**IDS).to_dict() == state.to_dict()
        facts["1"]["value"] = "corrected"
        store.save(state)
        assert not prefix.exists()
        assert store.load(**IDS).to_dict() == state.to_dict()
        state.transition("completed")
        store.save(state)
        assert not list(tmp_path.rglob("history-*.json"))
        assert json.loads(head.read_bytes()) == state.to_dict()


@pytest.mark.parametrize("wal", [False, True])
def test_journal_reuses_one_connection_without_delaying_commits(tmp_path, monkeypatch, wal):
    journal = SqliteExecutionJournal(tmp_path / "events.db", wal=wal)
    reader = SqliteExecutionJournal(journal.path, wal=wal)
    original = journal._connect
    connections = []

    def track():
        connections.append(original())
        return connections[-1]

    monkeypatch.setattr(journal, "_connect", track)
    with execution_journal_scope(journal, **IDS):
        for i in range(4):
            journal.append(**IDS, kind="test", payload={"i": i})
            assert len(journal.read(**IDS)) == i + 1
            assert len(reader.read(**IDS)) == i + 1
        assert len(connections) == 1
        db = connections[0]
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == ("wal" if wal else "delete")
        assert db.execute("PRAGMA synchronous").fetchone()[0] == 2
        assert not db.in_transaction
    with pytest.raises(sqlite3.ProgrammingError):
        db.execute("SELECT 1")
