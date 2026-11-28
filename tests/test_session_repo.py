from __future__ import annotations

import json
from threading import Event, Thread

import pytest

from agent_core.session_manager import SessionManager
from agent_core.session_repo import SessionConflictError, SessionRepository
from agent_core.types import SessionState, build_empty_session_state


class InMemorySessionStore:
    storage_backend = "memory"

    def __init__(self) -> None:
        self.states: dict[str, SessionState] = {}
        self.traces: dict[str, dict[str, dict[str, object]]] = {}

    def load(self, session_id: str) -> SessionState:
        return self.states.get(session_id, build_empty_session_state(session_id=session_id, storage_backend=self.storage_backend))

    def save(self, session_id: str, state: SessionState) -> None:
        self.states[session_id] = state

    def save_run_trace(self, session_id: str, trace_payload: dict[str, object]) -> None:
        self.traces.setdefault(session_id, {})[str(trace_payload["run_id"])] = trace_payload

    def load_run_trace(self, session_id: str, run_id: str) -> dict[str, object] | None:
        return self.traces.get(session_id, {}).get(run_id)

    def list_run_traces(self, session_id: str) -> list[dict[str, object]]:
        return list(self.traces.get(session_id, {}).values())

    def list_session_ids(self) -> list[str]:
        return sorted(self.states)

    def describe(self) -> dict[str, object]:
        return {"backend": self.storage_backend}


def test_json_file_session_repository_lists_and_describes_sessions(tmp_path) -> None:
    repo = SessionRepository(tmp_path / "session.json")
    state = repo.load("default")
    state["tool_history"].append({"tool_name": "search_code", "status": "ok"})

    repo.save("default", state)

    assert repo.storage_backend == "json"
    assert repo.list_session_ids() == ["default"]
    assert repo.describe()["backend"] == "json"
    assert (tmp_path / "default" / "default.json").exists()


def test_json_file_session_repository_quarantines_corrupt_state(tmp_path) -> None:
    session_file = tmp_path / "default" / "default.json"
    session_file.parent.mkdir(parents=True)
    session_file.write_text("{not-json", encoding="utf-8")

    state = SessionRepository(tmp_path / "session.json").load("default")

    assert state["context_blocks"] == []
    assert not session_file.exists()
    assert len(list(session_file.parent.glob("default.json.corrupt.*"))) == 1


def test_json_file_session_repository_normalizes_malformed_state(tmp_path) -> None:
    session_file = tmp_path / "default" / "default.json"
    session_file.parent.mkdir(parents=True)
    session_file.write_text(json.dumps({"tool_history": None, "context_blocks": "bad", "meta": "bad"}), encoding="utf-8")

    state = SessionRepository(tmp_path / "session.json").load("default")

    assert state["tool_history"] == []
    assert state["context_blocks"] == []
    assert state["meta"]["session_id"] == "default"


def test_json_file_session_repository_preserves_execution_scope(tmp_path) -> None:
    repo = SessionRepository(tmp_path / "session.json")
    state = repo.load("scoped")
    state["execution_scope"] = {
        "allowed_read_roots": ["/tmp/workspace"],
        "allowed_http_hosts": ["127.0.0.1"],
        "allowed_http_methods": ["GET"],
        "runtime": {"base_url": "http://127.0.0.1:3000"},
    }

    repo.save("scoped", state)
    loaded = repo.load("scoped")

    assert loaded["execution_scope"]["allowed_http_hosts"] == ["127.0.0.1"]
    assert loaded["execution_scope"]["runtime"]["base_url"] == "http://127.0.0.1:3000"


def test_session_repository_can_delegate_to_custom_store() -> None:
    store = InMemorySessionStore()
    repo = SessionRepository(store=store)
    state = repo.load("memory-session")
    state["tool_history"].append({"tool_name": "noop", "status": "ok"})

    repo.save("memory-session", state)
    repo.save_run_trace("memory-session", {"run_id": "run-1", "session_id": "memory-session"})

    assert repo.storage_backend == "memory"
    assert repo.list_session_ids() == ["memory-session"]
    assert repo.load("memory-session")["tool_history"][0]["tool_name"] == "noop"
    assert repo.load_run_trace("memory-session", "run-1")["run_id"] == "run-1"
    assert repo.describe() == {"backend": "memory"}


@pytest.mark.parametrize("custom_store", [False, True])
def test_session_and_trace_identity_includes_namespace(tmp_path, custom_store) -> None:
    repo = (
        SessionRepository(store=InMemorySessionStore())
        if custom_store else SessionRepository(tmp_path / "session.json")
    )
    session_id = "shared-thread"
    for namespace_id in (None, "tenant-a", "tenant-b"):
        state = repo.load(session_id, namespace_id=namespace_id)
        assert state["tool_history"] == []
        state["tool_history"].append({"scope": namespace_id})
        repo.save(session_id, state, namespace_id=namespace_id)
        repo.save_run_trace(session_id, {"run_id": "shared-run", "scope": namespace_id}, namespace_id=namespace_id)

    for namespace_id in (None, "tenant-a", "tenant-b"):
        assert repo.load(session_id, namespace_id=namespace_id)["tool_history"] == [{"scope": namespace_id}]
        trace = repo.load_run_trace(session_id, "shared-run", namespace_id=namespace_id)
        assert trace is not None and trace["scope"] == namespace_id
        assert repo.list_session_ids(namespace_id=namespace_id) == [session_id]


def test_json_file_session_rejects_stale_revision_after_other_worker_writes(tmp_path) -> None:
    left = SessionRepository(tmp_path / "session.json")
    right = SessionRepository(tmp_path / "session.json")
    stale = left.load("same-thread", namespace_id="tenant")
    latest = right.load("same-thread", namespace_id="tenant")
    latest["tool_history"].append({"writer": "right"})
    right.save("same-thread", latest, namespace_id="tenant")

    stale["tool_history"].append({"writer": "left"})
    with pytest.raises(SessionConflictError, match="Stale session revision"):
        left.save("same-thread", stale, namespace_id="tenant")
    assert left.load("same-thread", namespace_id="tenant")["tool_history"] == [{"writer": "right"}]


def test_file_backed_session_managers_fence_concurrent_owners(tmp_path) -> None:
    left = SessionManager(SessionRepository(tmp_path / "session.json"))
    right = SessionManager(SessionRepository(tmp_path / "session.json"))
    with left.session_scope("shared", namespace_id="tenant-a"):
        with pytest.raises(SessionConflictError, match="Another worker is executing"):
            with right.session_scope("shared", namespace_id="tenant-a"):
                pytest.fail("Overlapping ownership must be denied")
        with right.session_scope("shared", namespace_id="tenant-b"):
            right.set_meta_value("owner", "right")
        left.set_meta_value("owner", "left")

    with right.session_scope("shared", namespace_id="tenant-a"):
        assert right.get_state()["meta"]["owner"] == "left"


def test_session_load_failure_releases_scope_and_restores_binding(tmp_path, monkeypatch) -> None:
    repo = SessionRepository(tmp_path / "session.json")
    manager = SessionManager(repo)
    real_load = repo.load

    def failed_load(session_id, *, namespace_id=None):
        raise OSError("disk unavailable")

    monkeypatch.setattr(repo, "load", failed_load)
    with pytest.raises(OSError, match="disk unavailable"):
        with manager.session_scope("faulted", namespace_id="tenant"):
            pytest.fail("Scope must not enter without persisted state")
    assert manager.session_id == "default"
    assert manager.namespace_id is None

    monkeypatch.setattr(repo, "load", real_load)
    attempted = Event()
    errors = []

    def reclaim_scope():
        try:
            with manager.session_scope("faulted", namespace_id="tenant"):
                manager.set_meta_value("recovered", True)
        except Exception as exc:
            errors.append(exc)
        finally:
            attempted.set()

    worker = Thread(target=reclaim_scope, daemon=True)
    worker.start()
    assert attempted.wait(5), "Session lock remained held after loading failed"
    worker.join()
    assert errors == []
    assert repo.load("faulted", namespace_id="tenant")["meta"]["recovered"] is True
