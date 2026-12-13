from __future__ import annotations

import json
from copy import deepcopy

import pytest

from agent_core.memory.derivation import derive_final_response_memory
from agent_core.memory.journal import IncrementalMemoryJournal, build_fallback_turn_memory
from agent_core.memory.segments import BATCH, MANIFEST
from agent_core.memory.thread_state import create_conversation_turn_block
from agent_core.session_repo import JsonFileSessionStore, SessionConflictError


def populate(state, count):
    for i in range(len(state["context_blocks"]), count):
        block = create_conversation_turn_block(
            turn_index=i, user_message={"role": "user", "content": f"Révision {i}"},
            assistant_message={"role": "assistant", "content": "OK"},
        )
        event = derive_final_response_memory(
            thread_id="project", turn_index=i, exchange_index=0, assistant_content="OK", source_block_id=block.block_id,
        )
        record = build_fallback_turn_memory(
            thread_id="project", turn_index=i, user_intent=f"Révision {i}", assistant_outcome="OK",
            exchanges=[event], source_block_ids=[block.block_id],
        )
        state["context_blocks"].append(block.to_dict())
        state["tool_history"].append({"name": "lookup", "index": i})
        state["active_block_ids"].append(block.block_id)
        state["memory"]["exchanges"].append(event.to_dict())
        state["memory"]["turns"].append(record.to_dict())
    state["memory"] = IncrementalMemoryJournal.from_any(state["memory"], thread_id="project").to_dict()


def test_segment_migration_and_roundtrip(tmp_path):
    path = tmp_path / "session.json"
    legacy = JsonFileSessionStore(path, incremental=False)
    state = legacy.load("project")
    populate(state, 100)
    legacy.save("project", state)
    store = JsonFileSessionStore(path)
    assert store.load("project") == state
    store.save("project", state)
    assert store.load("project") == state
    directory = tmp_path / "project"
    head = json.loads((directory / "project.json").read_bytes())
    assert len(head["context_blocks"]) == 100 % BATCH
    assert len(head[MANIFEST]["turns"]) == 100 // BATCH
    stale = deepcopy(state)
    chunks = {file: file.stat().st_mtime_ns for file in (directory / "segments").glob("*.json")}
    populate(state, 2000)
    store.save("project", state)
    assert store.load("project") == state
    assert all(file.stat().st_mtime_ns == stamp for file, stamp in chunks.items())
    with pytest.raises(SessionConflictError):
        legacy.save("project", stale)
    # A full export stays possible for clients that need a single-file backup.
    legacy.save("project", state)
    assert MANIFEST not in json.loads((directory / "project.json").read_bytes())
    assert legacy.load("project") == state


@pytest.mark.parametrize("interrupt", [1, 2, 3, 4, 5])
def test_interrupted_publication_preserves_previous_revision(tmp_path, monkeypatch, interrupt):
    store = JsonFileSessionStore(tmp_path / "session.json")
    state = store.load("project", namespace_id="alpha")
    populate(state, BATCH - 1)
    store.save("project", state, namespace_id="alpha")
    before = deepcopy(state)
    populate(state, BATCH)
    publish = store._atomic_write_json
    writes = 0

    def stop(path, payload):
        nonlocal writes
        writes += 1
        if writes == interrupt:
            raise OSError("Interrupted")
        publish(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_atomic_write_json", stop)
        with pytest.raises(OSError):
            store.save("project", state, namespace_id="alpha")
    assert store.load("project", namespace_id="alpha") == before
    store.save("project", state, namespace_id="alpha")
    assert store.load("project", namespace_id="alpha") == state
    assert not store.load("project", namespace_id="beta")["context_blocks"]


def test_segment_corruption_fails_without_resetting_head(tmp_path):
    store = JsonFileSessionStore(tmp_path / "session.json")
    state = store.load("project")
    populate(state, BATCH)
    store.save("project", state)
    folder = tmp_path / "project"
    head = folder / "project.json"
    segment = next((folder / "segments").glob("*.json"))
    original = segment.read_bytes()
    segment.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        store.load("project")
    assert head.exists()
    segment.unlink()
    with pytest.raises(FileNotFoundError):
        store.load("project")
    segment.write_bytes(original)
    assert store.load("project") == state
