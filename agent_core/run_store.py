from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, local
from typing import Any, BinaryIO, Protocol
from weakref import WeakValueDictionary

from agent_core.memory.segments import BATCH, read_batch, write_batch
from agent_core.run_models import AgentRunState


class RunExecutionBusyError(RuntimeError):
    """Raised when another worker already owns a run execution lock."""


_LOCK_REGISTRY_GUARD = Lock()
_LOCK_REGISTRY: WeakValueDictionary[str, Lock] = WeakValueDictionary()
_HISTORY = ("messages", "tool_history", "llm_calls")
_PREFIX_STEP = 12


def _encode(payload: object) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@dataclass
class _Snapshot:
    # Only the execution owner may reuse a prefix. Never retain mutable aliases to live state.
    digest: str | None = None
    lengths: dict[str, int] | None = None
    cleanup: bool = True
    fact_digest: bytes | None = None
    fact_pages: tuple[str, ...] = ()


class RunStore(Protocol):
    def create(self, state: AgentRunState) -> None: ...

    def save(self, state: AgentRunState) -> None: ...

    def load(self, *, namespace_id: str, run_id: str) -> AgentRunState | None: ...

    def list(self, *, namespace_id: str, parent_id: str | None = None) -> list[AgentRunState]: ...

    def acquire_execution(self, *, namespace_id: str, run_id: str) -> AbstractContextManager[None]: ...


class JsonFileRunStore:
    """Atomic JSON snapshots with optional immutable history prefixes during execution."""

    def __init__(self, root_directory: Path, *, incremental: bool = True) -> None:
        self.incremental = incremental
        self._local = local()
        self.root_directory = root_directory.resolve()
        self.root_directory.mkdir(parents=True, exist_ok=True)

    def create(self, state: AgentRunState) -> None:
        path = self._run_path(namespace_id=state.context.namespace_id, run_id=state.run_id)
        if path.exists():
            existing = self.load(namespace_id=state.context.namespace_id, run_id=state.run_id)
            if existing is not None and existing.to_dict() == state.to_dict():
                return
            raise FileExistsError(f"Run already exists: {state.run_id}")
        payload = state.to_dict()
        if self.incremental and state.checkpoint is not None and state.checkpoint.kind == "structured_task":
            self._pack_facts(path, payload["checkpoint"]["payload"])
        self._atomic_write(path, payload)

    def save(self, state: AgentRunState) -> None:
        path = self._run_path(namespace_id=state.context.namespace_id, run_id=state.run_id)
        payload = state.to_dict()
        if self.incremental and state.checkpoint is not None and state.checkpoint.kind == "structured_task":
            self._pack_facts(path, payload["checkpoint"]["payload"])
        snapshot: _Snapshot | None = getattr(self._local, "snapshots", {}).get(path)
        if snapshot is None:
            self._atomic_write(path, payload)
            return
        previous = snapshot.digest
        if (
            self.incremental and state.status == "running" and state.checkpoint is not None
            and state.checkpoint.kind == "structured_task"
        ):
            payload = self._pack_history(path, payload, snapshot)
        else:
            snapshot.digest = snapshot.lengths = None
        # The head is the only commit point. An interrupted replacement leaves the old prefix readable.
        self._atomic_write(path, payload)
        if snapshot.cleanup or previous != snapshot.digest:
            snapshot.cleanup = False
            for orphan in path.parent.glob("history-*.json"):
                if orphan.name != f"history-{snapshot.digest}.json" and _valid_digest(orphan.stem[8:]):
                    with suppress(OSError):
                        orphan.unlink()

    def _pack_facts(self, path: Path, checkpoint: dict[str, Any]) -> None:
        # A child references immutable pages directly, never a mutable or deletable parent.
        memory = checkpoint.get("task_memory")
        if not isinstance(memory, dict):
            return
        facts = memory.get("facts")
        if not isinstance(facts, dict) or len(facts) < BATCH:
            return
        items = list(facts.items())
        end = len(items) - len(items) % BATCH
        snapshot: _Snapshot | None = getattr(self._local, "snapshots", {}).get(path)
        digest = hashlib.sha256(_encode(facts)).digest()
        if snapshot is not None and digest == snapshot.fact_digest:
            refs = snapshot.fact_pages
        else:
            refs = tuple(
                write_batch(path.parent.parent / "facts", "task_facts", items[start:start + BATCH], self._atomic_write)
                for start in range(0, end, BATCH)
            )
            if snapshot is not None:
                snapshot.fact_digest = digest
                snapshot.fact_pages = refs
        packed = dict(memory)
        del packed["facts"]
        packed["fact_pages_v1"] = {
            "pages": refs, "tail": items[end:], "count": len(items), "sha256": digest.hex(),
        }
        checkpoint["task_memory"] = packed

    @staticmethod
    def _unpack_facts(path: Path, state: dict[str, Any]) -> None:
        checkpoint = state.get("checkpoint")
        if not isinstance(checkpoint, dict) or checkpoint.get("kind") != "structured_task":
            return
        memory = checkpoint["payload"].get("task_memory")
        if not isinstance(memory, dict) or "fact_pages_v1" not in memory:
            return
        manifest = memory.pop("fact_pages_v1")
        if not isinstance(manifest, dict) or not isinstance(manifest.get("pages"), list) or "facts" in memory:
            raise ValueError("Invalid task fact manifest")
        items = []
        try:
            for ref in manifest["pages"]:
                items.extend(read_batch(path.parent.parent / "facts", "task_facts", ref))
            items.extend(manifest["tail"])
            facts = dict(items)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("Missing or corrupt task fact page") from exc
        if (len(facts) != manifest.get("count") or len(facts) != len(items)
                or hashlib.sha256(_encode(facts)).hexdigest() != manifest.get("sha256")):
            raise ValueError("Incomplete task fact map")
        memory["facts"] = facts

    def _pack_history(
        self, path: Path, state: dict[str, Any], snapshot: _Snapshot,
    ) -> dict[str, Any]:
        checkpoint = state["checkpoint"]["payload"]
        if not all(isinstance(checkpoint.get(key), list) for key in _HISTORY):
            return state
        current = {key: checkpoint[key] for key in _HISTORY}
        lengths = snapshot.lengths
        if lengths is not None:
            prefix = {key: current[key][:lengths[key]] for key in _HISTORY}
            # JSON equality matters here, e.g. Python treats True and 1 as equal.
            if hashlib.sha256(_encode(prefix)).hexdigest() != snapshot.digest:
                lengths = snapshot.lengths = None
                snapshot.digest = None
        added = sum(len(current[key]) - (lengths[key] if lengths else 0) for key in _HISTORY)
        if added >= _PREFIX_STEP:
            data = _encode(current)
            digest = hashlib.sha256(data).hexdigest()
            self._atomic_write(path.with_name(f"history-{digest}.json"), current)
            snapshot.digest = digest
            lengths = snapshot.lengths = {key: len(current[key]) for key in _HISTORY}
        if lengths is None:
            return state
        # RunCheckpoint.to_dict() copies the payload mapping. Never edit its lists in place.
        for key in _HISTORY:
            checkpoint[key] = current[key][lengths[key]:]
        return {"history_sha256": snapshot.digest, "state_v1": state}

    @staticmethod
    def _read_state(path: Path) -> AgentRunState | None:
        while True:
            head = path.read_bytes()
            payload = json.loads(head)
            if not isinstance(payload, dict) or "state_v1" not in payload:
                if isinstance(payload, dict):
                    JsonFileRunStore._unpack_facts(path, payload)
                return AgentRunState.from_dict(payload)
            digest = payload.get("history_sha256")
            if not _valid_digest(digest):
                raise ValueError("Invalid run history reference")
            try:
                data = path.with_name(f"history-{digest}.json").read_bytes()
            except FileNotFoundError as exc:
                if path.read_bytes() != head:
                    continue  # Concurrent compaction committed a new head.
                raise ValueError("Missing run history prefix") from exc
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Corrupt run history prefix")
            base = json.loads(data)
            state = payload["state_v1"]
            checkpoint = state["checkpoint"]["payload"]
            for key in _HISTORY:
                checkpoint[key] = base[key] + checkpoint[key]
            if "task_facts" in base:
                checkpoint["task_memory"]["facts"] = base["task_facts"]
            JsonFileRunStore._unpack_facts(path, state)
            return AgentRunState.from_dict(state)

    def load(self, *, namespace_id: str, run_id: str) -> AgentRunState | None:
        path = self._run_path(namespace_id=namespace_id, run_id=run_id)
        if not path.exists():
            return None
        return self._read_state(path)

    def list(self, *, namespace_id: str, parent_id: str | None = None) -> list[AgentRunState]:
        directory = self._namespace_directory(namespace_id)
        if not directory.exists():
            return []
        states: list[AgentRunState] = []
        for path in directory.glob("*/state.json"):
            try:
                state = self._read_state(path)
            except (OSError, ValueError):
                continue
            if state is not None and (parent_id is None or state.context.parent_id == parent_id):
                states.append(state)
        return sorted(states, key=lambda item: item.created_at)

    @contextmanager
    def acquire_execution(self, *, namespace_id: str, run_id: str) -> Iterator[None]:
        lock_path = self._run_path(namespace_id=namespace_id, run_id=run_id).parent / ".execution.lock"
        lock_key = str(lock_path)
        thread_lock = _thread_lock(lock_key)
        if not thread_lock.acquire(blocking=False):
            raise RunExecutionBusyError(f"Agent run is already executing: {run_id}")
        handle = None
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            handle = lock_path.open("a+b")
            _ensure_lock_byte(handle)
            try:
                _lock_file_non_blocking(handle)
            except OSError as exc:
                raise RunExecutionBusyError(f"Agent run is already executing: {run_id}") from exc
            if not hasattr(self._local, "snapshots"):
                self._local.snapshots = {}
            path = lock_path.with_name("state.json")
            self._local.snapshots[path] = _Snapshot()
            try:
                yield
            finally:
                del self._local.snapshots[path]
                _unlock_file(handle)
        finally:
            if handle is not None:
                handle.close()
            thread_lock.release()

    def _namespace_directory(self, namespace_id: str) -> Path:
        return self.root_directory / _storage_key(namespace_id)

    def _run_path(self, *, namespace_id: str, run_id: str) -> Path:
        return self._namespace_directory(namespace_id) / _storage_key(run_id) / "state.json"

    def _atomic_write(self, path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with NamedTemporaryFile("wb", dir=path.parent, delete=False) as handle:
                temporary_path = Path(handle.name)
                handle.write(_encode(payload))
                handle.flush()
                os.fsync(handle.fileno())
            temporary_path.replace(path)
        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise


def _valid_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _storage_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _thread_lock(lock_key: str) -> Lock:
    with _LOCK_REGISTRY_GUARD:
        return _LOCK_REGISTRY.setdefault(lock_key, Lock())


def _ensure_lock_byte(handle: BinaryIO) -> None:
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"\0")
        handle.flush()
        os.fsync(handle.fileno())
    handle.seek(0)


def _lock_file_non_blocking(handle: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)  # type: ignore[attr-defined]


def _unlock_file(handle: BinaryIO) -> None:
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined]
