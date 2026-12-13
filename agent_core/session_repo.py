from __future__ import annotations

import json
import os
from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Protocol

from agent_core.logging_utils import get_logger
from agent_core.memory.context_block import ContextBlock
from agent_core.memory.journal import IncrementalMemoryJournal
from agent_core.memory.segments import read_segments, referenced_segments, write_segments
from agent_core.run_store import JsonFileRunStore, RunExecutionBusyError
from agent_core.run_trace import RunTrace
from agent_core.types import SessionState, build_empty_session_state

logger = get_logger(__name__)
_NAMESPACE_KEY_PREFIX = "agent-core-namespace:"


class SessionConflictError(RuntimeError):
    """A newer session revision or another worker owns the requested session."""


def normalize_session_namespace(namespace_id: str | None) -> str | None:
    return namespace_id if namespace_id not in {None, "default"} else None


def _custom_store_key(session_id: str, namespace_id: str | None) -> str:
    if namespace_id is None:
        if session_id.startswith(_NAMESPACE_KEY_PREFIX):
            raise ValueError("Session ID uses a reserved storage prefix")
        return session_id
    encoded = urlsafe_b64encode(json.dumps([namespace_id, session_id], ensure_ascii=True).encode()).decode()
    return _NAMESPACE_KEY_PREFIX + encoded


def _session_revision(state: SessionState) -> int:
    revision = state.get("meta", {}).get("revision", 0)
    return revision if isinstance(revision, int) and not isinstance(revision, bool) and revision >= 0 else 0


class SessionStore(Protocol):
    storage_backend: str

    def load(self, session_id: str) -> SessionState: ...

    def save(self, session_id: str, state: SessionState) -> None: ...

    def save_run_trace(self, session_id: str, trace_payload: dict[str, object]) -> None: ...

    def load_run_trace(self, session_id: str, run_id: str) -> dict[str, object] | None: ...

    def list_run_traces(self, session_id: str) -> list[dict[str, object]]: ...

    def list_session_ids(self) -> list[str]: ...

    def describe(self) -> dict[str, object]: ...


class SessionRepository:
    """Facade around the configured session storage implementation."""

    def __init__(self, session_file: Path | None = None, *, store: SessionStore | None = None) -> None:
        if store is None:
            if session_file is None:
                raise ValueError("SessionRepository requires either a session_file or a store")
            store = JsonFileSessionStore(session_file)
        elif session_file is not None:
            raise ValueError("Provide either session_file or store, not both")

        self.store = store

    @property
    def storage_backend(self) -> str:
        return self.store.storage_backend

    @property
    def session_directory(self) -> Path:
        session_directory = getattr(self.store, "session_directory", None)
        if isinstance(session_directory, Path):
            return session_directory
        raise AttributeError("The configured session store does not expose a filesystem session_directory")

    def load(self, session_id: str, *, namespace_id: str | None = None) -> SessionState:
        ns = normalize_session_namespace(namespace_id)
        if isinstance(self.store, JsonFileSessionStore) and ns is not None:
            return self.store.load(session_id, namespace_id=ns)
        state = self.store.load(_custom_store_key(session_id, ns))
        if ns is not None:
            state = {**state, "meta": {**state.get("meta", {}), "session_id": session_id, "namespace_id": ns}}
        return state

    def save(self, session_id: str, state: SessionState, *, namespace_id: str | None = None) -> None:
        ns = normalize_session_namespace(namespace_id)
        if isinstance(self.store, JsonFileSessionStore) and ns is not None:
            self.store.save(session_id, state, namespace_id=ns)
        else:
            self.store.save(_custom_store_key(session_id, ns), state)

    def save_run_trace(
        self, session_id: str, trace_payload: dict[str, object], *, namespace_id: str | None = None,
    ) -> None:
        ns = normalize_session_namespace(namespace_id)
        if isinstance(self.store, JsonFileSessionStore) and ns is not None:
            self.store.save_run_trace(session_id, trace_payload, namespace_id=ns)
        else:
            self.store.save_run_trace(_custom_store_key(session_id, ns), trace_payload)

    def load_run_trace(
        self, session_id: str, run_id: str, *, namespace_id: str | None = None,
    ) -> dict[str, object] | None:
        ns = normalize_session_namespace(namespace_id)
        if isinstance(self.store, JsonFileSessionStore) and ns is not None:
            return self.store.load_run_trace(session_id, run_id, namespace_id=ns)
        return self.store.load_run_trace(_custom_store_key(session_id, ns), run_id)

    def list_run_traces(self, session_id: str, *, namespace_id: str | None = None) -> list[dict[str, object]]:
        ns = normalize_session_namespace(namespace_id)
        if isinstance(self.store, JsonFileSessionStore) and ns is not None:
            return self.store.list_run_traces(session_id, namespace_id=ns)
        return self.store.list_run_traces(_custom_store_key(session_id, ns))

    def list_session_ids(self, *, namespace_id: str | None = None) -> list[str]:
        ns = normalize_session_namespace(namespace_id)
        if isinstance(self.store, JsonFileSessionStore) and ns is not None:
            return self.store.list_session_ids(namespace_id=ns)
        ids = self.store.list_session_ids()
        if ns is None:
            return [session_id for session_id in ids if not session_id.startswith(_NAMESPACE_KEY_PREFIX)]
        decoded = (
            json.loads(urlsafe_b64decode(session_id.removeprefix(_NAMESPACE_KEY_PREFIX)))
            for session_id in ids if session_id.startswith(_NAMESPACE_KEY_PREFIX)
        )
        return sorted(session_id for namespace, session_id in decoded if namespace == ns)

    def acquire_session(self, session_id: str, *, namespace_id: str | None = None) -> AbstractContextManager[None]:
        if isinstance(self.store, JsonFileSessionStore):
            return self.store.acquire_session(session_id, namespace_id=normalize_session_namespace(namespace_id))
        return nullcontext()

    def describe(self) -> dict[str, object]:
        return self.store.describe()


class JsonFileSessionStore:
    def __init__(self, session_file: Path, *, incremental: bool = True) -> None:
        self.incremental = incremental
        self.default_session_file = session_file
        self.default_session_file.parent.mkdir(parents=True, exist_ok=True)
        self.session_directory = self.default_session_file.parent
        self.session_directory.mkdir(parents=True, exist_ok=True)
        self.storage_backend = "json"
        self._scope_locks = JsonFileRunStore(self.session_directory / ".session-scope-locks")
        self._write_locks = JsonFileRunStore(self.session_directory / ".session-write-locks")
        logger.debug(
            "Session repository ready",
            extra={
                "default_session_file": str(self.default_session_file),
                "session_directory": str(self.session_directory),
            },
        )

    def load(self, session_id: str, *, namespace_id: str | None = None) -> SessionState:
        namespace_id = normalize_session_namespace(namespace_id)
        session_file = self._resolve_session_file(session_id, namespace_id=namespace_id)
        if not session_file.exists():
            logger.info("Session file does not exist yet; using empty state", extra={"session_file": str(session_file)})
            return build_empty_session_state(session_id=session_id, storage_backend=self.storage_backend)

        logger.debug("Loading session file", extra={"session_file": str(session_file), "session_id": session_id})
        try:
            with session_file.open("r", encoding="utf-8") as fh:
                state = json.load(fh)
        except json.JSONDecodeError:
            backup_path = self._quarantine_corrupt_file(session_file)
            logger.error(
                "Session file is corrupt; quarantined and replaced with empty state",
                extra={"session_file": str(session_file), "backup_path": str(backup_path)},
            )
            return build_empty_session_state(session_id=session_id, storage_backend=self.storage_backend)
        if isinstance(state, dict):
            try:
                read_segments(session_file.parent / "segments", state)
            except FileNotFoundError:
                # A concurrent reset can retire the old generation after we read its head.
                state = json.loads(session_file.read_bytes())
                read_segments(session_file.parent / "segments", state)
        normalized = self._normalize_state(state, session_id=session_id)
        normalized_meta = normalized.setdefault("meta", {})
        observed_session_id = normalized_meta.get("session_id")
        if observed_session_id is not None and observed_session_id != session_id:
            raise SessionConflictError(f"Stored identity differs for session {session_id!r}")
        if namespace_id is not None and normalized_meta.get("namespace_id") != namespace_id:
            raise SessionConflictError(f"Stored namespace differs for session {session_id!r}")
        normalized_meta["session_id"] = session_id
        normalized_meta["storage_backend"] = self.storage_backend
        logger.info(
            "Loaded session state",
            extra={
                "tool_history_count": len(normalized.get("tool_history", [])),
                "domain_state_count": len(normalized.get("domain_state", {})),
                "context_block_count": len(normalized.get("context_blocks", [])),
            },
        )
        return normalized

    @contextmanager
    def acquire_session(self, session_id: str, *, namespace_id: str | None = None) -> Iterator[None]:
        session_file = self._resolve_session_file(session_id, namespace_id=namespace_id)
        try:
            with self._scope_locks.acquire_execution(namespace_id="session", run_id=str(session_file.resolve())):
                yield
        except RunExecutionBusyError as exc:
            raise SessionConflictError(f"Another worker is executing session {session_id!r}") from exc

    def save(self, session_id: str, state: SessionState, *, namespace_id: str | None = None) -> None:
        # Replace-on-write avoids leaving a partially written session file behind on normal save paths.
        namespace_id = normalize_session_namespace(namespace_id)
        session_file = self._resolve_session_file(session_id, namespace_id=namespace_id)
        logger.trace("Saving session state", extra={"session_file": str(session_file), "session_id": session_id})
        expected = _session_revision(state)
        try:
            with self._write_locks.acquire_execution(namespace_id="session", run_id=str(session_file.resolve())):
                actual = 0
                stored: Any = None
                if session_file.exists():
                    stored = json.loads(session_file.read_bytes())
                    current = stored.get("meta") if isinstance(stored, dict) else None
                    if isinstance(current, dict):
                        if current.get("session_id") not in (None, session_id) or (
                            namespace_id is not None and current.get("namespace_id") != namespace_id
                        ):
                            raise SessionConflictError(f"Stored identity differs for session {session_id!r}")
                        actual = _session_revision(stored)
                if expected != actual:
                    raise SessionConflictError(f"Stale session revision for {session_id!r}: expected {expected}, found {actual}")
                meta = {**state.get("meta", {}), "session_id": session_id, "revision": actual + 1}
                if namespace_id is not None:
                    meta["namespace_id"] = namespace_id
                head: dict[str, Any] = {**state, "meta": meta}
                if self.incremental:
                    head = write_segments(session_file.parent / "segments", head, self._atomic_write_json)
                self._atomic_write_json(session_file, head)
                state.setdefault("meta", {}).update(meta)
                for digest in referenced_segments(stored) - referenced_segments(head):
                    try:
                        (session_file.parent / "segments" / f"{digest}.json").unlink(missing_ok=True)
                    except OSError:
                        logger.warning("Could not retire an unused session segment")
        except RunExecutionBusyError as exc:
            raise SessionConflictError(f"Another worker is writing session {session_id!r}") from exc

    def save_run_trace(
        self, session_id: str, trace_payload: dict[str, object], *, namespace_id: str | None = None,
    ) -> None:
        run_id = trace_payload.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("Run trace payload must include a non-empty run_id")

        trace_file = self._resolve_trace_file(session_id=session_id, run_id=run_id, namespace_id=namespace_id)
        logger.trace(
            "Saving run trace",
            extra={"trace_file": str(trace_file), "session_id": session_id, "run_id": run_id},
        )
        self._atomic_write_json(trace_file, trace_payload)

    def load_run_trace(
        self, session_id: str, run_id: str, *, namespace_id: str | None = None,
    ) -> dict[str, object] | None:
        trace_file = self._resolve_trace_file(session_id=session_id, run_id=run_id, namespace_id=namespace_id)
        if not trace_file.exists():
            return None
        try:
            with trace_file.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except json.JSONDecodeError:
            backup_path = self._quarantine_corrupt_file(trace_file)
            logger.error(
                "Run trace file is corrupt; quarantined",
                extra={"trace_file": str(trace_file), "backup_path": str(backup_path)},
            )
            return None
        return payload if isinstance(payload, dict) else None

    def list_run_traces(self, session_id: str, *, namespace_id: str | None = None) -> list[dict[str, object]]:
        trace_dir = self._resolve_trace_directory(session_id, namespace_id=namespace_id)
        if not trace_dir.exists():
            return []

        summaries: list[dict[str, object]] = []
        for trace_file in trace_dir.glob("*.json"):
            try:
                with trace_file.open("r", encoding="utf-8") as fh:
                    payload = json.load(fh)
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt run trace in list operation", extra={"trace_file": str(trace_file)})
                continue
            trace = RunTrace.from_any(payload)
            if trace is not None:
                summaries.append(trace.to_summary_dict())

        return sorted(
            summaries,
            key=lambda item: str(item.get("started_at") or ""),
            reverse=True,
        )

    def list_session_ids(self, *, namespace_id: str | None = None) -> list[str]:
        namespace_id = normalize_session_namespace(namespace_id)
        session_ids: set[str] = set()
        namespace_directory = self._namespace_directory(namespace_id)
        if not namespace_directory.exists():
            return []
        for session_dir in namespace_directory.iterdir():
            if not session_dir.is_dir():
                continue
            session_file = session_dir / f"{session_dir.name}.json"
            if not session_file.exists():
                continue
            if namespace_id is None:
                session_ids.add(session_dir.name)
                continue
            try:
                state = json.loads(session_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            meta = state.get("meta") if isinstance(state, dict) else None
            if isinstance(meta, dict) and meta.get("namespace_id") == namespace_id:
                session_id = meta.get("session_id")
                if isinstance(session_id, str):
                    session_ids.add(session_id)
        return sorted(session_ids)

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.storage_backend,
            "session_directory": str(self.session_directory),
            "default_session_file": str(self.default_session_file),
        }

    def _normalize_state(self, state: object, *, session_id: str) -> SessionState:
        normalized = build_empty_session_state(
            session_id=session_id,
            storage_backend=self.storage_backend,
        )
        if not isinstance(state, dict):
            logger.info("Loaded session state is not a dictionary; falling back to empty state")
            return normalized

        tool_history = state.get("tool_history", [])
        if isinstance(tool_history, list):
            normalized["tool_history"] = [item for item in tool_history if isinstance(item, dict)]
        elif "tool_history" in state:
            logger.info("Loaded session field is not a list; resetting field", extra={"field": "tool_history"})

        for key in ("active_block_ids", "overflow_block_ids"):
            value = state.get(key, [])
            if isinstance(value, list):
                normalized[key] = [item for item in value if isinstance(item, str)]
            elif key in state:
                logger.info("Loaded session field is not a list; resetting field", extra={"field": key})

        context_blocks = state.get("context_blocks", [])
        normalized_blocks: list[dict[str, object]] = []
        if isinstance(context_blocks, list):
            normalized_blocks = [
                block.to_dict() for item in context_blocks if (block := ContextBlock.from_dict(item)) is not None
            ]
        elif "context_blocks" in state:
            logger.info("Loaded session context_blocks field is not a list; resetting context_blocks")

        domain_state = state.get("domain_state", {})
        if isinstance(domain_state, dict):
            normalized["domain_state"] = domain_state
        else:
            logger.info("Loaded session domain_state field is not a dictionary; resetting domain_state")

        execution_scope = state.get("execution_scope")
        if isinstance(execution_scope, dict):
            normalized["execution_scope"] = execution_scope
        elif "execution_scope" in state:
            logger.info("Loaded session execution_scope field is not a dictionary; resetting execution_scope")

        meta = state.get("meta", {})
        if isinstance(meta, dict):
            normalized["meta"].update(meta)
        else:
            logger.info("Loaded session meta field is not a dictionary; resetting meta")

        normalized["context_blocks"] = normalized_blocks

        memory = IncrementalMemoryJournal.from_any(
            state.get("memory"),
            thread_id=session_id,
        )
        normalized["memory"] = memory.to_dict()

        return normalized

    def _resolve_session_file(self, session_id: str, *, namespace_id: str | None = None) -> Path:
        directory = self._resolve_session_directory(session_id, namespace_id=namespace_id)
        return directory / f"{directory.name}.json"

    def _namespace_directory(self, namespace_id: str | None) -> Path:
        if namespace_id is None:
            return self.session_directory
        return self.session_directory / ".namespaces" / sha256(namespace_id.encode()).hexdigest()

    def _resolve_session_directory(self, session_id: str, *, namespace_id: str | None = None) -> Path:
        namespace_id = normalize_session_namespace(namespace_id)
        key = self._sanitize_session_id(session_id) if namespace_id is None else sha256(session_id.encode()).hexdigest()
        return self._namespace_directory(namespace_id) / key

    def _resolve_trace_directory(self, session_id: str, *, namespace_id: str | None = None) -> Path:
        return self._resolve_session_directory(session_id, namespace_id=namespace_id) / "traces"

    def _resolve_trace_file(self, *, session_id: str, run_id: str, namespace_id: str | None = None) -> Path:
        trace_dir = self._resolve_trace_directory(session_id, namespace_id=namespace_id)
        key = self._sanitize_session_id(run_id) if namespace_id in {None, "default"} else sha256(run_id.encode()).hexdigest()
        return trace_dir / f"{key}.json"

    def _sanitize_session_id(self, session_id: str) -> str:
        sanitized = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in session_id).strip("._")
        return sanitized or "default"

    def _quarantine_corrupt_file(self, session_file: Path) -> Path:
        suffix = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        backup_path = session_file.with_suffix(f"{session_file.suffix}.corrupt.{suffix}")
        session_file.replace(backup_path)
        return backup_path

    def _atomic_write_json(self, path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
                temporary_path = Path(handle.name)
                json.dump(payload, handle, separators=(",", ":"), ensure_ascii=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            temporary_path.replace(path)
        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise
        self._fsync_directory(path.parent)

    def _fsync_directory(self, directory: Path) -> None:
        try:
            directory_fd = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_fd)
        except OSError:
            pass
        finally:
            os.close(directory_fd)
