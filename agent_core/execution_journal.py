"""Append-only execution events and side-effect-free trajectory replay."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import local
from typing import TYPE_CHECKING, Any, Protocol

from agent_core.types import utc_now_iso

if TYPE_CHECKING:
    from agent_core.evidence import EvidencePolicy


@dataclass(frozen=True, slots=True)
class ExecutionEvent:
    namespace_id: str
    run_id: str
    sequence: int
    kind: str
    timestamp: str
    payload: dict[str, Any]
    correlation_id: str | None = None
    attempt_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExecutionJournal(Protocol):
    def append(
        self, *, namespace_id: str, run_id: str, kind: str, payload: dict[str, Any],
        correlation_id: str | None = None, attempt_id: str | None = None,
        deduplicate: bool = False,
    ) -> ExecutionEvent: ...

    def read(
        self, *, namespace_id: str, run_id: str, after_sequence: int = 0,
        before_sequence: int | None = None, limit: int = 100, kind: str | None = None,
        correlation_id: str | None = None, newest_first: bool = False,
    ) -> list[ExecutionEvent]: ...

    def purge_namespace(self, *, namespace_id: str) -> int: ...


def _serialize_payload(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


class SqliteExecutionJournal:
    """Local, durable event store with an atomic sequence per namespace and run."""

    def __init__(self, path: Path, *, wal: bool = True) -> None:
        self.path = path.resolve()
        self._local = local()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL" if wal else "PRAGMA journal_mode=DELETE").fetchone()
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS execution_events_v1 (
                    namespace_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    correlation_id TEXT,
                    attempt_id TEXT,
                    PRIMARY KEY (namespace_id, run_id, sequence)
                ) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS execution_events_kind_v1
                    ON execution_events_v1 (namespace_id, run_id, kind, sequence);
                CREATE INDEX IF NOT EXISTS execution_events_correlation_v1
                    ON execution_events_v1 (namespace_id, run_id, kind, correlation_id, sequence);
            """)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    @contextmanager
    def connection_scope(self) -> Iterator[sqlite3.Connection]:
        """Reuse only within a synchronous run on this thread. Never span a transaction across calls."""
        existing = getattr(self._local, "connection", None)
        if existing is not None:
            yield existing
            return
        with closing(self._connect()) as connection:
            self._local.connection = connection
            try:
                yield connection
            finally:
                del self._local.connection

    def append(
        self, *, namespace_id: str, run_id: str, kind: str, payload: dict[str, Any],
        correlation_id: str | None = None, attempt_id: str | None = None,
        deduplicate: bool = False,
    ) -> ExecutionEvent:
        if not namespace_id.strip() or not run_id.strip() or not kind.strip():
            raise ValueError("Event namespace, run and kind must be nonempty")
        if not isinstance(payload, dict):
            raise ValueError("Event payload must be a JSON object")
        serialized = _serialize_payload(payload)
        with self.connection_scope() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if deduplicate and correlation_id is not None:
                latest = connection.execute(
                    """SELECT * FROM execution_events_v1
                    WHERE namespace_id = ? AND run_id = ? AND kind = ? AND correlation_id = ?
                    ORDER BY sequence DESC LIMIT 1""",
                    (namespace_id, run_id, kind, correlation_id),
                ).fetchone()
                if latest is not None and latest["payload"] == serialized:
                    return self._event(latest)
            sequence = connection.execute(
                """SELECT COALESCE(MAX(sequence), 0) + 1 FROM execution_events_v1
                WHERE namespace_id = ? AND run_id = ?""",
                (namespace_id, run_id),
            ).fetchone()[0]
            timestamp = utc_now_iso()
            connection.execute(
                """INSERT INTO execution_events_v1
                (namespace_id, run_id, sequence, kind, timestamp, payload, correlation_id, attempt_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (namespace_id, run_id, sequence, kind, timestamp, serialized, correlation_id, attempt_id),
            )
        return ExecutionEvent(
            namespace_id, run_id, sequence, kind, timestamp, json.loads(serialized), correlation_id, attempt_id,
        )

    def read(
        self, *, namespace_id: str, run_id: str, after_sequence: int = 0,
        before_sequence: int | None = None, limit: int = 100, kind: str | None = None,
        correlation_id: str | None = None, newest_first: bool = False,
    ) -> list[ExecutionEvent]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1_000:
            raise ValueError("Journal page limit must be an integer from 1 to 1000")
        filters = ["namespace_id = ?", "run_id = ?", "sequence > ?"]
        params: list[str | int] = [namespace_id, run_id, after_sequence]
        for column, value, operator in (
            ("sequence", before_sequence, "<"),
            ("kind", kind, "="),
            ("correlation_id", correlation_id, "="),
        ):
            if value is not None:
                filters.append(f"{column} {operator} ?")
                params.append(value)
        direction = "DESC" if newest_first else "ASC"
        with self.connection_scope() as connection:
            rows = connection.execute(
                f"SELECT * FROM execution_events_v1 WHERE {' AND '.join(filters)} ORDER BY sequence {direction} LIMIT ?",
                [*params, limit],
            ).fetchall()
        return [self._event(row) for row in rows]

    def purge_namespace(self, *, namespace_id: str) -> int:
        """Remove one application's events as an explicit retention operation."""
        if not namespace_id.strip():
            raise ValueError("Event namespace must be nonempty")
        with self.connection_scope() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                "DELETE FROM execution_events_v1 WHERE namespace_id = ?",
                (namespace_id,),
            )
            return cursor.rowcount

    def replay(self, *, namespace_id: str, run_id: str) -> Iterator[ExecutionEvent]:
        return iter_execution_events(self, namespace_id=namespace_id, run_id=run_id)

    @staticmethod
    def _event(row: sqlite3.Row) -> ExecutionEvent:
        return ExecutionEvent(
            row["namespace_id"], row["run_id"], row["sequence"], row["kind"], row["timestamp"],
            json.loads(row["payload"]), row["correlation_id"], row["attempt_id"],
        )


@dataclass(frozen=True, slots=True)
class ExecutionJournalScope:
    journal: ExecutionJournal
    namespace_id: str
    run_id: str
    attempt_id: str | None = None
    evidence_policy: EvidencePolicy | None = None


_active_scope: ContextVar[ExecutionJournalScope | None] = ContextVar("agent_core_execution_journal", default=None)


@contextmanager
def execution_journal_scope(
    journal: ExecutionJournal | None, *, namespace_id: str, run_id: str,
    attempt_id: str | None = None, evidence_policy: EvidencePolicy | None = None,
) -> Iterator[ExecutionJournalScope | None]:
    scope = (
        ExecutionJournalScope(journal, namespace_id, run_id, attempt_id, evidence_policy)
        if journal is not None else None
    )
    token = _active_scope.set(scope)
    try:
        with journal.connection_scope() if isinstance(journal, SqliteExecutionJournal) else nullcontext():
            yield scope
    finally:
        _active_scope.reset(token)


def active_execution_journal() -> ExecutionJournalScope | None:
    return _active_scope.get()


def record_execution_event(
    kind: str, payload: dict[str, Any], *, correlation_id: str | None = None,
) -> ExecutionEvent | None:
    scope = active_execution_journal()
    if scope is None:
        return None
    return scope.journal.append(
        namespace_id=scope.namespace_id, run_id=scope.run_id, kind=kind, payload=payload,
        correlation_id=correlation_id, attempt_id=scope.attempt_id,
    )


def iter_execution_events(
    journal: ExecutionJournal, *, namespace_id: str, run_id: str,
) -> Iterator[ExecutionEvent]:
    """Yield a fixed prefix in sequence order without contacting the environment."""
    latest = journal.read(namespace_id=namespace_id, run_id=run_id, limit=1, newest_first=True)
    if not latest:
        return
    through = latest[0].sequence
    cursor = 0
    while cursor < through:
        page = journal.read(
            namespace_id=namespace_id, run_id=run_id,
            after_sequence=cursor, before_sequence=through + 1, limit=100,
        )
        if not page:
            return
        yield from page
        cursor = page[-1].sequence


@dataclass(slots=True)
class ExecutionReplay:
    namespace_id: str
    run_id: str
    last_sequence: int = 0
    status: str | None = None
    outcome: str | None = None
    stop_reason: str | None = None
    checkpoint_sequence: int | None = None
    phase: str | None = None
    pending: dict[str, Any] | None = None
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    tools: dict[str, dict[str, Any]] = field(default_factory=dict)
    candidates: dict[str, dict[str, Any]] = field(default_factory=dict)
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def replay_execution(journal: ExecutionJournal, *, namespace_id: str, run_id: str) -> ExecutionReplay:
    """Reconstruct recorded lifecycle and report incomplete correlations for inspection."""
    result = ExecutionReplay(namespace_id, run_id)
    for event in iter_execution_events(journal, namespace_id=namespace_id, run_id=run_id):
        if event.sequence != result.last_sequence + 1:
            result.issues.append(f"Journal sequence gap before event {event.sequence}")
        result.last_sequence = event.sequence
        _apply_event(result, event)
    return result


def _apply_event(result: ExecutionReplay, event: ExecutionEvent) -> None:
    payload = event.payload
    if event.kind in {"run.started", "run.resumed"}:
        result.status = "running"
        result.outcome = None
        result.stop_reason = None
        result.pending = None
    elif event.kind == "run.pending":
        result.status = "pending"
        result.pending = dict(payload)
    elif event.kind == "run.terminated":
        result.status = payload.get("status")
        result.outcome = payload.get("outcome")
        result.stop_reason = payload.get("reason")
        result.pending = None
    elif event.kind == "run.checkpointed":
        sequence = payload.get("checkpoint_sequence")
        if (
            isinstance(sequence, int) and result.checkpoint_sequence is not None
            and sequence < result.checkpoint_sequence
        ):
            result.issues.append(f"Event {event.sequence} regressed the checkpoint sequence")
        result.checkpoint_sequence = payload.get("checkpoint_sequence")
        result.phase = payload.get("phase")
    elif event.kind in {"model.requested", "model.completed", "model.failed"}:
        _replay_correlated(result, result.models, event, event.correlation_id, {"model.requested"})
    elif event.kind.startswith("model.attempt_") or event.kind == "model.retry_scheduled":
        _apply_model_attempt(result, event)
    elif event.kind.startswith("tool."):
        key = payload.get("operation_id") or event.correlation_id or payload.get("tool_call_id")
        _replay_correlated(result, result.tools, event, key, {"tool.proposed", "tool.authorized", "tool.started"})
    elif event.kind in {"candidate.submitted", "candidate.validated"}:
        candidate_id = payload.get("candidate_id") or event.correlation_id
        _replay_correlated(result, result.candidates, event, candidate_id, {"candidate.submitted"})
    elif event.kind == "evidence.recorded":
        evidence_id = payload.get("evidence_id")
        _replay_correlated(result, result.evidence, event, evidence_id, {"evidence.recorded"})
        source_id = payload.get("source_id")
        if payload.get("kind") == "tool_observation" and isinstance(source_id, str) and source_id in result.tools:
            result.tools[source_id]["evidence_id"] = evidence_id


def _replay_correlated(
    result: ExecutionReplay, table: dict[str, dict[str, Any]], event: ExecutionEvent,
    key: object, entry_kinds: set[str],
) -> None:
    if not isinstance(key, str) or not key:
        result.issues.append(f"Event {event.sequence} ({event.kind}) has no correlation ID")
        return
    previous = table.get(key)
    if previous is None and event.kind not in entry_kinds:
        result.issues.append(f"Event {event.sequence} ({event.kind}) has no matching start for {key}")
    identity_fields = ("tool_name", "tool_call_id", "candidate_id")
    if previous is not None and any(
        field in event.payload and field in previous and event.payload[field] != previous[field]
        for field in identity_fields
    ):
        result.issues.append(f"Event {event.sequence} ({event.kind}) conflicts with earlier identity for {key}")
    table[key] = {**(previous or {}), **event.payload, "event_kind": event.kind, "sequence": event.sequence}


def _apply_model_attempt(result: ExecutionReplay, event: ExecutionEvent) -> None:
    call_id = event.correlation_id
    if call_id is None or call_id not in result.models:
        result.issues.append(f"Event {event.sequence} ({event.kind}) has no matching model request")
        return
    model = result.models[call_id]
    observation = {**event.payload, "event_kind": event.kind, "sequence": event.sequence}
    if event.kind == "model.retry_scheduled":
        model.setdefault("retries", []).append(observation)
        return
    attempt = event.payload.get("physical_attempt")
    if not isinstance(attempt, int) or attempt < 1:
        result.issues.append(f"Event {event.sequence} ({event.kind}) has no physical attempt index")
        return
    attempts = model.setdefault("attempts", {})
    attempt_key = str(attempt)
    previous = attempts.get(attempt_key)
    if previous is None and event.kind != "model.attempt_started":
        result.issues.append(f"Event {event.sequence} ({event.kind}) has no matching physical attempt")
    attempts[attempt_key] = {**(previous or {}), **observation}
