"""Run-scoped evidence records with stable references and bounded lookup."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from agent_core.execution_journal import ExecutionEvent, ExecutionJournal, active_execution_journal
from agent_core.llm.base import LLMToolDefinition
from agent_core.types import ToolResult

EVIDENCE_TOOL_NAME = "agent_core_read_evidence"
_EVIDENCE_EVENT_KIND = "evidence.recorded"
_EVIDENCE_KINDS = ("tool_observation", "interpretation", "claim", "hypothesis", "validation", "verified_conclusion")
EvidenceKind = Literal[
    "tool_observation", "interpretation", "claim", "hypothesis", "validation", "verified_conclusion",
]


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _byte_preview(value: str, limit: int) -> str:
    return value.encode("utf-8")[:limit].decode("utf-8", errors="ignore")


@dataclass(frozen=True, slots=True)
class EvidencePolicy:
    """Opt in to retaining sensitive content in the local journal."""

    include_arguments: bool = False
    preview_bytes: int = 0
    retain_model_responses: bool = False
    max_reads_per_run: int = 40

    def __post_init__(self) -> None:
        if not isinstance(self.include_arguments, bool):
            raise ValueError("include_arguments must be a boolean")
        if isinstance(self.preview_bytes, bool) or not isinstance(self.preview_bytes, int):
            raise ValueError("preview_bytes must be an integer from 0 to 4096")
        if not 0 <= self.preview_bytes <= 4_096:
            raise ValueError("preview_bytes must be an integer from 0 to 4096")
        if not isinstance(self.retain_model_responses, bool):
            raise ValueError("retain_model_responses must be a boolean")
        if type(self.max_reads_per_run) is not int or not 0 <= self.max_reads_per_run <= 1_000:
            raise ValueError("max_reads_per_run must be an integer from 0 to 1000")


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    evidence_id: str
    sequence: int
    recorded_at: str
    kind: EvidenceKind
    source: str
    source_id: str
    status: str
    tool_call_id: str | None = None
    artifact_id: str | None = None
    content_sha256: str | None = None
    arguments_sha256: str | None = None
    scope_fingerprint: str | None = None
    environment_revision: str | None = None
    preview: str | None = None
    related_evidence_ids: tuple[str, ...] = ()
    arguments: dict[str, Any] | None = None

    def to_dict(self, *, include_arguments: bool = False) -> dict[str, Any]:
        value: dict[str, Any] = {
            "evidence_id": self.evidence_id,
            "sequence": self.sequence,
            "recorded_at": self.recorded_at,
            "kind": self.kind,
            "source": self.source,
            "source_id": self.source_id,
            "status": self.status,
            "tool_call_id": self.tool_call_id,
            "artifact_id": self.artifact_id,
            "content_sha256": self.content_sha256,
            "arguments_sha256": self.arguments_sha256,
            "scope_fingerprint": self.scope_fingerprint,
            "environment_revision": self.environment_revision,
            "preview": self.preview,
            "related_evidence_ids": list(self.related_evidence_ids),
        }
        if include_arguments and self.arguments is not None:
            value["arguments"] = dict(self.arguments)
        return {key: item for key, item in value.items() if item is not None}

    @classmethod
    def _from_event(cls, event: ExecutionEvent) -> EvidenceRecord:
        return cls(
            evidence_id=event.payload["evidence_id"],
            sequence=event.sequence,
            recorded_at=event.timestamp,
            kind=event.payload["kind"],
            source=event.payload["source"],
            source_id=event.payload["source_id"],
            status=event.payload["status"],
            tool_call_id=event.payload.get("tool_call_id"),
            artifact_id=event.payload.get("artifact_id"),
            content_sha256=event.payload.get("content_sha256"),
            arguments_sha256=event.payload.get("arguments_sha256"),
            scope_fingerprint=event.payload.get("scope_fingerprint"),
            environment_revision=event.payload.get("environment_revision"),
            preview=event.payload.get("preview"),
            related_evidence_ids=tuple(event.payload.get("related_evidence_ids", ())),
            arguments=event.payload.get("arguments"),
        )


@dataclass(frozen=True, slots=True)
class EvidencePage:
    """Serialized records and an exclusive cursor for older matching history."""

    records: tuple[dict[str, Any], ...]
    next_before_sequence: int | None = None

    def to_content(self) -> str:
        return _json({
            "kind": "evidence_page", "records": self.records,
            "next_before_sequence": self.next_before_sequence,
        })


class EvidenceLedger:
    """Append evidence revisions to the execution journal in the same run scope."""

    def __init__(self, journal: ExecutionJournal, *, policy: EvidencePolicy | None = None) -> None:
        self.journal = journal
        self.policy = policy or EvidencePolicy()

    def record(
        self, *, namespace_id: str, run_id: str, kind: EvidenceKind, source: str, source_id: str,
        status: str, content: str | None = None, artifact_id: str | None = None,
        tool_call_id: str | None = None, arguments: dict[str, Any] | None = None,
        related_evidence_ids: Sequence[str] = (), attempt_id: str | None = None,
        scope_fingerprint: str | None = None, environment_revision: str | None = None,
    ) -> EvidenceRecord:
        if kind not in _EVIDENCE_KINDS:
            raise ValueError(f"Unsupported evidence kind: {kind}")
        for name, value in (("source", source), ("source_id", source_id), ("status", status)):
            if not value.strip() or len(value.encode("utf-8")) > 512:
                raise ValueError(f"Evidence {name} must be nonempty and at most 512 bytes")
        if len(related_evidence_ids) > 32 or any(len(value.encode("utf-8")) > 128 for value in related_evidence_ids):
            raise ValueError("Evidence contains too many related references or one exceeds 128 bytes")

        evidence_id = "ev_" + _digest(_json([namespace_id, run_id, kind, source, source_id]))
        argument_json = _json(arguments) if arguments is not None else None
        payload: dict[str, Any] = {
            "kind": kind, "evidence_id": evidence_id, "source": source, "source_id": source_id,
            "status": status, "artifact_id": artifact_id, "tool_call_id": tool_call_id,
            "content_sha256": _digest(content) if content is not None else None,
            "arguments_sha256": _digest(argument_json) if argument_json is not None else None,
            "scope_fingerprint": scope_fingerprint, "environment_revision": environment_revision,
            "related_evidence_ids": list(dict.fromkeys(related_evidence_ids)),
        }
        if content is not None and self.policy.preview_bytes:
            payload["preview"] = _byte_preview(content, self.policy.preview_bytes)
        if self.policy.include_arguments and argument_json is not None and len(argument_json) <= 16_384:
            payload["arguments"] = arguments
        event = self.journal.append(
            namespace_id=namespace_id, run_id=run_id, kind=_EVIDENCE_EVENT_KIND, payload=payload,
            correlation_id=evidence_id, attempt_id=attempt_id, deduplicate=True,
        )
        return EvidenceRecord._from_event(event)

    def get(self, *, namespace_id: str, run_id: str, evidence_id: str) -> EvidenceRecord | None:
        events = self.journal.read(
            namespace_id=namespace_id, run_id=run_id, kind=_EVIDENCE_EVENT_KIND,
            correlation_id=evidence_id, limit=1, newest_first=True,
        )
        return EvidenceRecord._from_event(events[0]) if events else None

    def retrieve(
        self, *, namespace_id: str, run_id: str, query: str = "", kind: EvidenceKind | None = None,
        status: str | None = None, before_sequence: int | None = None, limit: int = 10, max_bytes: int = 4_096,
        tool_call_id: str | None = None, action_id: str | None = None, scope_fingerprint: str | None = None,
    ) -> EvidencePage:
        """Search a bounded recent window for matching revisions, newest first."""
        _page_bounds(limit=limit, max_bytes=max_bytes)
        if len(query) > 256 or (status is not None and len(status) > 256):
            raise ValueError("Evidence query and status must be at most 256 characters")
        if kind is not None and kind not in _EVIDENCE_KINDS:
            raise ValueError(f"Unsupported evidence kind: {kind}")
        if before_sequence is not None and (
            isinstance(before_sequence, bool) or not isinstance(before_sequence, int)
            or not 1 <= before_sequence <= 2**63 - 1
        ):
            raise ValueError("before_sequence must be a positive journal sequence")
        scan_limit = max(32, limit * 4)
        events = self.journal.read(
            namespace_id=namespace_id, run_id=run_id, kind=_EVIDENCE_EVENT_KIND,
            before_sequence=before_sequence, limit=scan_limit + 1, newest_first=True,
        )
        records: list[dict[str, Any]] = []
        for index, event in enumerate(events[:scan_limit]):
            record = EvidenceRecord._from_event(event)
            next_cursor = event.sequence if index + 1 < len(events) else None
            if (tool_call_id is not None and record.tool_call_id != tool_call_id
                or action_id is not None and record.source_id != action_id
                or scope_fingerprint is not None and record.scope_fingerprint != scope_fingerprint):
                continue
            if not _matches(record, query=query.casefold(), kind=kind, status=status):
                continue
            record_data = record.to_dict()
            if len(EvidencePage((*records, record_data), next_cursor).to_content()) > max_bytes:
                if records:
                    return EvidencePage(tuple(records), events[index - 1].sequence)
                record_data = _truncated_reference(record)
            records.append(record_data)
            if len(records) == limit:
                return EvidencePage(tuple(records), next_cursor)
        return EvidencePage(tuple(records), events[scan_limit - 1].sequence if len(events) > scan_limit else None)


def _page_bounds(*, limit: int, max_bytes: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
        raise ValueError("Evidence limit must be an integer from 1 to 20")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 512 <= max_bytes <= 16_384:
        raise ValueError("Evidence max_bytes must be an integer from 512 to 16384")


def _truncated_reference(record: EvidenceRecord) -> dict[str, Any]:
    return {"evidence_id": record.evidence_id, "sequence": record.sequence, "record_truncated": True}


def _matches(record: EvidenceRecord, *, query: str, kind: EvidenceKind | None, status: str | None) -> bool:
    if kind is not None and record.kind != kind:
        return False
    if status is not None and record.status != status:
        return False
    if not query:
        return True
    return any(query in value.casefold() for value in (
        record.source, record.source_id, record.status, record.evidence_id,
        record.artifact_id or "", record.tool_call_id or "", record.preview or "", record.scope_fingerprint or "",
    ))


def has_active_evidence_ledger() -> bool:
    return active_execution_journal() is not None


def active_evidence_records(limit: int = 100) -> tuple[EvidenceRecord, ...]:
    """Return the latest revision per ID in a bounded window, including failed attempts."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1_000:
        raise ValueError("Evidence ID limit must be an integer from 1 to 1000")
    scope = active_execution_journal()
    if scope is None:
        return ()
    events = scope.journal.read(
        namespace_id=scope.namespace_id, run_id=scope.run_id, kind=_EVIDENCE_EVENT_KIND,
        limit=min(1_000, 4 * limit), newest_first=True,
    )
    records: dict[str, EvidenceRecord] = {}
    for event in events:
        key = event.payload["evidence_id"]
        if key not in records:
            records[key] = EvidenceRecord._from_event(event)
        if len(records) == limit:
            break
    return tuple(records.values())


def active_evidence_ids(limit: int = 100) -> tuple[str, ...]:
    return tuple(record.evidence_id for record in active_evidence_records(limit))


def local_tool_observation(
    *, namespace_id: str, run_id: str, tool_name: str, tool_call_id: str, operation_id: str,
    status: str, content: str, arguments: dict[str, Any], artifact_id: str | None,
    scope_fingerprint: str, environment_revision: str | None,
) -> dict[str, Any]:
    """Preserve digest-only proof in a standalone runner's checkpoint without requiring SQLite."""
    from agent_core.types import utc_now_iso

    identity = [namespace_id, run_id, "tool_observation", tool_name, operation_id]
    return {
        "evidence_id": "ev_" + _digest(_json(identity)), "recorded_at": utc_now_iso(),
        "kind": "tool_observation", "source": tool_name, "source_id": operation_id,
        "tool_call_id": tool_call_id, "status": status, "artifact_id": artifact_id,
        "arguments_sha256": _digest(_json(arguments)), "content_sha256": _digest(content),
        "scope_fingerprint": scope_fingerprint, "environment_revision": environment_revision,
    }


def record_tool_evidence(
    *, tool_name: str, tool_call_id: str, status: str, content: str | None = None,
    artifact_id: str | None = None, arguments: dict[str, Any] | None = None, operation_id: str | None = None,
    scope_fingerprint: str | None = None, environment_revision: str | None = None,
) -> EvidenceRecord | None:
    scope = active_execution_journal()
    if scope is None:
        return None
    return EvidenceLedger(scope.journal, policy=scope.evidence_policy).record(
        namespace_id=scope.namespace_id, run_id=scope.run_id, kind="tool_observation", source=tool_name,
        source_id=operation_id or tool_call_id, tool_call_id=tool_call_id, status=status, content=content,
        artifact_id=artifact_id, arguments=arguments, attempt_id=scope.attempt_id,
        scope_fingerprint=scope_fingerprint, environment_revision=environment_revision,
    )


def evidence_tool_specs() -> list[LLMToolDefinition]:
    if not active_evidence_ids(limit=1):
        return []
    return [LLMToolDefinition(
        name=EVIDENCE_TOOL_NAME,
        description=(
            "Look up an evidence_id or search recent evidence from this run for provenance, status, and artifact IDs. "
            "Search returns recorded revisions in reverse order. Use next_before_sequence as before_sequence to "
            "read older revisions. The artifact reader retrieves original tool content when available. A record "
            "describes an observation or proposal. Its presence alone does not verify a claim."
        ),
        parameters={
            "type": "object",
            "properties": {
                "evidence_id": {"type": "string", "maxLength": 128},
                "query": {"type": "string", "maxLength": 256},
                "kind": {"type": "string", "enum": list(_EVIDENCE_KINDS)},
                "status": {"type": "string", "maxLength": 256},
                "tool_call_id": {"type": "string", "maxLength": 512},
                "action_id": {"type": "string", "maxLength": 512},
                "scope_fingerprint": {"type": "string", "maxLength": 512},
                "before_sequence": {"type": "integer", "minimum": 1},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                "max_bytes": {"type": "integer", "minimum": 512, "maximum": 16_384},
            },
            "additionalProperties": False,
        },
    )]


def execute_evidence_tool(name: str, arguments: dict[str, Any]) -> ToolResult | None:
    if name != EVIDENCE_TOOL_NAME:
        return None
    scope = active_execution_journal()
    if scope is None:
        return ToolResult(ok=False, content="Evidence lookup is unavailable outside an active run journal.")
    ledger = EvidenceLedger(scope.journal, policy=scope.evidence_policy)
    limit_per_run = ledger.policy.max_reads_per_run
    previous_reads = (
        scope.journal.read(
            namespace_id=scope.namespace_id, run_id=scope.run_id, kind="evidence.lookup",
            limit=limit_per_run,
        ) if limit_per_run else []
    )
    if len(previous_reads) >= limit_per_run:
        return ToolResult(
            ok=False,
            content="The evidence lookup allowance for this run is exhausted.",
            error_code="evidence_read_budget_exhausted",
            metadata={"evidence_read_budget_exhausted": True},
        )
    scope.journal.append(
        namespace_id=scope.namespace_id, run_id=scope.run_id, kind="evidence.lookup", payload={},
        attempt_id=scope.attempt_id,
    )
    try:
        limit = arguments.get("limit", 10)
        max_bytes = arguments.get("max_bytes", 4_096)
        _page_bounds(limit=limit, max_bytes=max_bytes)
        evidence_id = arguments.get("evidence_id")
        if evidence_id is not None:
            if not isinstance(evidence_id, str) or not 1 <= len(evidence_id) <= 128:
                raise ValueError("evidence_id must be a nonempty string of at most 128 characters")
            record = ledger.get(namespace_id=scope.namespace_id, run_id=scope.run_id, evidence_id=evidence_id)
            if record is None:
                return ToolResult(ok=False, content="Evidence is unavailable within this run.")
            page = EvidencePage((record.to_dict(),))
            if len(page.to_content()) > max_bytes:
                page = EvidencePage((_truncated_reference(record),))
        else:
            query = arguments.get("query", "")
            status = arguments.get("status")
            if not isinstance(query, str) or (status is not None and not isinstance(status, str)):
                raise ValueError("Evidence query and status must be strings")
            filters = {key: arguments.get(key) for key in ("tool_call_id", "action_id", "scope_fingerprint")}
            if any(value is not None and (not isinstance(value, str) or len(value) > 512) for value in filters.values()):
                raise ValueError("Evidence identity filters must be strings of at most 512 characters")
            page = ledger.retrieve(
                namespace_id=scope.namespace_id, run_id=scope.run_id, query=query,
                kind=arguments.get("kind"), status=status, before_sequence=arguments.get("before_sequence"),
                limit=limit, max_bytes=max_bytes, **filters,
            )
    except ValueError as exc:
        return ToolResult(ok=False, content=str(exc))
    return ToolResult(ok=True, content=page.to_content())
