from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from agent_core.execution_context import ExecutionContext
from agent_core.llm.base import LLMMessage
from agent_core.tool_artifacts import active_tool_artifact_runtime, artifact_descriptor_from_message

ReflectionMode = Literal["adaptive", "on_stagnation", "every_batch", "disabled"]
MAX_FINAL_REVIEWS = 2


def review_evidence(messages: list[LLMMessage]) -> list[dict[str, Any]]:
    """Provide the reviewer with the current run's last eight observations, never a previous turn's."""
    start = next((i for i in reversed(range(len(messages))) if messages[i].semantic_role == "objective"), -1)
    current = [m for m in messages[start + 1:] if m.semantic_role != "history"]
    latest = [m for m in current if m.role == "tool"][-8:]
    calls = {call.id: call for m in current if m.role == "assistant" for call in m.tool_calls}
    runtime = active_tool_artifact_runtime()
    projected = runtime.project_messages(latest) if runtime else latest
    results = []
    for message in projected:
        descriptor = artifact_descriptor_from_message(message)
        text = message.content
        record: dict[str, Any] = {"tool_call_id": message.tool_call_id}
        call = calls.get(message.tool_call_id or "")
        if call:
            record.update(tool=call.name, arguments_json=call.arguments_json[:1000])
            if len(call.arguments_json) > 1000:
                record["arguments_truncated"] = True
        if descriptor:
            record["tool"] = descriptor.tool_name
            envelope = json.loads(text)
            if envelope.get("kind") == "artifact_result" and envelope.get("complete") is True:
                record["status"] = envelope.get("status")
                text = envelope["content"]
        record["content_excerpt"] = text[:5000]
        if len(text) > 5000:
            record["truncated"] = True
        results.append(record)
    return results


def validate_reflection(mode: str) -> None:
    if mode not in {"adaptive", "on_stagnation", "every_batch", "disabled"}:
        raise ValueError("Unsupported investigation_reflection")


def should_reflect(mode: ReflectionMode, metadata: dict[str, Any], threshold: int) -> bool:
    """Escalate repeated evidence, not every successful tool round trip."""
    if mode in {"disabled", "every_batch"}:
        return mode == "every_batch"
    progress = metadata.get("latest_progress", {})
    if mode == "adaptive" and progress.get("failed"):
        return True
    stalls = progress.get("stale_evidence", 0)
    if mode == "on_stagnation":
        stalls = min(stalls, progress.get("repeated_batches", 0))
    return bool(threshold > 0 and stalls > 0 and stalls % threshold == 0)


@dataclass(frozen=True, slots=True)
class ActionObservation:
    tool: str
    arguments: object
    status: str
    content_sha256: str | None


def record_action_progress(
    *, metadata: dict[str, Any], context: ExecutionContext, observations: list[ActionObservation],
    repeated_batches: int, threshold: int,
) -> int:
    """Record coverage and observation variation as separate advisory signals."""
    if not observations:
        return repeated_batches

    scope = (
        context.namespace_id,
        sorted(str(path) for path in context.allowed_read_roots()),
        sorted(context.allowed_http_hosts()),
        sorted(context.allowed_http_methods()),
        context.application_context.get("environment_revision"),
    )
    action_statuses = []
    distinct_observations = []
    evidence = []
    for observation in observations:
        action_status = _digest((scope, observation.tool, observation.arguments, observation.status))
        action_statuses.append(action_status)
        distinct_observations.append(_digest((action_status, observation.content_sha256)))
        if observation.status == "ok" and observation.content_sha256:
            evidence.append(_digest((scope, observation.tool, observation.content_sha256)))

    previous_actions = _stored_digests(metadata.get("seen_action_statuses"))
    previous_observations = _stored_digests(metadata.get("seen_observation_hashes"))
    previous_evidence = _stored_digests(metadata.get("seen_evidence"))
    novel_evidence = len(set(evidence).difference(previous_evidence))
    stale = 0 if novel_evidence else metadata.get("latest_progress", {}).get("stale_evidence", 0) + 1
    metadata["seen_evidence"] = list(dict.fromkeys([*previous_evidence, *evidence]))[-100:]
    novel_action_status = bool(set(action_statuses).difference(previous_actions))
    repeated_batches = 0 if novel_action_status else repeated_batches + 1
    metadata["seen_action_statuses"] = list(dict.fromkeys([*previous_actions, *action_statuses]))[-100:]
    metadata["seen_observation_hashes"] = list(dict.fromkeys([*previous_observations, *distinct_observations]))[-100:]
    metadata["latest_progress"] = {
        "new_evidence": novel_evidence,
        "stale_evidence": stale,
        "failed": any(item.status != "ok" for item in observations),
        "new_action_or_status": novel_action_status,
        "distinct_observations": len(set(distinct_observations).difference(previous_observations)),
        "repeated_batches": repeated_batches,
        "repeated_action_signal": threshold > 0 and repeated_batches >= threshold,
    }
    return repeated_batches


def parse_action_arguments(raw: str) -> object:
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _stored_digests(value: object) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _digest(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()
