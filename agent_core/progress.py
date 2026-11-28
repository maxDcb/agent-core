from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from agent_core.execution_context import ExecutionContext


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
    for observation in observations:
        action_status = _digest((scope, observation.tool, observation.arguments, observation.status))
        action_statuses.append(action_status)
        distinct_observations.append(_digest((action_status, observation.content_sha256)))

    previous_actions = _stored_digests(metadata.get("seen_action_statuses"))
    previous_observations = _stored_digests(metadata.get("seen_observation_hashes"))
    novel_action_status = bool(set(action_statuses).difference(previous_actions))
    repeated_batches = 0 if novel_action_status else repeated_batches + 1
    metadata["seen_action_statuses"] = list(dict.fromkeys([*previous_actions, *action_statuses]))[-100:]
    metadata["seen_observation_hashes"] = list(dict.fromkeys([*previous_observations, *distinct_observations]))[-100:]
    metadata["latest_progress"] = {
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
