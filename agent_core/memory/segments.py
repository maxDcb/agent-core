"""Immutable, content-addressed batches. The session head is the only commit point."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from hashlib import sha256
from pathlib import Path
from typing import Any

BATCH = 16
MANIFEST = "history_segments_v1"


def _streams(state: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for key in ("context_blocks", "tool_history"):
        yield key, state
    if isinstance(state.get("memory"), dict):
        for key in ("exchanges", "turns"):
            yield key, state["memory"]


def _digest(chunk: object) -> str:
    return sha256(json.dumps(chunk, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def write_batch(
    directory: Path, key: str, items: list[Any], write: Callable[[Path, object], None],
) -> str:
    batch = {"session_chunk": key, "items": items}
    digest = _digest(batch)
    path = directory / f"{digest}.json"
    if not path.exists():
        write(path, batch)
    return digest


def read_batch(directory: Path, key: str, digest: str) -> list[Any]:
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid session segment reference")
    batch = json.loads((directory / f"{digest}.json").read_bytes())
    if (not isinstance(batch, dict) or batch.get("session_chunk") != key
            or _digest(batch) != digest or not isinstance(batch.get("items"), list)
            or len(batch["items"]) != BATCH):
        raise ValueError("Session segment integrity check failed")
    return list(batch["items"])


def write_segments(
    directory: Path, state: dict[str, Any], write: Callable[[Path, object], None],
) -> dict[str, Any]:
    head = state.copy()
    if isinstance(head.get("memory"), dict):
        head["memory"] = head["memory"].copy()
    manifest: dict[str, list[str]] = {}
    for key, owner in _streams(head):
        items = owner.get(key)
        if not isinstance(items, list) or len(items) < BATCH:
            continue
        end = len(items) - len(items) % BATCH
        hashes = []
        for start in range(0, end, BATCH):
            hashes.append(write_batch(directory, key, items[start:start + BATCH], write))
        owner[key] = items[end:]
        manifest[key] = hashes
    if manifest:
        head[MANIFEST] = manifest
    return head


def referenced_segments(head: object) -> set[str]:
    manifest = head.get(MANIFEST) if isinstance(head, dict) else None
    if not isinstance(manifest, dict):
        return set()
    return {
        digest for hashes in manifest.values() if isinstance(hashes, list)
        for digest in hashes if isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest)
    }


def read_segments(directory: Path, head: dict[str, Any]) -> None:
    if MANIFEST not in head:
        return
    manifest = head.pop(MANIFEST)
    streams = dict(_streams(head))
    if not isinstance(manifest, dict) or manifest.keys() - streams.keys():
        raise ValueError("Invalid session manifest")
    for key, hashes in manifest.items():
        tail = streams[key].get(key)
        if not isinstance(hashes, list) or not isinstance(tail, list):
            raise ValueError("Invalid session stream")
        full = []
        for digest in hashes:
            full.extend(read_batch(directory, key, digest))
        streams[key][key] = full + tail
