"""Validate and summarize the paired Azure JSONL files offline. Includes failed attempts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROFILES = ("chat", "chat_review", "task", "task_review")
CASES = ("order", "dense", "offers")


def read(directory: Path, arm: str, block: int) -> dict:
    expected = {(case, mode, 1) for case in CASES for mode in PROFILES}
    expected.update(("correction", mode, step) for mode in ("chat", "task") for step in range(1, 5))
    data = {}
    for suffix in ("", "-offers"):
        path = directory / f"resolution-azure-{arm}-{block}{suffix}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["case"], row["profile"], row["step"]
            if key in data or row["arm"] != arm or row["block"] != block:
                raise ValueError(f"Duplicate or mislabelled row in {path} {key}")
            if not row["complete"] or not row["calls"] or any(
                c["input"] is None or c["output"] is None for c in row["calls"]
            ):
                raise ValueError(f"Incomplete usage in {path} {key}")
            if sum(c["input"] + c["output"] for c in row["calls"]) != row["tokens"]:
                raise ValueError(f"Inconsistent total in {path} {key}")
            if row["verified"] != (row["outcome"] == "verified_success"):
                raise ValueError(f"Inconsistent verdict in {path} {key}")
            data[key] = row
    if data.keys() != expected or len({r["code"] for r in data.values()}) != 1:
        raise ValueError(f"Incomplete or mixed code versions in {arm} block {block}")
    return data


def aggregate(rows: list[dict]) -> dict:
    calls = [call for r in rows for call in r["calls"]]
    cached = None if any(c["cached"] is None for c in calls) else sum(c["cached"] for c in calls)
    verified = sum(r["verified"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    seconds = sum(r["seconds"] for r in rows)
    return {
        "runs": len(rows), "verified": verified, "calls": len(calls),
        "requests": sum(c["attempts"] for c in calls), "input": sum(c["input"] for c in calls),
        "cached": cached, "output": sum(c["output"] for c in calls),
        "tokens": tokens, "seconds": round(seconds, 4),
        "tokens_per_success": round(tokens / verified, 1) if verified else None,
        "seconds_per_success": round(seconds / verified, 2) if verified else None,
    }


def compare(directory: Path, before: int, after: int) -> dict:
    arms = {"before": read(directory, "before", before), "after": read(directory, "after", after)}
    models = [{call["model"] for r in data.values() for call in r["calls"]} for data in arms.values()]
    if models[0] != models[1]:
        raise ValueError("Model versions differ")
    groups = {}
    for key in arms["before"]:
        case, profile, _ = key
        labels = ["all", case]
        if case in CASES:
            labels.extend(["complex", profile, "conversation" if profile.startswith("chat") else "structured"])
            if all(data[key]["verified"] for data in arms.values()):
                labels.append("complex_both_verified")
        for label in labels:
            groups.setdefault(label, []).append(key)
    return {
        group: {arm: aggregate([data[key] for key in keys]) for arm, data in arms.items()}
        for group, keys in groups.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent)
    parser.add_argument("--before", type=int, default=1)
    parser.add_argument("--after", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(compare(args.directory, args.before, args.after), indent=2))
