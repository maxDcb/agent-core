"""Offline scaling probe for the persisted structured runner, with no external API."""

from __future__ import annotations

import argparse
import json
import platform
import random
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from agent_core import (
    AcceptancePolicy,
    AcceptanceResult,
    AgentRunService,
    CoreSettings,
    JsonFileRunStore,
    LLMBudget,
    RunContext,
    StructuredOutputContract,
    StructuredTaskSpec,
    __version__,
)
from agent_core.execution_journal import SqliteExecutionJournal
from agent_core.spi import (
    LLMCompletionResult,
    LLMToolCall,
    PolicyEngine,
    ToolRegistry,
    ToolResult,
    build_tool_definition,
)


class MeasuredStore(JsonFileRunStore):
    writes = 0
    written = 0
    elapsed = 0.0
    final_size = 0

    def _atomic_write(self, path, payload):
        start = perf_counter()
        super()._atomic_write(path, payload)
        self.elapsed += perf_counter() - start
        self.writes += 1
        self.final_size = path.stat().st_size
        self.written += self.final_size


class MeasuredJournal(SqliteExecutionJournal):
    elapsed = 0.0
    appends = 0

    def append(self, **kwargs):
        start = perf_counter()
        event = super().append(**kwargs)
        self.elapsed += perf_counter() - start
        self.appends += 1
        return event


class ReadNumber:
    name = "read_number"
    description = "Read the number in one numbered cell."

    def __init__(self, values):
        self.values = values
        self.reads = []

    def schema(self):
        return build_tool_definition(
            name=self.name, description=self.description,
            parameters={"type": "object", "properties": {"index": {"type": "integer", "minimum": 0}},
                        "required": ["index"], "additionalProperties": False},
        )

    def execute(self, arguments, context):
        index = arguments["index"]
        self.reads.append(index)
        return ToolResult(ok=True, content=str(self.values[index]))


class Actor:
    """The final answer is computed solely from observations in the prompt."""

    def __init__(self, count, batch):
        self.count = count
        self.batch = batch
        self.calls = Counter()
        self.message_chars = 0

    def complete_with_tools(self, *, messages, tools, model, temperature, options=None):
        purpose = options.metadata.get("llm_call_purpose", "actor") if options else "actor"
        self.calls[purpose] += 1
        self.message_chars += sum(len(message.content) for message in messages)
        supervisor = {
            "structured_investigation_plan": {"objective": "Sum the cells.", "plan": ["Read cells in order and sum."]},
            "structured_investigation_reflection": {"observation_summary": "Cell read.", "should_continue": True},
            "structured_investigation_final_critique": {"approved": True},
        }
        if purpose in supervisor:
            return LLMCompletionResult(content=json.dumps(supervisor[purpose]))
        values = []
        for message in messages:
            if message.role == "tool":
                item = json.loads(message.content)
                values.append(int(item["content"] if isinstance(item, dict) else item))
        if len(values) < self.count:
            indices = range(len(values), min(self.count, len(values) + self.batch))
            return LLMCompletionResult(content="", tool_calls=[
                LLMToolCall(f"cell-{i}", ReadNumber.name, json.dumps({"index": i})) for i in indices
            ])
        total = sum(values)
        content = json.dumps({"total": total}) if options and options.response_format else str(total)
        return LLMCompletionResult(content=content)


CASES = {
    "serial-1": 1, "serial-4": 4, "serial-12": 12, "serial-24": 24, "batch-12": 12,
    "supervised-4": 4, "every-batch-4": 4, "json-4": 4, "langgraph-4": 4, "initial-12": 12,
}


def trial(directory, case, seed):
    count = CASES[case]
    values = random.Random(seed).sample(range(100, 999), count)
    reader = ReadNumber(values)
    tools = ToolRegistry()
    tools.register(reader, independent_read=case == "initial-12")
    actor = Actor(count, count if case == "batch-12" else 1)
    store = MeasuredStore(directory / "runs")
    journal = MeasuredJournal(directory / "events.sqlite3")

    def validate(candidate):
        value = candidate.output.get("total") if candidate.output else candidate.content
        proof = all(candidate.has_observation(reader.name, arguments={"index": i}, content=str(v))
                    for i, v in enumerate(values))
        if str(value) == str(sum(values)) and reader.reads == list(range(count)) and proof:
            return AcceptanceResult("accepted")
        return AcceptanceResult("rejected")

    service = AgentRunService(
        settings=CoreSettings(
            model="scripted", session_file=directory / "session.json", artifacts_directory=directory / "artifacts",
            agent_kernel_backend="langgraph" if case == "langgraph-4" else "native",
        ),
        provider=actor, tool_registry=tools, policy_engine=PolicyEngine(),
        acceptance=AcceptancePolicy(validate, max_repairs=0, required_tools=(reader.name,), version="sum-v1"),
        run_store=store, journal=journal,
    )
    contract = StructuredOutputContract(
        name="sum", schema={"type": "object", "properties": {"total": {"type": "integer"}},
                            "required": ["total"], "additionalProperties": False},
    ) if case == "json-4" else None
    spec = StructuredTaskSpec(
        task_id="sum", objective=f"Read cells 0 to {count - 1} once in order and report their sum.",
        system_prompt="Report the total.", allowed_tools=[reader.name], output_contract=contract,
        max_iterations=30, max_tool_calls=24, llm_budget=LLMBudget(max_calls=32),
        initial_reads=[(reader.name, {"index": i}) for i in range(count)] if case == "initial-12" else [],
        investigation=case in {"supervised-4", "every-batch-4"},
        investigation_reflection="every_batch" if case == "every-batch-4" else "on_stagnation",
    )
    start = perf_counter()
    result = service.execute(spec=spec, context=RunContext(namespace_id="bench", run_id="trial"))
    elapsed = perf_counter() - start
    if spec.investigation and result.metadata.get("investigation_state", {}).get("plan") != ["Read cells in order and sum."]:
        raise RuntimeError(f"{case}: initial plan missing")
    if not result.verified or len(result.llm_calls) != actor.calls.total():
        raise RuntimeError(f"{case}: {result.outcome} {result.error} {result.termination_reason} {actor.calls}")
    return {
        "case": case, "seed": seed, "calls": actor.calls.total(), "purposes": dict(actor.calls),
        "tools": len(reader.reads), "message_chars": actor.message_chars, "state_writes": store.writes,
        "state_bytes_written": store.written, "state_final_bytes": store.final_size, "appends": journal.appends,
        "state_ms": round(store.elapsed * 1000, 3), "journal_ms": round(journal.elapsed * 1000, 3),
        "total_ms": round(elapsed * 1000, 3), "verified": result.verified,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    rng = random.Random(args.seed)
    rows = []
    with TemporaryDirectory(prefix="scaling-") as root:
        for index in range(args.repetitions):
            for case in rng.sample(list(CASES), len(CASES)):
                row = trial(Path(root) / str(len(rows)), case, args.seed + index)
                rows.append(row)
                print(case, row["total_ms"], "ms", flush=True)
    summary = {}
    for case in CASES:
        group = [row for row in rows if row["case"] == case]
        summary[case] = {k: median(row[k] for row in group) for k, v in group[0].items()
                         if type(v) in (int, float) and k != "seed"}
    print(json.dumps(summary, indent=2))
    if args.json:
        report = {"version": __version__, "python": platform.python_version(), "system": platform.system(),
                  "seed": args.seed, "repetitions": args.repetitions, "medians": summary, "rows": rows}
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
