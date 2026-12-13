"""Offline, synthetic probes of the actual prompt, tools, evidence and budget paths.

Run from the repository root with python -m docs.performance_agentique.audit_resolution.
The provider follows fixed rules. No network, credentials or benchmark data are required.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import re
from collections import Counter
from dataclasses import replace
from math import ceil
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
    LLMContextPolicy,
    MemoryUpdate,
    RunContext,
    RunOptions,
    StructuredTaskSpec,
)
from agent_core.context_planner import estimate_llm_input_tokens
from agent_core.conversation import AgentOrchestrator, ConversationAgent, SessionManager, SessionRepository
from agent_core.memory.facts import select_records
from agent_core.spi import (
    LLMCompletionResult,
    LLMToolCall,
    PolicyEngine,
    ToolRegistry,
    ToolResult,
    build_tool_definition,
)

ORDER = "Allocate order F17, including the safety allowance. Fill the primary site first. Return primary|backup."
MARKER = "MALLOW-731"
RULE = MemoryUpdate("allowance", f"7 units ({MARKER})", kind="constraint")
DATA = {
    "F17": {"qty": 70, "sku": "A21"},
    "A21": {"per_box": 12, "site": "L22"},
    "L22": {"free": 5, "backup": "R13"},
    "R13": {"free": 3},
}
CONTEXT = RunContext(namespace_id="demo", parent_id="job", thread_id="project",
                     application_context={"environment_revision": "v1"})
SPEC = StructuredTaskSpec(task_id="order", objective=ORDER, system_prompt="Use the available facts.")
MODES = ("chat_direct", "chat_investigate", "chat_deep", "task", "task_investigate", "task_every_batch")


class Reader:
    name = "lookup"
    description = "Read a record by its key."

    def __init__(self):
        self.keys = []

    def schema(self):
        return build_tool_definition(name=self.name, description=self.description, parameters={
            "type": "object", "properties": {"key": {"type": "string"}},
            "required": ["key"], "additionalProperties": False,
        })

    def execute(self, arguments, context):
        key = arguments["key"]
        self.keys.append(key)
        return ToolResult(ok=True, content=json.dumps(DATA[key]), metadata={"environment_revision": "v1"})


def verify(candidate):
    valid = candidate.content == "5|2" and all(
        candidate.has_observation("lookup", arguments={"key": key}, content=json.dumps(row), environment_revision="v1")
        for key, row in DATA.items()
    )
    return AcceptanceResult("accepted" if valid else "rejected", () if valid else ("Recompute the allocation.",))


def build(path, backend, chat, provider, policy, reader=None, window=16000, overrides=None):
    settings = CoreSettings(
        session_file=path / "session.json", artifacts_directory=path / "artifacts",
        agent_kernel_backend=backend, max_active_context_tokens=window, allowed_read_roots=[],
        allowed_http_methods=[], allowed_http_hosts=[], base_system_prompt="Use the supplied evidence.",
        **(overrides or {}),
    )
    registry = ToolRegistry()
    if reader:
        registry.register(reader)
    common = dict(settings=settings, provider=provider, policy_engine=PolicyEngine(), acceptance=policy)
    store = JsonFileRunStore(path / "runs")
    if chat:
        orchestrator = AgentOrchestrator(
            **common, registry=registry, session_manager=SessionManager(SessionRepository(settings.session_file)),
        )
        return ConversationAgent(orchestrator=orchestrator, run_store=store)
    return AgentRunService(**common, tool_registry=registry, run_store=store)


class Provider:
    """Calculate from visible data. Supervision follows deterministic, separate branches."""

    def __init__(self, variant="normal"):
        self.calls = []
        self.variant = variant
        self.drafts = 0

    def complete_text(self, *, messages, model, temperature, options=None):
        return self.complete_with_tools(
            messages=messages, tools=[], model=model, temperature=temperature, options=options,
        ).content

    def complete_with_tools(self, *, messages, tools, model, temperature, options=None):
        metadata = options.metadata if options else {}
        target = metadata.get("target") or metadata.get("llm_call_purpose") or "actor"
        text = "\n".join(m.content for m in messages)
        tokens = estimate_llm_input_tokens(messages=messages, tools=tools, options=options)
        event = {"role": "actor", "est_input": tokens, "marker": MARKER in text}
        event["model"] = model
        event["cap"] = options.max_output_tokens if options else None
        event["effort"] = options.reasoning_effort if options else None
        self.calls.append(event)
        if "plan" in target:
            event["role"] = "plan"
            return LLMCompletionResult(json.dumps({"objective": ORDER, "plan": ["Read order, SKU and both sites."]}))
        if "reflection" in target:
            event["role"] = "reflect"
            last = sum(c["role"] == "reflect" for c in self.calls) == 4
            return LLMCompletionResult(json.dumps({
                "observation_summary": "One record read", "confidence": 0.95,
                "should_continue": not (last and self.variant == "early_final"),
            }))
        if "decision" in target:
            event["role"] = "decide"
            last = sum(c["role"] == "decide" for c in self.calls) == 4
            kind = "final" if last and self.variant == "early_final" else "continue"
            return LLMCompletionResult(json.dumps({"kind": kind, "reason_summary": kind}))
        if "critique" in target:
            event["role"] = "review"
            return LLMCompletionResult('{"approved": true}')
        if target == "investigation_final_response":
            event["role"] = "render"
        rows = [json.loads(json.loads(m.content)["content"]) for m in messages if m.role == "tool"]
        if len(rows) < 4 and tools:
            key = "F17" if not rows else rows[-1][("sku", "site", "backup")[len(rows) - 1]]
            return LLMCompletionResult("", tool_calls=[
                LLMToolCall(id=f"step-{len(rows)}", name="lookup", arguments_json=json.dumps({"key": key})),
            ])
        allowance = re.search(r"(\d+) units \(MALLOW-731\)", text)
        if len(rows) != 4 or allowance is None:
            return LLMCompletionResult("insufficient data")
        needed = ceil((rows[0]["qty"] + int(allowance[1])) / rows[1]["per_box"])
        primary = min(needed, rows[2]["free"])
        backup = min(needed - primary, rows[3]["free"])
        if self.variant == "wrong_always":
            return LLMCompletionResult("5|1")
        if self.variant == "wrong_once":
            self.drafts += 1
            if self.drafts == 1 or (self.drafts == 2 and event["role"] == "render"):
                return LLMCompletionResult("5|1")
        event["correct"] = (primary, backup) == (5, 2)
        return LLMCompletionResult(f"{primary}|{backup}")


def solve(path, backend, mode, limit, variant="normal"):
    chat = mode.startswith("chat")
    reader = Reader()
    provider = Provider(variant)
    policy = AcceptancePolicy(verify, version="allocation-v1", required_tools=("lookup",), max_repairs=1)
    overrides = {}
    if variant in {"caps", "caps_context"}:
        overrides = dict(model="actor", memory_model="memo", llm_max_output_tokens=900, memory_max_output_tokens=512)
        if variant == "caps_context":
            overrides["llm_context_policy"] = LLMContextPolicy(16_000, reserved_output_tokens=900)
    agent = build(path, backend, chat, provider, policy, reader, overrides=overrides)
    updates = (RULE,)
    if variant in {"dense_alias", "dense_exact"}:
        distractors = tuple(MemoryUpdate(f"item_{i}", f"ID{i}") for i in range(12))
        updates = (*distractors, RULE if variant == "dense_exact" else replace(RULE, key="buffer_sku"))
    common = dict(memory_updates=updates, memory_action="local", max_tool_calls=8,
                  llm_budget=LLMBudget(max_calls=limit))
    started = perf_counter()
    if chat:
        factory = {"chat_direct": RunOptions.direct, "chat_investigate": RunOptions.investigate,
                   "chat_deep": RunOptions.deep_investigate}[mode]
        result = agent.execute_turn(
            thread_id="project", user_input=ORDER, context=CONTEXT, run_id="one", options=factory(**common),
        )
        agent.orchestrator.close()
    else:
        spec = replace(SPEC, **common, allowed_tools=["lookup"], max_iterations=10,
                       investigation=mode != "task",
                       investigation_reflection="every_batch" if mode == "task_every_batch" else "on_stagnation")
        result = agent.execute(spec=spec, context=CONTEXT, run_id="one")
        agent.close()
    elapsed = (perf_counter() - started) * 1000
    settings_used = {
        c["role"]: {key: c[key] for key in ("model", "cap", "effort")} for c in provider.calls
    }
    return {
        "backend": backend, "mode": mode, "variant": variant, "budget": limit,
        **({"options_by_role": settings_used} if overrides else {}),
        "verified": result.verified, "status": result.status, "outcome": result.outcome,
        "calls": len(provider.calls), "reads": len(reader.keys), "order_ok": reader.keys == list(DATA),
        "had_answer": any(c.get("correct") for c in provider.calls),
        "returned_answer": result.raw_content == "5|2",
        "roles": dict(Counter(c["role"] for c in provider.calls)),
        "with_rule": dict(Counter(c["role"] for c in provider.calls if c["marker"])),
        "est_input": sum(c["est_input"] for c in provider.calls), "local_ms": round(elapsed, 2),
    }


class Recorder:
    """Capture input without simulating the model's ability to resolve contradictions."""

    def __init__(self):
        self.prompts = []
        self.syntheses = 0

    def complete_with_tools(self, *, messages, **kwargs):
        self.prompts.append(list(messages))
        return LLMCompletionResult("ACK")

    def complete_text(self, **kwargs):
        self.syntheses += 1
        return json.dumps({"turn_summary": "Site recorded", "next_handoff": "Deliver to OLD-71."})


def step(engine, chat, idx, question, updates=(), action="auto", revision="v1"):
    ctx = replace(CONTEXT, application_context={"environment_revision": revision})
    config = dict(memory_updates=updates, memory_action=action)
    if chat:
        result = engine.execute_turn(
            thread_id="project", context=ctx, user_input=question, options=RunOptions.direct(**config), run_id=str(idx),
        )
    else:
        spec = replace(SPEC, objective=question, **config)
        if idx == 1:
            result = engine.execute(spec=spec, context=ctx, run_id=str(idx))
        else:
            result = engine.continue_run(
                spec=spec, context=ctx, run_id=str(idx), source_run_id=str(idx - 1), instruction="Use the current data.",
            )
    assert result.ok, result.outcome
    return result


def prompt_state(messages):
    text = "\n".join(m.content for m in messages)
    return {
        "old": "OLD-71" in text, "new": "NEW-82" in text, "withdrawn": "revoked" in text,
        "old_in_note": any("OLD-71" in m.content and ("Deliver to" in m.content) for m in messages),
        "est_input_messages_only": estimate_llm_input_tokens(messages=messages),
    }


def memory_case(path, backend, chat, case, window=16000):
    provider = Recorder()
    ack = AcceptancePolicy(lambda c: AcceptanceResult("accepted" if c.content == "ACK" else "rejected"), version="v1")
    agent = build(path, backend, chat, provider, ack, window=window)
    seed = step(agent, chat, 1, "Keep this site.", (MemoryUpdate("site_code", "OLD-71"),), "synthesize")
    assert seed.verified and seed.metadata["memory"]["mode"] == "model"
    update = (MemoryUpdate("site_code", action="revoke") if case.startswith("revoke")
              else MemoryUpdate("site_code", "NEW-82", action="correct"))
    step(agent, chat, 2, "Apply the change.", (update,))
    during = prompt_state(provider.prompts[-1])
    count = 1 if case in {"correct", "revoke"} else 12
    distractors = tuple(MemoryUpdate(f"item_{i}", f"ID{i}") for i in range(count))
    step(agent, chat, 3, "OK", distractors)
    question = "Return site_code." if case == "dense_exact" else "Where should we deliver?"
    step(agent, chat, 4, question, action="local", revision="v2" if case == "revision" else "v1")
    after = prompt_state(provider.prompts[-1])
    assert provider.syntheses == 1
    (agent.orchestrator if chat else agent).close()
    return {"backend": backend, "chat": chat, "case": case, "window": window, "during": during, "after": after}


def policy_case(path, backend, chat):
    provider = Recorder()

    def overwrite(candidate):
        changes = (MemoryUpdate("site_code", "NEW-82", action="correct"),) if candidate.context.run_id == "2" else ()
        return AcceptanceResult("accepted", memory_updates=changes)

    engine = build(path, backend, chat, provider, AcceptancePolicy(overwrite, version="v1"))
    step(engine, chat, 1, "Keep this site.", (MemoryUpdate("site_code", "OLD-71"),), "local")
    result = step(engine, chat, 2, "Check against source.", action="local")
    assert result.verified and result.metadata["memory_updates"]
    step(engine, chat, 3, "Return site_code.", action="local")
    before = prompt_state(provider.prompts[-1])
    (engine.orchestrator if chat else engine).close()
    engine = build(path, backend, chat, provider, AcceptancePolicy(overwrite, version="v2"))
    step(engine, chat, 4, "Return site_code.", action="local")
    after = prompt_state(provider.prompts[-1])
    (engine.orchestrator if chat else engine).close()
    return {"backend": backend, "chat": chat, "before": before, "after": after}


def scaling(path, chat, growing):
    provider = Recorder()
    service = build(path, "native", chat, provider, None, window=2048)
    rows, times = [], []
    for i in range(1, 65):
        prefix = i if growing else 1
        updates = tuple(MemoryUpdate(f"item{prefix:03d}_{j}", "V" * 64) for j in range(8))
        start = perf_counter()
        step(service, chat, i, "Keep the changes.", updates, "local")
        times.append((perf_counter() - start) * 1000)
        if i in (8, 32, 64):
            sizes = [f.stat().st_size for f in (path / "runs").rglob("state.json")]
            assert len(sizes) == i
            rows.append({
                "turn": i, "keys": 8 * prefix, "last8_median_ms": round(median(times[-8:]), 2),
                "est_input_messages_only": estimate_llm_input_tokens(messages=provider.prompts[-1]),
                "run_states_bytes": sum(sizes), "all_json_bytes": sum(f.stat().st_size for f in path.rglob("*.json")),
                "session_bytes": sum(f.stat().st_size for f in (path / ".namespaces").rglob("*.json")
                                     if "traces" not in f.parts),
            })
    (service.orchestrator if chat else service).close()
    return {"chat": chat, "growing": growing, "samples": rows}


def ranking():
    rows = []
    for size in (32, 512, 2048):
        facts = {
            f"key_{i:04d}": dict(key=f"key_{i:04d}", value="V" * 64, pinned=True, kind="fact",
                                  source="user", turn=i, state="active") for i in range(size)
        }
        for length in (32, 8192):
            query = "key_0000 " + "x" * (length - 9)
            times = []
            for _ in range(6):
                start = perf_counter()
                text = select_records(facts, query=query, limit=12, max_chars=4000)
                times.append((perf_counter() - start) * 1000)
            rows.append({"keys": size, "query_chars": length, "records": text.count("\n"),
                         "found": "key_0000" in text, "median_ms": round(median(times[1:]), 3)})
    return rows


def fresh(function, *args):
    with TemporaryDirectory() as directory:
        return function(Path(directory), *args)


def run():
    measurements = {"python": platform.python_version(), "system": platform.system(),
                    "model": "offline deterministic provider", "memory": [], "policy": [], "order": [],
                    "scaling": [], "ranking": []}
    for backend in ("native", "langgraph"):
        for chat in (True, False):
            for case in ("correct", "revoke", "dense", "dense_exact", "revoke_dense", "revision"):
                for window in (256, 16000) if chat else (16000,):
                    measurements["memory"].append(fresh(memory_case, backend, chat, case, window))
            measurements["policy"].append(fresh(policy_case, backend, chat))
        for mode in MODES:
            scenarios = [("normal", limit) for limit in (5, 6, 7, 9, 11, 13, 14, 15, 16, 24)]
            for variant in ("wrong_once", "wrong_always", "dense_alias", "dense_exact", "caps", "caps_context"):
                scenarios.append((variant, 24))
            if mode == "chat_deep":
                scenarios.append(("early_final", 24))
                scenarios.extend(("wrong_once", limit) for limit in (16, 17, 18, 19))
            if mode == "task_investigate":
                scenarios.extend(("wrong_once", limit) for limit in (6, 7, 8, 9))
            for variant, limit in scenarios:
                row = fresh(solve, backend, mode, limit, variant)
                assert row["calls"] <= limit
                if variant == "wrong_always":
                    assert not row["verified"]
                if row["verified"]:
                    assert row["order_ok"] and row["returned_answer"]
                if limit == 24 and variant == "normal":
                    trials = [row] + [fresh(solve, backend, mode, limit, variant) for _ in range(2)]
                    row["samples_ms"] = [t["local_ms"] for t in trials]
                    row["local_ms"] = median(row["samples_ms"])
                    assert all(t["verified"] and t["calls"] == row["calls"] for t in trials)
                measurements["order"].append(row)
    for chat in (True, False):
        for growing in (False, True):
            measurements["scaling"].append(fresh(scaling, chat, growing))
    measurements["ranking"] = ranking()
    return measurements


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # Budget exhaustion is expected for the deliberately underfunded runs.
    logging.disable(logging.ERROR)
    data = run()
    report = json.dumps(data, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8", newline="\n")
    else:
        print(report)
