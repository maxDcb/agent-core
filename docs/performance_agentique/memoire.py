"""Synthetic memory diagnostics for agent-core, with no business data or application tools."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlparse

from agent_core import (
    AcceptancePolicy,
    AcceptanceResult,
    CoreSettings,
    JsonFileRunStore,
    LLMBudget,
    RunContext,
    RunOptions,
)
from agent_core.context_planner import estimate_llm_input_tokens
from agent_core.conversation import (
    AgentOrchestrator,
    ConversationAgent,
    MemoryUpdate,
    SessionManager,
    SessionRepository,
)
from agent_core.llm.base import LLMCallRecord
from agent_core.session_repo import JsonFileSessionStore
from agent_core.spi import LLMCompletionResult, PolicyEngine, ToolRegistry, build_memory_provider, build_provider
from agent_core.tool_artifacts import JsonFileArtifactStore


def settings_for(root, window, **kwargs):
    return CoreSettings(
        base_system_prompt="Help with a synthetic planning exercise. Use the user's exact format.",
        session_file=root / "session.json", artifacts_directory=root / "artifacts",
        knowledge_base_dir=Path("C:/demo" if os.name == "nt" else "/demo"),
        allowed_read_roots=[], allowed_http_hosts=[], allowed_http_methods=[],
        max_active_context_tokens=window, **kwargs,
    )


class Store(JsonFileSessionStore):
    def __init__(self, path):
        super().__init__(path)
        self.counts = Counter()

    def load(self, *args, **kwargs):
        self.counts["loads"] += 1
        return super().load(*args, **kwargs)

    def save(self, *args, **kwargs):
        start = perf_counter()
        super().save(*args, **kwargs)
        self.counts["save_ms"] += 1000 * (perf_counter() - start)

    def _atomic_write_json(self, path, payload):
        super()._atomic_write_json(path, payload)
        if "session_chunk" in payload:
            self.counts["chunks"] += 1
            self.counts["written"] += path.stat().st_size
        elif "context_blocks" in payload:
            self.counts["saves"] += 1
            self.counts["written"] += path.stat().st_size
            self.counts["state"] = path.stat().st_size
        else:
            self.counts["trace_bytes"] += path.stat().st_size


def build(root, settings, provider, validator=None, memory_provider=None):
    store = Store(settings.session_file)
    class Artifacts(JsonFileArtifactStore):
        def _atomic_write_bytes(self, path, data):
            super()._atomic_write_bytes(path, data)
            store.counts["archive_physical_bytes"] += len(data)

    engine = AgentOrchestrator(
        artifact_store=Artifacts(settings.artifacts_directory),
        settings=settings, provider=provider, memory_provider=memory_provider, registry=ToolRegistry(),
        policy_engine=PolicyEngine(), session_manager=SessionManager(SessionRepository(store=store)),
        acceptance=AcceptancePolicy(validator, max_repairs=0, version="fixture-v1") if validator else None,
    )
    return ConversationAgent(orchestrator=engine, run_store=JsonFileRunStore(root / "runs")), store


def turn(agent, i, request, **options):
    return agent.execute_turn(
        thread_id="project", user_input=request, context=RunContext(namespace_id="demo", run_id=f"run-{i:03d}"),
        options=RunOptions.direct(**options),
    )


def journal(store):
    return store.load("project", namespace_id="demo")["memory"]


class Scripted:
    def __init__(self):
        self.actor = []
        self.memory = []
        self.answer = "OK"
        self.note = "Task in progress."
        self.fail = False

    def complete_with_tools(self, *, messages, tools, options=None, **kwargs):
        self.actor.append((
            estimate_llm_input_tokens(messages=messages, tools=tools, options=options),
            [m.content for m in messages],
        ))
        return LLMCompletionResult(content=self.answer)

    def complete_text(self, *, messages, options=None, **kwargs):
        self.memory.append((
            estimate_llm_input_tokens(messages=messages, options=options), json.loads(messages[1].content),
        ))
        if self.fail:
            raise RuntimeError("Simulated synthesis failure")
        return LLMCompletionResult(content=json.dumps({"turn_summary": "Update received.", "next_handoff": self.note}))


def scaling(root, window, length):
    actor = Scripted()
    agent, store = build(root, settings_for(root, window), actor)
    rows = []
    for i in range(1, length + 1):
        actor.answer = f"Response {i:03d}. " + "A synthetic project record. " * 16
        actor.note = f"Project update {i:03d}. " + "Retain the active constraints. " * 4
        request = f"Request {i:03d}. " + "Follow the existing plan. " * 10
        store.counts.clear()
        started = perf_counter()
        result = turn(agent, i, request)
        elapsed = (perf_counter() - started) * 1000
        assert result.ok and len(result.llm_calls) == 2 and len(actor.memory) == i
        tokens, prompt = actor.actor[-1]
        previous = sum(m.startswith("Request ") for m in prompt[:-1])
        payload = actor.memory[-1][1]
        assert payload["turn_index"] == i - 1
        usage = result.metadata.get("tool_artifact_usage", {})
        rows.append({
            "turn": i, "elapsed_ms": round(elapsed, 3), "actor_est": tokens,
            "memory_est": actor.memory[-1][0], "raw_turns": previous,
            "archive_bytes": usage.get("artifact_bytes_written", 0),
            "assistant_copies": json.dumps(payload).count(f"Response {i:03d}."),
            **{k: round(v, 3) for k, v in store.counts.items()},
        })
    state = journal(store)
    assert len(state["turns"]) == length and all(t["origin"] == "model" for t in state["turns"])
    return rows


def probes(root):
    # The same surface text is deliberately submitted to two different independent oracles.
    findings = {}
    memory_inputs = []
    for verdict in ("accepted", "rejected"):
        provider = Scripted()
        agent, store = build(
            root / verdict, settings_for(root / verdict, 512), provider,
            lambda c, decision=verdict: AcceptanceResult(decision),
        )
        provider.answer = "The provisional room is LILAC-49."
        provider.note = "Room LILAC-49 is booked."
        first = turn(agent, 1, "Which room is assigned?")
        memory_inputs.append(provider.memory[0][1] if provider.memory else {})
        previous = journal(store)["session_view"]["content"]
        provider.answer = "OK"
        provider.note = "User acknowledged."
        turn(agent, 2, "Continue.")
        view = journal(store)
        assert ("LILAC-49" in previous) == (verdict == "accepted")
        findings[verdict] = dict(
            verified=first.verified, outcome=first.outcome,
            memory_kind=view["exchanges"][0]["kind"], confidence=view["exchanges"][0].get("confidence"),
            next_handoff_contains_room="LILAC-49" in previous,
            second_prompt_mentions=sum(m.count("LILAC-49") for m in provider.actor[1][1]),
        )
    findings["identical_semantic_input"] = memory_inputs[0] == memory_inputs[1]
    findings["differing_fields"] = [key for key, value in memory_inputs[0].items() if value != memory_inputs[1].get(key)]
    for mode in ("silent", "fallback", "capped"):
        provider = Scripted()
        agent, store = build(root / mode, settings_for(root / mode, 512), provider)
        result_rows = []
        for i in range(1, 7):
            provider.fail = mode == "fallback" and i > 1
            provider.note = "Edition key MINT-392." if i == 1 else "Working on layout."
            request = "Use key MINT-392 for this edition." if i == 1 else "Continue. " + "Synthetic filler. " * 34
            provider.answer = "Ready. " + "Synthetic response. " * 15
            limit = 1 if mode == "capped" and i > 1 else 2
            result = turn(
                agent, i, request, llm_budget=LLMBudget(max_calls=limit),
                memory_updates=(MemoryUpdate("edition", "MINT-392"),) if i == 1 else (),
            )
            view = journal(store)
            messages = provider.actor[-1][1][:-1]
            result_rows.append(dict(
                turn=i, calls=len(result.llm_calls), outcome=result.outcome, answer_ok=result.ok,
                degraded=view["session_view"]["degraded"],
                visible_to_actor=any("MINT-392" in m for m in messages),
                in_handoff="MINT-392" in view["session_view"]["content"],
                preserved_in_first_turn="MINT-392" in view["turns"][0]["user_intent"],
                archive_pointer=any("Earlier conversation history is available" in m for m in messages),
                rejected=result.metadata["llm_budget_usage"]["calls_rejected"],
                exhaustion=result.metadata["llm_budget_usage"]["exhausted_dimension"],
            ))
        findings[mode] = result_rows
    return findings


def azure_endpoint(name):
    endpoint = os.environ[name]
    url = urlparse(endpoint)
    if (url.scheme != "https" or not (url.hostname or "").endswith((
        ".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com",
    )) or url.query or url.fragment or url.username or url.password or url.path not in ("", "/")):
        raise ValueError("An Azure resource URL is required")
    return endpoint


def live(root, *, fallback_only=False, split=False, deferred=False):
    endpoint = azure_endpoint("AZURE_OPENAI_ENDPOINT")
    dialogue = [
        ("Pour notre atelier, retiens la référence BERYL-391, 24 participants et 6 places par table. Réponds uniquement OK.", "OK"),
        ("Correction pour cet atelier, il y aura 32 participants. Le reste est inchangé. Réponds uniquement OK.", "OK"),
        ("Parenthèse indépendante. Combien font 17 + 8 ? Donne uniquement le nombre.", "25"),
        ("Revenons à notre atelier. Donne la référence exacte et le nombre minimal de tables à prévoir avec les données à jour. Réponds uniquement au format référence|nombre.", "BERYL-391|6"),
    ]

    def validate(candidate):
        target = dialogue[int(candidate.context.run_id[-3:]) - 1][1]
        return AcceptanceResult("accepted" if candidate.content.strip() == target else "rejected")

    rows = []
    windows = (256,) if split or deferred else (16000,) if fallback_only else (16000, 256)
    for window in windows:
        path = root / str(window)
        settings = settings_for(
            path, window, llm_provider="azure_openai", model="gpt-5.5",
            memory_model="gpt-5.4-mini" if split else "gpt-5.5", memory_async=split or deferred,
            memory_azure_openai_endpoint=azure_endpoint("MEMORY_AZURE_OPENAI_ENDPOINT") if split else None,
            memory_azure_openai_api_key=os.environ["MEMORY_AZURE_OPENAI_API_KEY"] if split else None,
            memory_azure_openai_api_version=os.getenv("MEMORY_AZURE_OPENAI_API_VERSION") if split else None,
            azure_openai_api_key=os.environ["AZURE_OPENAI_API_KEY"], azure_openai_endpoint=endpoint,
            azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
            llm_timeout_seconds=45, llm_max_output_tokens=900,
        )
        if split and not settings.memory_azure_openai_api_key.strip():
            raise ValueError("Missing memory provider configuration")
        agent, store = build(path, settings, build_provider(settings), validate, build_memory_provider(settings))
        for i, (request, _) in enumerate(dialogue, start=1):
            limit = 1 if fallback_only else (4 if i == len(dialogue) else 2)
            start = perf_counter()
            updates = {
                1: (MemoryUpdate("reference", "BERYL-391"), MemoryUpdate("participants", "24"),
                    MemoryUpdate("places_par_table", "6", kind="constraint")),
                2: (MemoryUpdate("participants", "32", action="correct"),),
            }
            result = turn(
                agent, i, request, memory_updates=updates.get(i, ()), reasoning_effort="low", max_tool_calls=2, deadline_seconds=65,
                llm_budget=LLMBudget(max_calls=limit, max_provider_requests=limit,
                                     max_total_tokens=11000, max_output_tokens=1800),
            )
            elapsed = round(perf_counter() - start, 3)
            jobs = agent.orchestrator.wait_for_memory(50)
            completed = round(perf_counter() - start, 3)
            memory = journal(store)
            view = memory["session_view"]
            calls = []
            asynchronous = [LLMCallRecord.from_dict(item) for job in jobs for item in job["llm_calls"]]
            for call in [*result.llm_calls, *asynchronous]:
                usage = call.usage
                model = call.request_parameters.get("reported_model")
                expected = settings.memory_model if call.purpose == "turn_memory" else settings.model
                if usage and not (model or "").startswith(expected):
                    raise RuntimeError("Unexpected deployment")
                calls.append({
                    "purpose": call.purpose, "model": model, "failed": call.failed,
                    "seconds": round(call.duration_seconds or 0, 3), "attempts": call.provider_attempts,
                    "input": usage.input_tokens if usage else None, "output": usage.output_tokens if usage else None,
                    "cached": usage.cached_input_tokens if usage else None,
                    "reasoning": usage.reasoning_output_tokens if usage else None,
                })
            row = {
                "window": window, "turn": i, "verified": result.verified, "seconds": elapsed,
                "outcome": result.outcome, "calls": calls, "origin": view["origin"], "degraded": view["degraded"],
                "memory": {k: v for k, v in result.metadata.get("memory", {}).items() if k != "job_id"},
                "handoff_chars": len(view["content"]),
                "handoff_contains": [value for value in ("BERYL-391", "24", "32", "6") if value in view["content"]],
                "archive_bytes": result.metadata.get("tool_artifact_usage", {}).get("artifact_bytes_written", 0),
                "complete": result.to_dict()["usage"]["token_usage_complete"] and all(c.usage for c in asynchronous),
            }
            if split or deferred:
                row.update(total_seconds=completed, jobs=[job["status"] for job in jobs],
                           errors=[job["error"] for job in jobs if job.get("error")])
            if fallback_only:
                budget = result.metadata["llm_budget_usage"]
                row.update(rejected=budget["calls_rejected"], exhausted=budget["exhausted_dimension"])
            rows.append(row)
            print(json.dumps(row), flush=True)
            if result.status == "failed":
                raise RuntimeError("Azure execution failed")
        agent.orchestrator.close()
    return rows


def recovery_cost(root):
    """Time the no-op reconciliation of valid, already loaded, synthetic records."""
    from agent_core.memory.derivation import derive_final_response_memory
    from agent_core.memory.journal import build_fallback_turn_memory
    from agent_core.memory.thread_state import create_conversation_turn_block

    manager = SessionManager(SessionRepository(root / "session.json"))
    state = manager.state
    results = {}
    for i in range(2000):
        block = create_conversation_turn_block(
            turn_index=i, user_message={"role": "user", "content": "Note."},
            assistant_message={"role": "assistant", "content": "OK."},
        )
        event = derive_final_response_memory(
            thread_id=manager.session_id, turn_index=i, exchange_index=0,
            assistant_content="OK.", source_block_id=block.block_id,
        )
        item = build_fallback_turn_memory(
            thread_id=manager.session_id, turn_index=i, user_intent="Note.", assistant_outcome="OK.",
            exchanges=[event], source_block_ids=[block.block_id],
        )
        state["context_blocks"].append(block.to_dict())
        state["memory"]["exchanges"].append(event.to_dict())
        state["memory"]["turns"].append(item.to_dict())
        if i+1 not in (100, 500, 1000, 2000):
            continue
        state["memory"] = manager.get_memory_journal().to_dict()
        timings = []
        for _ in range(5):
            start = perf_counter()
            changed = manager.reconcile_memory(max_handoff_chars=6000, max_turn_summary_chars=4000)
            timings.append(round((perf_counter() - start) * 1000, 3))
            assert not changed
        results[str(i+1)] = timings
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Run the paid Azure comparison only, 20 requests maximum")
    mode.add_argument("--fallback-live", action="store_true", help="Paid Azure budget pressure test, 4 requests maximum")
    mode.add_argument("--deferred-live", action="store_true", help="Paid Azure async GPT-5.5 control, 10 requests maximum")
    mode.add_argument("--split-live", action="store_true", help="Paid Azure async memory control, 10 requests maximum")
    parser.add_argument("--probes-only", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    with TemporaryDirectory() as work:
        root = Path(work)
        if args.live or args.fallback_live or args.split_live or args.deferred_live:
            result = {"azure": live(root, fallback_only=args.fallback_live, split=args.split_live, deferred=args.deferred_live)}
        else:
            samples = []
            if not args.probes_only:
                for j, window in enumerate((16000, 2048, 2048, 16000)):
                    samples.append({"window": window, "rows": scaling(root / str(j), window, 100)})
            result = {"scaling": samples, "probes": probes(root), "reconcile_ms": recovery_cost(root / "recovery")}
            if args.json is None:
                print(json.dumps(result, indent=2))
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
