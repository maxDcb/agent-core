"""Opt-in paired, synthetic Azure benchmark. No prompts, answers or credentials are logged."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "c219c62b5ed7509a1936ff975f8ec9a1f228be21"


def test_case(root, case, profile, block):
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
    from agent_core.conversation import AgentOrchestrator, ConversationAgent, SessionManager, SessionRepository
    from agent_core.spi import PolicyEngine, ToolRegistry, ToolResult, build_provider, build_tool_definition
    from docs.performance_agentique.memoire import azure_endpoint

    model = os.getenv("AGENT_CORE_MODEL", "gpt-5.5")
    settings = CoreSettings(
        model=model, memory_model=model, llm_provider="azure_openai",
        azure_openai_api_key=os.environ["AZURE_OPENAI_API_KEY"],
        azure_openai_endpoint=azure_endpoint("AZURE_OPENAI_ENDPOINT"),
        azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
        llm_timeout_seconds=45, llm_max_output_tokens=1200, memory_max_output_tokens=900,
        llm_context_policy=LLMContextPolicy(16_000, reserved_output_tokens=1200),
        allowed_read_roots=[], allowed_http_hosts=[], allowed_http_methods=[],
        session_file=root / "session.json", artifacts_directory=root / "artifacts",
        base_system_prompt="Use the current records. Follow the requested output format exactly.",
        memory_reasoning_effort="low",
    )
    context = RunContext(namespace_id="demo", parent_id="job", thread_id="project",
                         application_context={"environment_revision": "v1"})
    chat = profile.startswith("chat")
    supervised = profile.endswith("review")
    records = {
        "F17": {"qty": 70, "sku": "A21"}, "A21": {"per_box": 12, "site": "L22"},
        "L22": {"free_boxes": 5, "backup": "R13"}, "R13": {"free_boxes": 3},
    }
    if case == "offers":
        records = {
            "K31": {"offers": ["A63", "B38", "C51"]}, "A63": {"net": 155, "hours": 3},
            "B38": {"net": 178, "hours": 1}, "C51": {"net": 153, "hours": 4},
        }

    class Read:
        name = "lookup"
        description = ("Read offer index or quote by key." if case == "offers"
                       else "Read order, SKU or site by its exact key.")

        def schema(self):
            return build_tool_definition(name=self.name, description=self.description, parameters={
                "type": "object", "properties": {"key": {"type": "string"}},
                "required": ["key"], "additionalProperties": False,
            })

        def execute(self, arguments, context):
            row = records.get(arguments["key"])
            return ToolResult(ok=bool(row), content=json.dumps(row), metadata={"environment_revision": "v1"})

    extras = tuple(MemoryUpdate(f"item_{i}", f"ID{i}") for i in range(12))
    registry = ToolRegistry()
    if case == "correction":
        steps = [
            ("Retenir le site de livraison fourni. Réponds uniquement OK.", (MemoryUpdate("site_code", "LAVANDE-71"),), "synthesize"),
            ("Applique le changement de site. Réponds uniquement OK.", (MemoryUpdate("site_code", "NOISETTE-82", "correct"),), "auto"),
            ("Enregistre les autres références. Réponds uniquement OK.", extras, "auto"),
            ("Où livrer la commande ? Réponds uniquement par le code exact.", (), "local"),
        ]
        expected = ["OK", "OK", "OK", "NOISETTE-82"]
    elif case == "offers":
        registry.register(Read())
        steps = [(
            "Read index K31 and all its quotes. Compute each cost as net plus hours times the hourly fee. "
            "That fee is the integer constraint in memory. Never assume a missing fee. Select the least "
            "expensive quote. Return only its code and total as code|total, no currency or explanation.",
            (*extras, MemoryUpdate("surcharge", "17", kind="constraint")), "local",
        )]
        expected = ["B38|195"]
    else:
        registry.register(Read())
        dense = case == "dense"
        steps = [(
            "Allocate order F17. Look up the order, SKU and both sites. Include the safety allowance "
            "from memory in the quantity before rounding up to whole boxes. Never invent the allowance. "
            "Fill the primary site first. Return ONLY the two box counts as primary|backup.",
            (*(extras if dense else ()), MemoryUpdate("buffer_sku", "Add 7 units to the order.", kind="constraint")),
            "local",
        )]
        expected = ["5|2"]

    def verify(candidate):
        evidence = case == "correction" or all(candidate.has_observation(
            "lookup", arguments={"key": key}, content=json.dumps(row), environment_revision="v1",
        ) for key, row in records.items())
        valid = evidence and candidate.content.strip() == expected[int(candidate.context.run_id) - 1]
        return AcceptanceResult("accepted" if valid else "rejected", () if valid else ("Recheck data and format.",))

    store = JsonFileRunStore(root / "runs")
    common = dict(
        settings=settings, provider=build_provider(settings), policy_engine=PolicyEngine(),
        acceptance=AcceptancePolicy(verify, version="paired-v1", max_repairs=1 if case != "correction" else 0),
    )
    if chat:
        agent = ConversationAgent(run_store=store, orchestrator=AgentOrchestrator(
            **common, registry=registry, session_manager=SessionManager(SessionRepository(settings.session_file)),
        ))
    else:
        agent = AgentRunService(**common, tool_registry=registry, run_store=store)
    try:
        for i, (prompt, updates, action) in enumerate(steps, 1):
            limit = 2 if case == "correction" else 18 if supervised else 8
            options = dict(memory_updates=updates, memory_action=action, reasoning_effort="low", max_tool_calls=8,
                           deadline_seconds=150, llm_budget=LLMBudget(
                               max_calls=limit, max_provider_requests=limit, max_total_tokens=48000,
                           ))
            start = perf_counter()
            if chat:
                factory = RunOptions.deep_investigate if supervised else RunOptions.direct
                result = agent.execute_turn(thread_id="project", user_input=prompt, context=context,
                                            options=factory(**options), run_id=str(i))
            else:
                spec = StructuredTaskSpec(
                    task_id="demo", objective=prompt, system_prompt="Use the supplied data.",
                    allowed_tools=[] if case == "correction" else ["lookup"], max_iterations=10,
                    investigation=supervised, **options,
                )
                if i == 1:
                    result = agent.execute(spec=spec, context=context, run_id=str(i))
                else:
                    result = agent.continue_run(source_run_id=str(i - 1), instruction="Use the current data.",
                                                spec=spec, context=context, run_id=str(i))
            seconds = round(perf_counter() - start, 4)
            usage = result.to_dict()["usage"]
            calls = [{
                "purpose": c.purpose, "model": c.request_parameters.get("reported_model") or c.model,
                "attempts": c.provider_attempts, "failed": c.failed,
                "input": c.usage.input_tokens if c.usage else None, "output": c.usage.output_tokens if c.usage else None,
                "cached": c.usage.cached_input_tokens if c.usage else None,
            } for c in result.llm_calls]
            yield dict(block=block, case=case, profile=profile, step=i, verified=result.verified,
                       status=result.status, outcome=result.outcome, seconds=seconds, calls=calls,
                       tokens=usage["total_tokens"], complete=usage["token_usage_complete"])
            if not usage["token_usage_complete"] or not calls:
                raise RuntimeError("Incomplete provider accounting, stopping paid run")
            if result.status != "completed":
                break
    finally:
        (agent.orchestrator if chat else agent).close()


def historical(root, output, arm, code):
    """Replay the two original dialogues and all three local structured blocks."""
    from docs.performance_agentique.memoire import live
    from docs.performance_agentique.taches_azure import CASES, measure

    def save(group, rows):
        with output.open("a", encoding="utf-8", newline="\n") as f:
            for row in rows:
                # The original harness labels the package by its own hardcoded revision.
                row.pop("revision", None)
                if not row["complete"] or not row["calls"]:
                    raise RuntimeError("Incomplete provider accounting, stopping paid run")
                f.write(json.dumps(dict(group=group, arm=arm, code=code, **row), separators=(",", ":")) + "\n")

    save("chat", live(root / "chat"))
    for block in (1, 2, 3):
        for case in (CASES if block % 2 else reversed(CASES)):
            path = root / str(block) / case
            temp = root / f"{block}-{case}.jsonl"
            measure(path, "local", case, block, temp)
            save("task", [json.loads(line) for line in temp.read_text(encoding="utf-8").splitlines()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="Paid Azure run, up to 120 requests per arm")
    parser.add_argument("--arm", choices=("before", "after"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offers", action="store_true", help="Only the separate quote selection test, 52 requests maximum")
    group.add_argument("--historical", action="store_true", help="Original dialogue and task probes, 56 requests maximum")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    args.output.touch(exist_ok=False)
    with TemporaryDirectory() as work:
        root = Path(work)
        package = ROOT
        if args.arm == "before":
            raw = subprocess.check_output(["git", "archive", "--format=zip", BASELINE, "agent_core"], cwd=ROOT)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                archive.extractall(root)
            package = root
        sys.path[:0] = [str(package), str(ROOT)]
        import agent_core

        assert Path(agent_core.__file__).resolve().parent.parent == package
        digest = hashlib.sha256()
        for file in sorted((package / "agent_core").rglob("*.py")):
            digest.update(file.relative_to(package).as_posix().encode())
            digest.update(file.read_text(encoding="utf-8").encode())
        if args.historical:
            historical(root, args.output, args.arm, digest.hexdigest())
            return
        cases = ("offers",) if args.offers else ("order", "dense", "correction")
        runs = [(case, profile) for case in cases
                for profile in ("task", "chat", "task_review", "chat_review")
                if case != "correction" or not profile.endswith("review")]
        for case, profile in (runs if args.block % 2 else reversed(runs)):
            for row in test_case(root / case / profile, case, profile, args.block):
                with args.output.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(dict(arm=args.arm, code=digest.hexdigest(), **row), separators=(",", ":")) + "\n")
                print(case, profile, row["step"], row["outcome"], row["seconds"], row["tokens"], flush=True)


if __name__ == "__main__":
    main()
