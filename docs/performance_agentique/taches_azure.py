"""Opt-in paired Azure benchmark for two pinned structured runtimes. Only synthetic task data."""

from __future__ import annotations

import argparse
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

REVISIONS = {
    "before": "5b39aee5045abe5e153b01730fb0c33b1e297baa",
    "local": "9a5341783881eb7d0b13fc324e5ba97af83a0954",
}
MODEL = "gpt-5.5"
ROOT = Path(__file__).resolve().parents[2]
CASES = ("cells", "short", "investigation", "catalog")
STEPS = (
    "Pour notre atelier, retiens la référence BERYL-391, 24 participants et 6 places par table. Réponds uniquement OK.",
    "Correction pour cet atelier, il y aura 32 participants. Le reste est inchangé. Réponds uniquement OK.",
    "Parenthèse indépendante. Combien font 17 + 8 ? Donne uniquement le nombre.",
    "Revenons à notre atelier. Donne la référence exacte et le nombre minimal de tables avec les données à jour. ",
)
ROOMS = [
    {"salle": f"R{i:02}", "tables": (3 * i + 2) % 9 + 1, "disponible": i % 4 == 0}
    for i in range(1, 41)
]
CATALOG = json.dumps(ROOMS, ensure_ascii=False, separators=(",", ":"))
ROOM = next(row["salle"] for row in ROOMS if row["disponible"] and row["tables"] >= 6)


def measure(root, mode, case, block, output):
    from agent_core import (
        AcceptancePolicy,
        AcceptanceResult,
        AgentRunService,
        JsonFileRunStore,
        LLMBudget,
        RunContext,
        StructuredOutputContract,
        StructuredTaskSpec,
    )
    from agent_core.llm.base import LLMCallRecord
    from agent_core.spi import PolicyEngine, ToolRegistry, build_provider
    from docs.performance_agentique.memoire import azure_endpoint, settings_for
    from examples.benchmark_scaling import ReadNumber

    cells = case in ("cells", "investigation")
    settings = settings_for(
        root, 16000, llm_provider="azure_openai", model=MODEL, memory_model=MODEL, memory_async=mode == "deferred",
        azure_openai_api_key=os.environ["AZURE_OPENAI_API_KEY"],
        azure_openai_endpoint=azure_endpoint("AZURE_OPENAI_ENDPOINT"),
        azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
        llm_timeout_seconds=45, llm_max_output_tokens=900, memory_max_output_tokens=900,
        memory_reasoning_effort="low",
    )
    settings.base_system_prompt = "Solve the synthetic task. Respect the current objective and the requested format."
    context = RunContext(namespace_id="demo", parent_id="job", application_context={"environment_revision": "v1"})
    values = (17, 23, 31)
    tool = ReadNumber(values)
    registry = ToolRegistry()
    if cells:
        registry.register(tool, independent_read=True)
    contract = StructuredOutputContract(
        name="workshop", schema={
            "type": "object", "properties": {"answer": {"type": "string"}},
            "required": ["answer"], "additionalProperties": False,
        },
    )
    expected = ("OK", "OK", "25", "BERYL-391|6" + ("|" + ROOM if case == "catalog" else ""))

    def verify(candidate):
        if cells:
            proof = all(
                candidate.has_observation(tool.name, arguments={"index": i}, content=str(v), environment_revision="v1")
                for i, v in enumerate(values)
            )
            valid = proof and tool.reads == [0, 1, 2] and candidate.content.strip() == str(sum(values))
        else:
            index = int(candidate.context.run_id[-1]) - 1
            valid = candidate.output == {"answer": expected[index]}
        return AcceptanceResult("accepted" if valid else "rejected")

    service = AgentRunService(
        settings=settings, provider=build_provider(settings), tool_registry=registry, policy_engine=PolicyEngine(),
        run_store=JsonFileRunStore(root / "runs"),
        acceptance=AcceptancePolicy(verify, version="bench-v1", max_repairs=0),
    )
    try:
        for i in range(1, (1 if cells else 4) + 1):
            extra = {}
            if not cells and mode != "before":
                from agent_core import MemoryUpdate
                extra["memory_action"] = "local" if mode == "local" else "auto"
                extra["memory_updates"] = {
                    1: (
                        MemoryUpdate("reference", "BERYL-391"), MemoryUpdate("participants", "24"),
                        MemoryUpdate("places_par_table", "6", kind="constraint"),
                    ),
                    2: (MemoryUpdate("participants", "32", action="correct"),),
                }.get(i, ())
            if cells:
                objective = "Sum cells 0, 1 and 2. Return only the integer."
                instructions = "Use exactly one reading per cell. Reuse readings if already provided."
            else:
                objective = STEPS[i - 1]
                instructions = "Le champ JSON answer contient uniquement la réponse demandée, sans explication."
                if i == 4:
                    objective += (
                        "Choisis aussi la première salle disponible du catalogue dans l'ordre des codes, avec au "
                        "moins ce nombre de tables. Format exact référence|nombre|code."
                        if case == "catalog" else "Format exact référence|nombre."
                    )
            limit = 3 if case == "investigation" else 2 if mode in ("auto", "deferred") else 1
            spec = StructuredTaskSpec(
                task_id="sum" if cells else "workshop", objective=objective, system_prompt=instructions,
                context=CATALOG if case == "catalog" else "", output_contract=None if cells else contract,
                allowed_tools=[tool.name] if cells else [], max_tool_calls=3 if cells else 0,
                initial_reads=[(tool.name, {"index": n}) for n in range(3)] if cells else [],
                investigation=case == "investigation", max_iterations=2, max_schema_repairs=0,
                reasoning_effort="low", deadline_seconds=90,
                llm_budget=LLMBudget(
                    max_calls=limit, max_provider_requests=limit, max_output_tokens=900 * limit,
                    max_total_tokens=16000,
                ), **extra,
            )
            run_id = f"step-{i}"
            start = perf_counter()
            if i == 1:
                result = service.execute(spec=spec, context=context, run_id=run_id)
            else:
                result = service.continue_run(
                    spec=spec, context=context, run_id=run_id, source_run_id=f"step-{i - 1}",
                    instruction="Applique la consigne de cette étape en tenant compte des corrections.",
                )
            elapsed = perf_counter() - start
            jobs = service.wait_for_memory(50) if mode == "deferred" else []
            done = perf_counter() - start
            calls = list(result.llm_calls)
            for job in jobs:
                calls.extend(LLMCallRecord.from_dict(c) for c in job["llm_calls"])
            main_usage = result.to_dict()["usage"]
            complete = main_usage["token_usage_complete"] and all(
                c and c.usage and not c.failed and c.provider_attempts == 1 for c in calls
            )
            details = []
            for call in calls:
                usage = call.usage
                model = call.request_parameters.get("reported_model")
                if usage and not (model or "").startswith(MODEL):
                    raise RuntimeError("Unexpected deployment")
                details.append({
                    "purpose": call.purpose, "model": model, "seconds": call.duration_seconds,
                    "input": usage.input_tokens if usage else None, "output": usage.output_tokens if usage else None,
                    "cached": usage.cached_input_tokens if usage else None,
                    "reasoning": usage.reasoning_output_tokens if usage else None,
                    "requests": call.provider_attempts, "failed": call.failed,
                })
            events = service.journal.read(namespace_id="demo", run_id=run_id, kind="model.completed")
            if complete:
                assert [c.journal_call_id for c in result.llm_calls] == [e.correlation_id for e in events]
                assert main_usage["total_tokens"] == sum(e.payload["usage"]["total_tokens"] for e in events)
            row = {
                "revision": REVISIONS["before" if mode == "before" else "local"], "block": block,
                "mode": mode, "case": case, "step": i, "verified": result.verified, "outcome": result.outcome,
                "termination": result.termination_reason, "seconds": round(elapsed, 4), "done": round(done, 4),
                "tools": result.tool_calls_used, "memory": result.metadata.get("memory", {}).get("mode"),
                "jobs": [job["status"] for job in jobs], "complete": complete, "calls": details,
            }
            with output.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
            print(block, mode, case, i, result.outcome, round(elapsed, 3), "s",
                  sum(c.usage.total_tokens for c in calls) if complete else "incomplete", flush=True)
            if not complete or result.status != "completed":
                raise RuntimeError(f"Trial stopped: {result.termination_reason}")
    finally:
        if mode != "before":
            service.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="Paid Azure run, 72 requests maximum")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory", action="store_true", help="Only the two additional modes, 16 requests maximum")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    if args.worker:
        package, mode, block = args.worker
        sys.path[:0] = [package, str(ROOT)]
        import agent_core
        assert Path(agent_core.__file__).resolve().parent.parent == Path(package)
        with TemporaryDirectory() as work:
            order = CASES if int(block) % 2 else tuple(reversed(CASES))
            for case in (("catalog",) if args.memory else order):
                measure(Path(work) / case, mode, case, int(block), args.output)
        return
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.touch(exist_ok=False)
    with TemporaryDirectory() as work:
        for key, revision in REVISIONS.items():
            raw = subprocess.check_output(["git", "archive", "--format=zip", revision, "agent_core"], cwd=ROOT)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                archive.extractall(Path(work) / key)
        orders = (("auto", "deferred"),) if args.memory else (
            ("before", "local"), ("local", "before"), ("before", "local"),
        )
        for block, order in enumerate(orders, 1):
            for mode in order:
                package = Path(work) / ("before" if mode == "before" else "local")
                command = [sys.executable, str(Path(__file__).resolve()), "--live", "--output", str(args.output.resolve()),
                           "--worker", str(package), mode, str(block)]
                subprocess.run(command + (["--memory"] if args.memory else []), check=True)


if __name__ == "__main__":
    main()
