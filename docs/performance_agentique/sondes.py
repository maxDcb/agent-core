"""Reproduce the 0.7.0 observations with local test doubles. Run as a module from the repository root."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_core import (
    AcceptancePolicy,
    AcceptanceResult,
    CoreSettings,
    JsonFileRunStore,
    RunContext,
    RunOptions,
    StructuredTaskSpec,
)
from agent_core.conversation import ConversationAgent
from agent_core.evidence import EvidenceLedger, EvidencePolicy
from agent_core.execution_journal import SqliteExecutionJournal
from agent_core.llm.base import LLMCompletionResult, LLMTokenUsage, LLMToolCall, publish_llm_completion
from agent_core.orchestrator import AgentOrchestrator
from agent_core.session_manager import SessionManager
from agent_core.session_repo import SessionRepository
from agent_core.spi import PolicyEngine, ToolRegistry
from examples.benchmark_fixture import setup_measurement
from tests.test_investigation_modes import (
    EchoTool,
    ScriptedProvider,
    critique_payload,
    decision_payload,
    reflection_payload,
    tool_call,
)
from tests.test_model_led_runtime import FixtureProvider, build_service


class TypedProvider(ScriptedProvider):
    def __init__(self, *, draft, publish):
        self.publish = publish
        super().__init__(
            chat=[LLMCompletionResult(content="first draft")] if draft else [
                tool_call(value="42"), LLMCompletionResult(content="42")
            ],
            plans=[{"objective": "Report 42.", "plan": ["Read value"]}],
            reflections=[reflection_payload(new_facts=["42"], should_continue=False)],
            decisions=[decision_payload("final", reason_summary="done")],
            critiques=[critique_payload(approved=True)],
            finals=[LLMCompletionResult(content="changed" if draft else "42")],
        )

    def complete_text(self, *, messages, model, temperature, options=None):
        text = super().complete_text(messages=messages, model=model, temperature=temperature, options=options)
        return self.record(LLMCompletionResult(content=text))

    def complete_with_tools(self, *, messages, tools, model, temperature, options=None):
        return self.record(super().complete_with_tools(
            messages=messages, tools=tools, model=model, temperature=temperature, options=options,
        ))

    def record(self, result):
        result.usage = LLMTokenUsage(10, 2, 12)
        return publish_llm_completion(result) if self.publish else result


def conversation(path, mode, *, kernel="native", draft=False, publish=True):
    provider = TypedProvider(draft=draft, publish=publish)
    settings = CoreSettings(
        model="mock", memory_model="mock", agent_kernel_backend=kernel,
        session_file=path / "session.json", artifacts_directory=path / "artifacts",
        base_system_prompt="system", turn_memory_synthesis_prompt="memory",
    )
    registry = ToolRegistry()
    registry.register(EchoTool())
    engine = AgentOrchestrator(
        settings=settings, provider=provider, registry=registry, policy_engine=PolicyEngine(),
        session_manager=SessionManager(SessionRepository(settings.session_file)),
    )
    agent = ConversationAgent(orchestrator=engine, run_store=JsonFileRunStore(path / "runs"))
    context = RunContext(namespace_id="demo", run_id="first")
    request = dict(user_input="Report 42.", thread_id="one", context=context)
    result = agent.execute_turn(**request, options=getattr(RunOptions, mode)())
    events = engine.journal.read(namespace_id="demo", run_id="first", kind="model.completed")
    summary = {
        "mode": mode, "kernel": kernel, "draft": draft, "publish": publish,
        "purposes": [e.payload["purpose"] for e in events],
        "journal_tokens": sum(e.payload["usage"]["total_tokens"] for e in events),
        "result_usage": result.to_dict()["usage"], "answer": result.raw_content,
        "outcome": result.outcome, "stop": result.metadata.get("stop_reason"),
    }
    if mode == "direct":
        try:
            agent.execute_turn(**request, options=RunOptions.deep_investigate())
        except ValueError as exc:
            if "different run options" not in str(exc):
                raise
            summary["mode_change_rejected"] = True
        else:
            raise AssertionError("Reused a run after an options change")
    return summary


def reuse(path):
    args = dict(directory=path, objective="read number", value=42, model="mock", budget={"iterations": 6, "tools": 4})
    first, spec, ctx = setup_measurement(**args, acceptance=AcceptancePolicy(
        lambda c: AcceptanceResult("accepted" if c.content == "42" else "rejected"), max_repairs=0, version="v1",
    ))
    a = first.execute(spec=spec, context=ctx, run_id="one")
    seen = []

    def reject(candidate):
        seen.append(candidate.content)
        return AcceptanceResult("rejected")

    second, spec, ctx = setup_measurement(**args, acceptance=AcceptancePolicy(reject, max_repairs=0, version="v2"))
    try:
        second.execute(spec=spec, context=ctx, run_id="one")
    except ValueError as exc:
        if "different acceptance policy" not in str(exc):
            raise
    else:
        raise AssertionError("Reused a run after a policy change")
    before = len(seen)
    c = second.execute(spec=spec, context=ctx, run_id="two")
    return {"outcomes": [a.outcome, "policy_change_rejected", c.outcome], "new_validator_calls": [before, len(seen) - before]}


def failed_read(path, *, check_status):
    provider = FixtureProvider(
        LLMCompletionResult(content="", tool_calls=[LLMToolCall("cell", "read_register", '{"other":1}')]),
        LLMCompletionResult(content="42"),
    )
    statuses = []

    def validate(candidate):
        statuses.extend(record.status for record in candidate.observations)
        proof = candidate.has_observation("read_register") if check_status else bool(candidate.evidence_ids)
        return AcceptanceResult("accepted" if candidate.content == "42" and proof else "rejected")

    service, register = build_service(path, "native", provider, AcceptancePolicy(validate, max_repairs=0))
    result = service.execute(
        spec=StructuredTaskSpec(task_id="read", system_prompt="", objective="Read and report", allowed_tools=["read_register"]),
        context=RunContext(namespace_id="demo", run_id="read"),
    )
    return {"check_status": check_status, "reads": register.calls, "statuses": statuses, "outcome": result.outcome}


def search(path, preview):
    ledger = EvidenceLedger(SqliteExecutionJournal(path / "events.sqlite3"), policy=EvidencePolicy(preview_bytes=preview))
    context = dict(namespace_id="demo", run_id=str(preview))
    for i in range(45):
        ledger.record(**context, kind="tool_observation", source="cell", source_id=str(i),
                      status="ok", content="MAGENTA" if i == 0 else "cyan")
    page = ledger.retrieve(**context, query="magenta")
    older = ledger.retrieve(**context, query="magenta", before_sequence=page.next_before_sequence)
    return {"preview_bytes": preview, "hits_per_page": [len(page.records), len(older.records)]}


def main():
    with TemporaryDirectory() as work:
        root = Path(work)
        print(json.dumps({
            "conversation": [
                conversation(root / mode / str(publish), mode, publish=publish)
                for mode in ("direct", "investigate", "deep_investigate") for publish in (False, True)
            ] + [
                conversation(root / kernel / str(draft), "deep_investigate", kernel=kernel, draft=draft)
                for kernel in ("native", "langgraph") for draft in (False, True)
            ],
            "reused_id": reuse(root / "reuse"),
            "evidence": [failed_read(root / str(flag), check_status=flag) for flag in (False, True)],
            "search": [search(root / "search", size) for size in (0, 32)],
        }, indent=2))


if __name__ == "__main__":
    main()
