from __future__ import annotations

import json
from dataclasses import replace
from threading import Event

import pytest

from agent_core import (
    AcceptancePolicy,
    AcceptanceResult,
    AgentRunService,
    CoreSettings,
    ExecutionContext,
    JsonFileRunStore,
    LLMBudget,
    LLMContextPolicy,
    MemoryUpdate,
    RunContext,
    StructuredTaskSpec,
)
from agent_core.llm.base import LLMCompletionResult
from agent_core.llm_budget import remaining_provider_seconds
from agent_core.spi import PolicyEngine, ToolRegistry, ToolResult
from agent_core.structured_tasks import StructuredTaskCheckpoint, StructuredTaskRecoveryError
from tests.test_model_led_runtime import FixtureProvider, Register, call_register
from tests.test_run_recovery import _contract_spec
from tests.test_structured_investigation import InvestigationProvider, ObservationTool

CONTEXT = RunContext(namespace_id="project", application_context={"environment_revision": "a"})
SPEC = StructuredTaskSpec(task_id="work", system_prompt="", objective="Find the value.")


def service(path, actor, policy=None, *, backend="native", memory_provider=None, tool=None, **settings):
    registry = ToolRegistry()
    registry.register(tool or Register())
    return AgentRunService(
        settings=CoreSettings(
            session_file=path / "unused.json", artifacts_directory=path / "artifacts",
            agent_kernel_backend=backend, **settings,
        ),
        provider=actor, memory_provider=memory_provider, acceptance=policy, tool_registry=registry,
        policy_engine=PolicyEngine(), run_store=JsonFileRunStore(path / "runs"),
    )


def follow(engine, source="one", run_id="two", spec=SPEC, instruction="Check again.", context=CONTEXT):
    return engine.continue_run(
        spec=spec, source_run_id=source, run_id=run_id, instruction=instruction, context=context,
    )


def checkpoint(engine, run_id="one"):
    return engine.get(namespace_id="project", run_id=run_id).checkpoint.payload


def records(messages):
    data = json.loads(next(m.content for m in messages if m.semantic_role == "objective"))
    return {item["key"]: item for item in map(json.loads, data.get("memory_records", "").splitlines()[1:])}


class Notes:
    def __init__(self):
        self.payloads = []

    def complete_text(self, *, messages, model, options, **kwargs):
        self.payloads.append(json.loads(messages[-1].content))
        self.model = model
        self.limit = options.max_output_tokens
        self.remaining = remaining_provider_seconds()
        return '{"turn_summary":"Checked", "next_handoff":"Follow up with Violet."}'


@pytest.mark.parametrize("backend", ["native", "langgraph"])
@pytest.mark.parametrize("verdict", ["accepted", "rejected", "inconclusive", "unavailable", "error"])
def test_scoped_validation_controls_continuation_and_synthesis(tmp_path, backend, verdict):
    notes = Notes()
    actor = FixtureProvider(call_register(), LLMCompletionResult("LILAC-49"), LLMCompletionResult("Done"))
    policy = AcceptancePolicy(
        lambda c: AcceptanceResult(verdict, memory_updates=(MemoryUpdate("room", "LILAC-49"),)),
        version="v1", max_repairs=0,
    )
    engine = service(tmp_path, actor, policy, backend=backend, memory_provider=notes)
    spec = replace(SPEC, memory_action="synthesize", allowed_tools=[Register.name],
                   memory_updates=(MemoryUpdate("cost", "15"),))
    result = engine.execute(spec=spec, context=CONTEXT, run_id="one")
    state = checkpoint(engine)
    memory = state["task_memory"]
    assert memory["validation"]["verdict"] == verdict
    assert memory["validation"]["candidate_id"] == result.metadata["candidate_id"]
    assert list(memory["validation"]["evidence_revisions"].values()) == ["fixture-v1"]
    assert state["messages"][-1]["content"] == result.raw_content == "LILAC-49"
    if result.verified:
        payload, = notes.payloads
        assert payload["validation"] == memory["validation"] and json.dumps(payload).count("LILAC-49") == 1
        assert payload["controller_state"]["completed_actions"][0]["tool_name"] == Register.name
    else:
        assert not notes.payloads and result.metadata["memory"]["reason"] == "withheld"
        assert "LILAC-49" not in json.dumps(memory)
    child = follow(engine)
    assert not child.tool_history and child.tool_calls_used == 0
    projection = records(actor.requests[-1])
    assert projection["cost"]["value"] == "15"
    assert ("LILAC-49" in str(actor.requests[-1])) == (verdict == "accepted")
    assert ("Follow up with Violet." in str(actor.requests[-1])) == result.verified
    if result.verified:
        assert projection["room"]["candidate"] == result.metadata["candidate_id"]
    else:
        assert "room" not in projection and "withheld" in str(actor.requests[-1])
    assert checkpoint(engine) == state
    assert not (tmp_path / "unused.json").exists()


@pytest.mark.parametrize("backend", ["native", "langgraph"])
def test_repaired_drafts_and_feedback_never_replay_or_consume_child_repairs(tmp_path, backend):
    actor = FixtureProvider(*(LLMCompletionResult(text) for text in ["bad-draft", "ok", "redo", "ok"]))
    policy = AcceptancePolicy(
        lambda c: AcceptanceResult("accepted") if c.content == "ok" else AcceptanceResult("rejected", ("BAD-DIAG",)),
        max_repairs=1,
    )
    engine = service(tmp_path, actor, policy, backend=backend)
    assert engine.execute(spec=SPEC, context=CONTEXT, run_id="one").verified
    assert follow(engine).verified
    assert len(actor.requests) == 4
    assert "bad-draft" in str(actor.requests[1])
    assert "bad-draft" not in str(actor.requests[2]) and "BAD-DIAG" not in str(actor.requests[2])
    assert not any(m.metadata.get("acceptance_feedback") for m in actor.requests[2])


def test_reduction_is_branch_local_ranked_and_bounded(tmp_path):
    actor = FixtureProvider(*(LLMCompletionResult("OK") for _ in range(10)))
    engine = service(tmp_path, actor, memory_retrieval_limit=1, memory_retrieval_chars=440)
    spec = replace(SPEC, memory_action="auto", memory_updates=(
        MemoryUpdate("people", "24", kind="constraint"), MemoryUpdate("lunch", "catering", pinned=False, kind="task"),
    ))
    result = engine.execute(spec=spec, context=CONTEXT, run_id="one")
    assert result.metadata["memory"]["reason"] == "structured_update" and len(result.llm_calls) == 1
    assert records(actor.requests[-1])["people"]["value"] == "24"
    conflict = follow(engine, spec=replace(spec, memory_updates=(MemoryUpdate("people", "28"),)))
    assert conflict.metadata["memory"]["mode"] == "model"
    assert records(actor.requests[-1])["people"]["state"] == "conflict"
    assert "value" not in records(actor.requests[-1])["people"]
    follow(engine, "two", "three", replace(SPEC, memory_updates=(MemoryUpdate("people", "32", "correct"),)))
    row = records(actor.requests[-1])["people"]
    assert row["value"] == "32" and row["replaces_turn"] == 1
    follow(engine, "three", "four", instruction="Arrange lunch")
    assert list(records(actor.requests[-1])) == ["lunch"]
    follow(engine, "four", "five", replace(SPEC, memory_updates=(MemoryUpdate("people", action="revoke"),)))
    follow(engine, "five", "six")
    assert records(actor.requests[-1])["people"]["state"] == "revoked"
    follow(engine, "one", "sibling")
    assert records(actor.requests[-1])["people"]["value"] == "24"
    engine.execute(spec=SPEC, context=CONTEXT, run_id="unrelated")
    assert not records(actor.requests[-1])
    engine.settings.memory_retrieval_chars = 20
    calls = len(actor.requests)
    with pytest.raises(ValueError, match="Active constraints"):
        follow(engine, "one", "tiny")
    assert len(actor.requests) == calls


def test_policy_revision_and_effective_scope_filter_records_and_prose(tmp_path):
    actor = FixtureProvider(LLMCompletionResult("SECRET-1"), *(LLMCompletionResult("OK") for _ in range(3)))
    policy = AcceptancePolicy(
        lambda c: AcceptanceResult("accepted", memory_updates=(MemoryUpdate("result", "SECRET-1"),)), version="v1",
    )
    engine = service(tmp_path, actor, policy)
    spec = replace(SPEC, memory_updates=(MemoryUpdate("input", "PRIVATE-2"),))
    engine.execute(spec=spec, context=CONTEXT, run_id="one")
    changed = service(tmp_path, actor, replace(policy, version="v2"))
    follow(changed)
    assert list(records(actor.requests[-1])) == ["input"] and "SECRET-1" not in str(actor.requests[-1])
    follow(engine, "one", "revised", context=replace(CONTEXT, application_context={"environment_revision": "b"}))
    assert not records(actor.requests[-1])
    assert "SECRET-1" not in str(actor.requests[-1]) and "PRIVATE-2" not in str(actor.requests[-1])
    changed.settings.allowed_http_hosts = []
    with pytest.raises(ValueError, match="scope"):
        follow(changed, "one", "new-scope")
    with pytest.raises(ValueError, match="thread"):
        follow(engine, "one", "another-thread", context=replace(CONTEXT, thread_id="another"))
    with pytest.raises(KeyError):
        follow(engine, "one", "another-project", context=replace(CONTEXT, namespace_id="another"))


def test_model_judgement_cannot_assert_facts(tmp_path):
    actor = FixtureProvider(LLMCompletionResult("guess"), LLMCompletionResult("done"))
    engine = service(tmp_path, actor, AcceptancePolicy(
        lambda c: AcceptanceResult("accepted", memory_updates=(MemoryUpdate("room", "invented"),)), strength="model",
    ))
    assert not engine.execute(spec=SPEC, context=CONTEXT, run_id="one").verified
    follow(engine)
    assert not records(actor.requests[-1]) and "invented" not in str(actor.requests[-1])


@pytest.mark.parametrize("backend", ["native", "langgraph"])
def test_investigation_supervisors_and_actor_share_records_and_instruction(tmp_path, backend):
    class Inspect(InvestigationProvider):
        def complete_with_tools(self, **kwargs):
            requests.append(kwargs["messages"])
            return super().complete_with_tools(**kwargs)

    requests = []
    actor = Inspect()
    engine = service(tmp_path, actor, backend=backend, tool=ObservationTool())
    source = service(tmp_path, FixtureProvider(LLMCompletionResult("Recorded")))
    source.execute(spec=replace(SPEC, memory_updates=[{"key": "ref", "value": "BERYL"}]), context=CONTEXT, run_id="one")
    spec = replace(SPEC, allowed_tools=["observe"], investigation=True, investigation_reflection="every_batch")
    assert follow(engine, spec=spec, instruction="Check 2026").ok
    assert len(requests) == 5
    for messages in requests:
        assert records(messages)["ref"]["value"] == "BERYL" and "Check 2026" in str(messages)


@pytest.mark.parametrize("backend", ["native", "langgraph"])
def test_pending_continuation_preserves_updates_and_binding(tmp_path, backend):
    class Pending(Register):
        def execute(self, arguments, context):
            return ToolResult.pending_result("Waiting", pending_id="wait")

    actor = FixtureProvider(LLMCompletionResult("source"), call_register(), LLMCompletionResult("done"))
    engine = service(tmp_path, actor, backend=backend, tool=Pending())
    engine.execute(spec=SPEC, context=CONTEXT, run_id="one")
    spec = replace(SPEC, allowed_tools=[Register.name], memory_updates=(MemoryUpdate("cost", "15"),))
    pending = follow(engine, spec=spec)
    assert pending.status == "pending" and not checkpoint(engine, "two")["task_memory"]["validation"]
    assert follow(engine, spec=spec).to_dict() == pending.to_dict()
    with pytest.raises(ValueError, match="different continuation"):
        follow(engine, spec=replace(spec, memory_updates=()))
    restarted = service(tmp_path, actor, backend=backend, tool=Pending())
    args = dict(context=CONTEXT, run_id="two", pending_id="wait", tool_content="observed")
    with pytest.raises(ValueError, match="specification"):
        restarted.resume_pending_tool(spec=replace(spec, memory_action="auto"), **args)
    result = restarted.resume_pending_tool(spec=spec, **args)
    assert result.ok and records(actor.requests[-1])["cost"]["value"] == "15"
    state = checkpoint(restarted, "two")["task_memory"]
    assert state["turn_index"] == 1 and len(state["memory_updates"]) == 1
    assert state["facts"]["cost"]["replaces_turn"] is None
    assert restarted.resume_pending_tool(spec=spec, **args).to_dict() == result.to_dict()


@pytest.mark.parametrize("failure", ["none", "budget", "input", "outage", "interrupted"])
def test_synthesis_budget_and_recovery_keep_validated_result(tmp_path, failure):
    class Worker(Notes):
        def complete_text(self, **kwargs):
            if failure == "outage":
                raise RuntimeError("offline")
            if failure == "interrupted":
                raise SystemExit("lost after reservation")
            return super().complete_text(**kwargs)

    notes = Worker()
    seen = []

    def validate(c):
        seen.append(c.candidate_id)
        return AcceptanceResult("accepted", memory_updates=(MemoryUpdate("cost", "20"),))

    policy = AcceptancePolicy(validate, version="v1")
    actor = FixtureProvider(LLMCompletionResult("verified"))
    engine = service(
        tmp_path, actor, policy, memory_provider=notes, memory_model="dedicated",
        memory_max_input_tokens=20 if failure == "input" else 24000,
        memory_max_output_tokens=123, memory_timeout_seconds=8,
    )
    spec = replace(SPEC, memory_action="synthesize", llm_budget=LLMBudget(max_calls=1 if failure == "budget" else 2))
    args = dict(spec=spec, context=CONTEXT, run_id="one")
    if failure == "interrupted":
        with pytest.raises(SystemExit):
            engine.execute(**args)
        engine = service(tmp_path, actor, policy, memory_provider=notes)
        result = engine.resume(**args)
    else:
        result = engine.execute(**args)
    assert result.verified and len(seen) == len(actor.requests) == 1
    assert result.metadata["memory"]["degraded"] == (failure != "none")
    state = checkpoint(engine)
    assert state["task_memory"]["facts"]["cost"]["value"] == "20"
    assert state["llm_budget_usage"] == result.metadata["llm_budget_usage"]
    assert state["llm_budget_usage"]["calls_started"] == (1 if failure in ("budget", "input") else 2)
    assert len(result.llm_calls) == (2 if failure in ("none", "outage") else 1)
    if failure == "none":
        assert result.llm_calls[-1].purpose == "task_memory"
        assert notes.model == "dedicated" and notes.limit == 123 and 0 < notes.remaining <= 8
    if failure == "interrupted":
        assert result.metadata["memory"]["reason"] == "interrupted"
    assert engine.execute(**args).to_dict() == engine.resume(**args).to_dict() == result.to_dict()


@pytest.mark.parametrize("scenario", ["applied", "stale", "failed"])
def test_deferred_publication_only_refines_own_generation(tmp_path, scenario):
    class Delayed(Notes):
        def complete_text(self, **kwargs):
            started.set()
            assert release.wait(10)
            return super().complete_text(**kwargs)

    started, release = Event(), Event()
    actor = FixtureProvider(LLMCompletionResult("local result"), LLMCompletionResult("branch"), LLMCompletionResult("end"))
    engine = service(tmp_path, actor, memory_async=True, memory_provider=Delayed())
    spec = replace(SPEC, memory_action="auto", llm_budget=LLMBudget(max_calls=1 if scenario == "failed" else 2))
    try:
        result = engine.execute(spec=spec, context=CONTEXT, run_id="one")
        assert result.metadata["memory"]["mode"] == "deferred" and len(result.llm_calls) == 1
        if scenario != "failed":
            assert started.wait(4)
            with pytest.raises(TimeoutError):
                engine.wait_for_memory(0)
        follow(engine, spec=replace(SPEC, memory_updates=(MemoryUpdate("cost", "32", "correct"),)))
        branch = checkpoint(engine, "two")
        if scenario == "stale":
            state = engine.get(namespace_id="project", run_id="one")
            state.checkpoint.sequence += 1
            engine.run_store.save(state)
        release.set()
        report, = engine.wait_for_memory(10)
        assert report["status"] == scenario and report["job_id"] == result.metadata["memory"]["job_id"]
        assert report["combined_budget_usage"]["calls_started"] == (1 if scenario == "failed" else 2)
        assert len(report["llm_calls"]) == (0 if scenario == "failed" else 1)
        assert checkpoint(engine, "two") == branch
        assert engine.execute(spec=spec, context=CONTEXT, run_id="one").to_dict() == result.to_dict()
        follow(engine, "one", "three")
        assert ("Violet" in str(actor.requests[-1])) == (scenario == "applied")
    finally:
        release.set()
        engine.close()


def test_standalone_roundtrip_scope_and_legacy_checkpoint(tmp_path):
    actor = FixtureProvider(LLMCompletionResult("ok"), LLMCompletionResult("again"))
    engine = service(tmp_path, actor)
    context = ExecutionContext.from_run_context(context=CONTEXT.with_run_id("one"), settings=engine.settings)
    runner = engine.executor
    checkpoints = []
    result = runner.run(spec=SPEC, context=context, on_checkpoint=lambda cp: checkpoints.append(cp.to_dict()))
    assert result.ok and len(result.llm_calls) == 1
    saved = StructuredTaskCheckpoint.from_dict(checkpoints[-1])
    assert saved.to_dict() == checkpoints[-1]
    with pytest.raises(StructuredTaskRecoveryError, match="different execution context"):
        runner.resume(spec=SPEC, context=replace(context, namespace_id="another"), checkpoint=saved)
    assert runner.resume(spec=SPEC, context=context, checkpoint=saved).to_dict() == result.to_dict()
    legacy = dict(checkpoints[-1], schema_version=7)
    del legacy["task_memory"]
    old = StructuredTaskCheckpoint.from_dict(legacy)
    assert runner.resume(spec=SPEC, context=context, checkpoint=old).ok
    assert len(actor.requests) == 1


@pytest.mark.parametrize("fields", [
    {"memory_action": "invalid"}, {"memory_updates": [{"key": "x", "value": ""}]},
    {"memory_updates": [MemoryUpdate("x", "a"), MemoryUpdate("x", "b")]},
])
def test_invalid_memory_options(fields):
    with pytest.raises(ValueError):
        replace(SPEC, **fields)


@pytest.mark.parametrize("stop", ["output_truncation", "refusal", "continuation_required"])
def test_incomplete_candidates_are_withheld_without_a_validator(tmp_path, stop):
    actor = FixtureProvider(LLMCompletionResult("UNUSABLE", stop_reason=stop), LLMCompletionResult("ok"))
    engine = service(tmp_path, actor)
    spec = replace(SPEC, memory_action="synthesize")
    result = engine.execute(spec=spec, context=CONTEXT, run_id="one")
    assert len(result.llm_calls) == 1 and result.metadata["memory"]["reason"] == "withheld"
    assert follow(engine).ok and "UNUSABLE" not in str(actor.requests[-1])


def test_record_and_instruction_survive_context_projection_and_contract_finalization(tmp_path):
    actor = FixtureProvider(
        LLMCompletionResult("initial"), LLMCompletionResult("first draft"),
        LLMCompletionResult('{"summary":"final"}'), LLMCompletionResult("done"),
    )
    engine = service(tmp_path, actor)
    source = replace(SPEC, memory_updates=(MemoryUpdate("group", "BERYL"),))
    engine.execute(spec=source, context=CONTEXT, run_id="one")
    spec = replace(
        _contract_spec(), context="." * 50000, allowed_tools=[Register.name],
        llm_context_policy=LLMContextPolicy(max_context_tokens=4096, reserved_output_tokens=256),
    )
    result = follow(engine, spec=spec, instruction="Report the group.")
    assert result.output == {"summary": "final"} and result.metadata["contract_finalization"]
    for messages in actor.requests[1:]:
        assert records(messages)["group"]["value"] == "BERYL"
        assert "Report the group." in str(messages) and spec.objective in str(messages)
    assert follow(engine, "two", "three").ok
    assert "first draft" not in str(actor.requests[-1])
    assert sum(m.content == result.raw_content for m in actor.requests[-1]) == 1


def test_recover_schema_seven_and_fail_closed_on_damaged_snapshot(tmp_path):
    actor = FixtureProvider(LLMCompletionResult("value"), LLMCompletionResult("correct"))
    policy = AcceptancePolicy(lambda c: AcceptanceResult("accepted", memory_updates=(MemoryUpdate("cost", "15"),)))
    engine = service(tmp_path, actor, policy)
    engine.execute(spec=SPEC, context=CONTEXT, run_id="one")
    state = engine.get(namespace_id="project", run_id="one")
    del state.checkpoint.payload["task_memory"]
    state.checkpoint.payload["schema_version"] = 7
    engine.run_store.save(state)
    assert follow(engine).verified
    assert records(actor.requests[-1])["cost"]["value"] == "15"
    assert "value" in [m.content for m in actor.requests[-1]]
    state = engine.get(namespace_id="project", run_id="two")
    state.checkpoint.payload["task_memory"]["facts"]["cost"]["state"] = "revoked"
    engine.run_store.save(state)
    with pytest.raises(ValueError, match="invalid structured checkpoint"):
        follow(engine, "two", "three")
    assert len(actor.requests) == 2


def test_memory_options_are_bound_before_first_checkpoint(tmp_path):
    actor = FixtureProvider(LLMCompletionResult("OK"))
    engine = service(tmp_path, actor)

    def interrupt(run_id):
        raise SystemExit(run_id)

    with pytest.raises(SystemExit):
        engine.execute(spec=SPEC, context=CONTEXT, run_id="one", on_started=interrupt)
    with pytest.raises(ValueError, match="different specification"):
        engine.resume(spec=replace(SPEC, memory_action="synthesize"), context=CONTEXT, run_id="one")
    assert engine.resume(spec=SPEC, context=CONTEXT, run_id="one").ok
    assert len(actor.requests) == 1


def test_repeated_value_keeps_history_but_a_correction_replaces_stale_prose(tmp_path):
    actor = FixtureProvider(
        call_register(), LLMCompletionResult("OLD-VALUE"), LLMCompletionResult("repeat"), LLMCompletionResult("new"),
    )
    engine = service(tmp_path, actor)
    spec = replace(SPEC, memory_updates=(MemoryUpdate("amount", "OLD-VALUE"),), allowed_tools=[Register.name])
    engine.execute(spec=spec, context=CONTEXT, run_id="one")
    follow(engine, spec=spec)
    assert any(m.role == "tool" and json.loads(m.content)["content"] == "42" for m in actor.requests[-1])
    assert any(m.role == "assistant" and m.content == "OLD-VALUE" for m in actor.requests[-1])
    follow(engine, "one", "correction", replace(spec, memory_updates=(MemoryUpdate("amount", "NEW", "correct"),)))
    assert records(actor.requests[-1])["amount"]["value"] == "NEW"
    assert "OLD-VALUE" not in str(actor.requests[-1])
