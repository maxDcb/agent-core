from __future__ import annotations

import json
from threading import Event

import pytest

from agent_core import AcceptancePolicy, AcceptanceResult, LLMBudget, RunContext, RunOptions
from agent_core.conversation import MemoryUpdate
from agent_core.llm.base import LLMCompletionResult
from agent_core.llm_budget import remaining_provider_seconds
from agent_core.memory.facts import retrieve, turn_metadata
from agent_core.memory.thread_state import create_conversation_turn_block
from docs.performance_agentique.memoire import Scripted, build, journal, settings_for, turn
from tests.test_investigation_modes import ScriptedProvider
from tests.test_model_led_runtime import FixtureProvider, build_conversation, call_register


def records(actor):
    text = next((msg for msg in actor.actor[-1][1] if "Current records take precedence" in msg), "")
    return {row["key"]: row for line in text.splitlines() if line.startswith("{") for row in [json.loads(line)]}


@pytest.mark.parametrize("backend", ["native", "langgraph"])
@pytest.mark.parametrize("verdict", ["accepted", "rejected", "inconclusive"])
def test_verdict_controls_replay_and_recovery(tmp_path, backend, verdict):
    actor = Scripted()
    actor.answer = "LILAC-49"
    actor.note = "LILAC-49 assigned"
    agent, store = build(
        tmp_path, settings_for(tmp_path, 2000, agent_kernel_backend=backend), actor,
        lambda _: AcceptanceResult(verdict, memory_updates=(MemoryUpdate("room", "LILAC-49"),)),
    )
    result = turn(agent, 1, "Which room?", memory_action="synthesize")
    state = store.load("project", namespace_id="demo")
    status = state["context_blocks"][0]["metadata"]["validation"]
    assert status["candidate_id"] == result.metadata["candidate_id"]
    assert status["verdict"] == verdict and status["policy_version"] == "fixture-v1"
    assert result.verified == (verdict == "accepted")
    if result.verified:
        payload = actor.memory[0][1]
        assert payload["validation"] == status
        assert json.dumps(payload).count("LILAC-49") == 1
    else:
        assert not actor.memory
        assert "LILAC-49" not in json.dumps(state["memory"])
    # Simulate the durable raw commit without a derived journal.
    state["memory"] = {}
    store.save("project", state, namespace_id="demo")
    actor.answer = "Acknowledged"
    turn(agent, 2, "OK")
    assert ("LILAC-49" in str(actor.actor[-1])) == result.verified
    assert ("room" in records(actor)) == result.verified
    recovered = journal(store)
    assert recovered["exchanges"][0]["domain_extensions"]["validation"] == status
    assert recovered["turns"][0]["origin"] == "recovery"
    if result.verified:
        assert records(actor)["room"]["source"] == "verified"


def test_investigation_rejection_is_withheld(tmp_path):
    actor = ScriptedProvider(
        chat=[LLMCompletionResult(content="Draft")], finals=[LLMCompletionResult(content="LILAC-49")],
    )
    agent, store = build(tmp_path, settings_for(tmp_path, 2000), actor, lambda _: AcceptanceResult("rejected"))
    result = agent.execute_turn(
        thread_id="project", user_input="Which room?", context=RunContext(namespace_id="demo", run_id="review"),
        options=RunOptions.investigate(require_initial_plan=False, max_iterations=1),
    )
    assert result.raw_content == "LILAC-49" and not result.verified
    assert journal(store)["exchanges"][-1]["domain_extensions"]["validation"]["verdict"] == "rejected"
    assert "LILAC-49" not in json.dumps(journal(store))


def test_tool_evidence_revision_is_traceable(tmp_path):
    actor = FixtureProvider(call_register(), LLMCompletionResult(content="42"))
    agent, engine, _ = build_conversation(
        tmp_path, "native", actor, AcceptancePolicy(lambda candidate: AcceptanceResult("accepted"), version="v1"),
    )
    result = turn(agent, 1, "Get value")
    assert result.verified
    state = engine.session_manager.repo.load("project", namespace_id="demo")
    status = state["context_blocks"][-1]["metadata"]["validation"]
    assert status["evidence_revisions"] == {status["evidence_ids"][0]: "fixture-v1"}


def test_model_judgement_cannot_assert_facts(tmp_path):
    actor = Scripted()
    agent, _ = build(tmp_path, settings_for(tmp_path, 512), actor)
    agent.orchestrator.acceptance = AcceptancePolicy(
        lambda c: AcceptanceResult("accepted", memory_updates=(MemoryUpdate("room", "BAD"),)),
        strength="model",
    )
    assert not turn(agent, 1, "Find the room").verified
    turn(agent, 2, "Confirm room")
    assert records(actor) == {}


def test_adaptive_updates_survive_conflict_outage_and_revocation(tmp_path):
    actor = Scripted()
    agent, store = build(tmp_path, settings_for(tmp_path, 128), actor)
    first = turn(agent, 1, "Record size", memory_updates=[MemoryUpdate("size", "24")])
    assert first.metadata["memory"]["reason"] == "structured_update"
    assert len(first.llm_calls) == 1 and not actor.memory
    conflict = turn(agent, 2, "Another size", memory_updates=[MemoryUpdate("size", "28")])
    assert records(actor)["size"]["state"] == "conflict"
    assert conflict.metadata["memory"]["mode"] == "model"
    turn(agent, 3, "Replace", memory_updates=[MemoryUpdate("size", "32", "correct")])
    actor.fail = True
    failed = turn(agent, 4, "Change topic")
    assert failed.metadata["memory"]["degraded"]
    ack = turn(agent, 5, "Merci !")
    assert not ack.metadata["memory"]["degraded"] and len(ack.llm_calls) == 1
    assert records(actor)["size"]["value"] == "32" and records(actor)["size"]["replaces_turn"] == 1
    turn(agent, 6, "Withdraw size", memory_updates=[MemoryUpdate("size", action="revoke")])
    turn(agent, 7, "OK")
    assert records(actor)["size"]["state"] == "revoked" and "value" not in records(actor)["size"]
    assert len(journal(store)["turns"]) == 7


def test_retrieval_scope_revision_thread_and_namespace(tmp_path):
    actor = Scripted()
    agent, _ = build(tmp_path, settings_for(tmp_path, 2000, memory_retrieval_limit=2), actor)
    updates = (
        MemoryUpdate("identifier", "BERYL-391", kind="constraint"),
        MemoryUpdate("catering", "reserve lunch", kind="task", pinned=False),
        MemoryUpdate("other", "hidden", pinned=False),
    )
    for i, (namespace, thread, revision) in enumerate((
        ("alpha", "a", "v1"), ("alpha", "a", "v1"), ("beta", "a", "v1"),
        ("alpha", "b", "v1"), ("alpha", "a", "v2"),
    )):
        result = agent.execute_turn(
            thread_id=thread, user_input="BERYL-391" if i == 0 else "lunch",
            context=RunContext(namespace_id=namespace, run_id=f"run-{i}", application_context={"environment_revision": revision}),
            options=RunOptions.direct(memory_updates=updates if i == 0 else (), memory_action="local"),
        )
        assert result.ok
        if i == 1:
            assert set(records(actor)) == {"identifier", "catering"}
        elif i > 1:
            assert not records(actor)
            assert "BERYL-391" not in str(actor.actor[-1])


def test_corrections_over_100_turns_and_bounded_selection():
    blocks = []
    for i in range(100):
        block = create_conversation_turn_block(
            turn_index=i, user_message={"role": "user", "content": "Note"},
            assistant_message={"role": "assistant", "content": "OK"},
        )
        update = MemoryUpdate(f"item-{i}", "filler", pinned=False)
        if i < 2:
            update = MemoryUpdate("people", "24" if i == 0 else "32", "set" if i == 0 else "correct")
        block.metadata.update(turn_metadata(
            {}, run_id=str(i), scope="team", revision="v1", policy=None, updates=(update,),
        ))
        blocks.append(block)
        if i + 1 in (5, 25, 100):
            options = dict(query="people", revision="v1", policy=None, pending=(), limit=1, max_chars=500)
            text = retrieve(blocks, scope="team", **options)[0].content["text"]
            assert '"value":"32"' in text and '"value":"24"' not in text and len(text) <= 500
            assert not retrieve(blocks, scope="other", **options)
            assert not retrieve(blocks, scope="team", **{**options, "max_chars": 50})


class Delayed(Scripted):
    def __init__(self):
        super().__init__()
        self.started = Event()
        self.release = Event()
        self.note = "Refined note"

    def complete_text(self, *, messages, options=None, **kwargs):
        self.model = kwargs["model"]
        self.limit = options.max_output_tokens
        self.time_left = remaining_provider_seconds()
        self.started.set()
        assert self.release.wait(10)
        return super().complete_text(messages=messages, options=options)


@pytest.mark.parametrize("interleave", [False, True])
def test_deferred_memory_generation_and_budget(tmp_path, interleave):
    actor, worker = Scripted(), Delayed()
    agent, store = build(tmp_path, settings_for(
        tmp_path, 512, memory_async=True, memory_model="dedicated", memory_max_output_tokens=123,
        memory_timeout_seconds=8,
    ), actor, memory_provider=worker)
    engine = agent.orchestrator
    try:
        first = turn(agent, 1, "Draft a plan", llm_budget=LLMBudget(max_calls=2))
        assert first.metadata["memory"]["mode"] == "deferred" and len(first.llm_calls) == 1
        assert worker.started.wait(4)
        assert journal(store)["session_view"]["origin"] == "runtime"
        assert worker.model == "dedicated" and worker.limit == 123 and 0 < worker.time_left <= 8
        with pytest.raises(TimeoutError):
            engine.wait_for_memory(0)
        if interleave:
            turn(agent, 2, "Correct size", memory_updates=[MemoryUpdate("size", "32", "correct")])
        worker.release.set()
        report, = engine.wait_for_memory(10)
        assert report["status"] == ("stale" if interleave else "applied")
        assert report["job_id"] == first.metadata["memory"]["job_id"]
        assert report["combined_budget_usage"]["calls_started"] == 2 and len(report["llm_calls"]) == 1
        view = journal(store)["session_view"]
        assert ("Refined note" in view["content"]) != interleave
        assert len(first.llm_calls) == 1
        turn(agent, 3, "OK")
        if interleave:
            assert records(actor)["size"]["value"] == "32"
        else:
            assert "Refined note" in str(actor.actor[-1])
    finally:
        worker.release.set()
        engine.close()


def test_local_input_cap_and_timeout_keep_verified_result(tmp_path):
    class SlowProvider(Scripted):
        def complete_text(self, **kwargs):
            Event().wait(0.08)
            return super().complete_text(**kwargs)

    actor = SlowProvider()
    agent, store = build(tmp_path, settings_for(tmp_path, 512, memory_max_input_tokens=20),
                         actor, lambda _: AcceptanceResult("accepted"))
    first = turn(agent, 1, "Think")
    assert first.verified and first.metadata["memory"]["degraded"] and not actor.memory
    agent.orchestrator.settings.memory_max_input_tokens = 24000
    agent.orchestrator.settings.memory_timeout_seconds = 0.03
    second = turn(agent, 2, "Think again")
    assert second.verified and second.metadata["memory"]["degraded"]
    assert second.metadata["memory"]["reason"] == "LLMBudgetExceededError"
    assert journal(store)["turns"][-1]["origin"] == "fallback"


def test_deferred_does_not_bypass_parent_budget(tmp_path):
    actor = Scripted()
    agent, store = build(tmp_path, settings_for(tmp_path, 512, memory_async=True), actor)
    try:
        turn(agent, 1, "Think", llm_budget=LLMBudget(max_calls=1))
        report, = agent.orchestrator.wait_for_memory(10)
        assert report["status"] == "failed" and report["combined_budget_usage"]["calls_rejected"] == 1
        assert not report["llm_calls"] and not actor.memory
        assert journal(store)["session_view"]["origin"] == "runtime"
    finally:
        agent.orchestrator.close()


@pytest.mark.parametrize("changes", [
    [{"key": "size", "value": ""}], [{"key": "size", "action": "revoke", "value": "32"}],
    [MemoryUpdate("size", "1"), MemoryUpdate("size", "2")], [{"key": "size", "action": "unknown"}],
])
def test_invalid_memory_updates(changes):
    with pytest.raises(ValueError):
        RunOptions.direct(memory_updates=changes)
