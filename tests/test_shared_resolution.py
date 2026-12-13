from __future__ import annotations

import json
from dataclasses import replace

import pytest

from agent_core import (
    AcceptancePolicy,
    CoreSettings,
    ExecutionContext,
    LLMBudget,
    MemoryUpdate,
    RunOptions,
)
from agent_core.llm.base import LLMCompletionResult, LLMMessage, LLMToolCall
from agent_core.memory import task
from agent_core.memory.facts import select_records
from agent_core.progress import ActionObservation, record_action_progress, review_evidence, should_reflect
from docs.performance_agentique.audit_resolution import (
    CONTEXT,
    MARKER,
    ORDER,
    RULE,
    SPEC,
    Provider,
    Reader,
    Recorder,
    build,
    memory_case,
    policy_case,
    solve,
    step,
    verify,
)


@pytest.mark.parametrize("backend", ["native", "langgraph"])
@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("case", ["dense", "revoke_dense", "revision"])
def test_obsolete_notes_never_override_current_records(tmp_path, backend, chat, case):
    state = memory_case(tmp_path, backend, chat, case)
    assert not state["during"]["old"]
    assert not state["after"]["old"]
    assert state["after"]["new"] == (case == "dense")
    assert state["after"]["withdrawn"] == (case == "revoke_dense")


@pytest.mark.parametrize("chat", [True, False])
def test_retired_validator_does_not_restore_replaced_input(tmp_path, chat):
    state = policy_case(tmp_path, "native", chat)
    assert state["before"]["new"]
    assert not state["after"]["new"] and not state["after"]["old"]


@pytest.mark.parametrize("mode", ["chat_deep", "task_every_batch"])
@pytest.mark.parametrize("backend", ["native", "langgraph"])
def test_supervisors_receive_indirect_constraint(tmp_path, mode, backend):
    row = solve(tmp_path, backend, mode, 24, "dense_alias")
    assert row["verified"] and row["order_ok"]
    assert row["roles"] == row["with_rule"]
    assert row["calls"] == (8 if mode == "chat_deep" else 11)


@pytest.mark.parametrize("backend", ["native", "langgraph"])
@pytest.mark.parametrize("mode,limit", [("chat_investigate", 6), ("chat_deep", 7)])
def test_verified_draft_survives_no_render_capacity(tmp_path, backend, mode, limit):
    row = solve(tmp_path, backend, mode, limit)
    assert row["verified"] and row["returned_answer"]
    assert row["calls"] == limit and "render" not in row["roles"]
    assert row["roles"].get("review", 0) == int(mode == "chat_deep")
    invalid = solve(tmp_path / "rejected", backend, mode, limit, "wrong_always")
    assert not invalid["verified"] and invalid["calls"] <= limit


@pytest.mark.parametrize("backend", ["native", "langgraph"])
def test_final_decision_still_reviews_draft_and_validates_actual_answer(tmp_path, backend):
    class BadRender(Provider):
        def complete_with_tools(self, **kwargs):
            result = super().complete_with_tools(**kwargs)
            if self.calls[-1]["role"] == "render":
                return LLMCompletionResult("5|1")
            return result

    provider = BadRender("early_final")
    engine = build(tmp_path, backend, True, provider, AcceptancePolicy(verify, version="v1"), Reader())
    result = engine.execute_turn(
        thread_id="project", context=CONTEXT, user_input=ORDER, run_id="work",
        options=RunOptions.deep_investigate(
            investigation_reflection="every_batch", memory_action="local", memory_updates=(RULE,),
            llm_budget=LLMBudget(max_calls=20),
        ),
    )
    assert result.verified and result.raw_content == "5|2"
    assert result.metadata["final_response_origin"] == "draft"
    assert all(c["marker"] for c in provider.calls)
    assert [c["role"] for c in provider.calls][-4:] == ["decide", "actor", "review", "render"]


def test_review_binds_observation_to_current_read_only():
    messages = [
        LLMMessage("assistant", "", tool_calls=[LLMToolCall("old", "lookup", '{"key":"old"}')]),
        LLMMessage("tool", "old", tool_call_id="old"),
        LLMMessage("user", "compare", semantic_role="objective"),
        LLMMessage("tool", "legacy", semantic_role="history"),
        LLMMessage("assistant", "", tool_calls=[LLMToolCall("a", "lookup", '{"key":"new"}')]),
        LLMMessage("tool", "quote", tool_call_id="a"),
    ]
    assert review_evidence(messages) == [
        {"tool_call_id": "a", "tool": "lookup", "arguments_json": '{"key":"new"}', "content_excerpt": "quote"},
    ]


@pytest.mark.parametrize("backend", ["native", "langgraph"])
@pytest.mark.parametrize("variant", ["normal", "wrong_always"])
def test_repeated_critique_stops_at_independent_verification(tmp_path, backend, variant):
    class RejectReview(Provider):
        def complete_with_tools(self, **kwargs):
            result = super().complete_with_tools(**kwargs)
            if self.calls[-1]["role"] == "review":
                return LLMCompletionResult('{"approved": false, "missing_evidence":["check again"]}')
            return result

    provider = RejectReview(variant)
    engine = build(tmp_path, backend, True, provider, AcceptancePolicy(verify, version="v1", max_repairs=0), Reader())
    result = engine.execute_turn(
        thread_id="project", context=CONTEXT, user_input=ORDER, run_id="work",
        options=RunOptions.deep_investigate(
            memory_action="local", memory_updates=(RULE,), llm_budget=LLMBudget(max_calls=18),
        ),
    )
    assert result.verified == (variant == "normal")
    assert result.metadata["stop_reason"] == "final_critique_rejected"
    assert [c["role"] for c in provider.calls].count("review") == 2
    assert len(provider.calls) == 9


def test_progress_distinguishes_new_evidence_from_new_arguments():
    context = ExecutionContext.from_run_context(context=CONTEXT.with_run_id("r"), settings=CoreSettings())
    metadata = {}
    repeats = 0

    def observe(arg, digest, status="ok"):
        nonlocal repeats
        repeats = record_action_progress(
            metadata=metadata, context=context, repeated_batches=repeats, threshold=2,
            observations=[ActionObservation("read", {"key": arg}, status, digest)],
        )
        return should_reflect("adaptive", metadata, 2)

    assert not observe(1, "one")
    assert not observe(1, "two")
    assert not observe(1, "three")
    assert not should_reflect("on_stagnation", metadata, 2)
    assert not observe(2, "three")
    assert observe(3, "three")
    assert not should_reflect("on_stagnation", metadata, 2)
    assert not observe(4, "four")
    assert observe(5, None, "tool_error")
    assert not should_reflect("disabled", metadata, 2)


@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("backend", ["native", "langgraph"])
def test_constraint_overflow_stops_before_dispatch(tmp_path, chat, backend):
    actor = Recorder()
    service = build(tmp_path, backend, chat, actor, None, overrides={"memory_retrieval_limit": 1})
    changes = (RULE, MemoryUpdate("capacity", "17", kind="constraint", pinned=False))
    if chat:
        result = service.execute_turn(
            thread_id="project", context=CONTEXT, user_input=ORDER, run_id="overflow",
            options=RunOptions.deep_investigate(memory_updates=changes),
        )
    else:
        result = service.execute(spec=replace(SPEC, memory_updates=changes, investigation=True), context=CONTEXT)
    assert result.status == "failed"
    assert "Active constraints exceed" in result.error.detail
    assert not actor.prompts


def test_index_handles_compound_keys_case_and_exact_boundaries():
    facts = {k: {"key": k, "value": "v", "kind": "fact", "turn": i, "pinned": True, "state": "active"}
             for i, k in enumerate(("a.b", "a-b", "a_b", "ab"))}
    for key in facts:
        text = select_records(facts, query=f"xa.b1 xab2 ({key.upper()})", limit=1, max_chars=500)
        assert json.loads(text.splitlines()[1])["key"] == key


def test_structured_projection_cached_locally_and_not_persisted(tmp_path, monkeypatch):
    queries = []
    original = task.select_records

    def capture(*args, **kwargs):
        queries.append(kwargs["query"])
        return original(*args, **kwargs)

    monkeypatch.setattr(task, "select_records", capture)
    assert solve(tmp_path, "native", "task_every_batch", 24)["verified"]
    assert len(queries) == 1
    saved = next(tmp_path.rglob("state.json")).read_text(encoding="utf-8")
    assert "_projection" not in saved and MARKER in saved


def test_fact_pages_shared_between_branches_after_restart(tmp_path):
    engine = build(tmp_path, "native", False, Recorder(), None)
    changes = tuple(MemoryUpdate(f"item{i}", f"value{i}") for i in range(32))
    step(engine, False, 1, "Store facts", changes, "local")
    step(engine, False, 2, "Change a fact", (MemoryUpdate("item0", "new", "correct"),), "local")
    engine.close()
    restarted = build(tmp_path, "native", False, Recorder(), None)
    restarted.continue_run(source_run_id="1", run_id="other", context=CONTEXT, instruction="Use original", spec=SPEC)
    for run_id, expected in (("1", "value0"), ("2", "new"), ("other", "value0")):
        saved = restarted.get(namespace_id="demo", run_id=run_id)
        facts = saved.checkpoint.payload["task_memory"]["facts"]
        assert facts["item0"]["value"] == expected and len(facts) == 32
    assert len(list(tmp_path.rglob("facts/*.json"))) == 3
