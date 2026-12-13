from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_core import (
    AcceptancePolicy,
    AcceptanceResult,
    AgentRunResult,
    AgentRunService,
    Candidate,
    CoreSettings,
    JsonFileRunStore,
    LLMBudget,
    RunContext,
    RunOptions,
    StructuredOutputContract,
    StructuredTaskSpec,
)
from agent_core.conversation import ConversationAgent
from agent_core.llm.base import LLMCompletionResult, LLMMessage, LLMToolCall
from agent_core.llm.errors import LLMProviderError
from agent_core.observability import replay_execution
from agent_core.orchestrator import AgentOrchestrator
from agent_core.session_manager import SessionManager
from agent_core.session_repo import SessionRepository
from agent_core.spi import PolicyEngine, ToolRegistry, ToolResult, build_tool_definition

OBJECTIVE = "Verify the value in the local synthetic register."


class FixtureProvider:
    def __init__(self, *responses: LLMCompletionResult | LLMProviderError) -> None:
        self.responses = list(responses)
        self.requests: list[list[LLMMessage]] = []
        self.call_options = []

    def complete_with_tools(self, *, messages, tools, model, temperature, options=None):
        self.requests.append(list(messages))
        self.call_options.append(options)
        outcome = self.responses.pop(0)
        if isinstance(outcome, LLMProviderError):
            raise outcome
        return outcome

    def complete_text(self, *, messages, model, temperature, options=None):
        return '{"turn_summary":"Observed","next_handoff":"Return to the register if needed."}'


class Register:
    name = "read_register"
    description = "Read the synthetic register"

    def __init__(self) -> None:
        self.calls = 0

    def schema(self):
        return build_tool_definition(
            name=self.name, description=self.description,
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        )

    def execute(self, arguments, context):
        self.calls += 1
        return ToolResult(ok=True, content="42", metadata={"environment_revision": "fixture-v1"})


def call_register() -> LLMCompletionResult:
    return LLMCompletionResult(content="", tool_calls=[LLMToolCall(id="local-0", name=Register.name, arguments_json="{}")])


def resources(path: Path, backend: str):
    settings = CoreSettings(
        session_file=path / "session.json", artifacts_directory=path / "artifacts", agent_kernel_backend=backend,
    )
    register = Register()
    tools = ToolRegistry()
    tools.register(register)
    return settings, register, tools


def build_service(
    path: Path, backend: str, provider: FixtureProvider, validator: AcceptancePolicy | None = None,
):
    settings, register, tools = resources(path, backend)
    service = AgentRunService(
        settings=settings, provider=provider, tool_registry=tools, policy_engine=PolicyEngine(),
        run_store=JsonFileRunStore(path / "runs"), acceptance=validator,
    )
    return service, register


def build_conversation(
    path: Path, backend: str, provider: FixtureProvider, validator: AcceptancePolicy | None = None,
):
    settings, register, tools = resources(path, backend)
    orchestrator = AgentOrchestrator(
        settings=settings, provider=provider, registry=tools, policy_engine=PolicyEngine(),
        session_manager=SessionManager(SessionRepository(settings.session_file)),
        acceptance=validator,
    )
    return ConversationAgent(orchestrator=orchestrator, run_store=JsonFileRunStore(path / "runs")), orchestrator, register


@pytest.mark.parametrize("backend", ["native", "langgraph"])
@pytest.mark.parametrize("entrypoint", ["conversation", "headless"])
def test_same_candidate_repair_and_evidence_semantics(tmp_path, backend, entrypoint):
    inspected: list[Candidate] = []
    provider = FixtureProvider(LLMCompletionResult(content="9000"), call_register(), LLMCompletionResult(content="42"))

    def validate(candidate: Candidate) -> AcceptanceResult:
        inspected.append(candidate)
        if candidate.content != "42" or not candidate.evidence_ids:
            return AcceptanceResult("rejected", ("Read the register and use its value.",))
        return AcceptanceResult("accepted", evidence_ids=candidate.evidence_ids)

    context = RunContext(namespace_id="audit", run_id="repaired")
    if entrypoint == "conversation":
        conversation, orchestrator, register = build_conversation(tmp_path, backend, provider, AcceptancePolicy(validate))
        result = conversation.execute_turn(thread_id="different-thread", context=context, user_input=OBJECTIVE)
        journal = orchestrator.journal
    else:
        service, register = build_service(tmp_path, backend, provider, AcceptancePolicy(validate))
        result = service.execute(
            spec=StructuredTaskSpec(
                task_id="register", objective=OBJECTIVE, system_prompt="", allowed_tools=[Register.name],
            ),
            context=context,
        )
        journal = service.journal
    assert result.verified
    assert result.outcome == "verified_success"
    assert result.termination_reason == "acceptance_satisfied"
    assert [item.content for item in inspected] == ["9000", "42"]
    assert len({item.candidate_id for item in inspected}) == 2
    assert register.calls == 1
    assert all(item.objective == OBJECTIVE for item in inspected)
    assert any(message.semantic_role == "objective" and OBJECTIVE in message.content for message in provider.requests[1])
    assert any("Read the register and use its value." in message.content for message in provider.requests[1])
    replay = replay_execution(journal, namespace_id="audit", run_id="repaired")
    assert replay.outcome == "verified_success"
    assert len(replay.evidence) == 1
    observation = next(iter(replay.evidence.values()))
    assert observation["environment_revision"] == "fixture-v1"
    assert observation["scope_fingerprint"]
    assert len(replay.candidates) == 2
    assert len(replay.tools) == 1
    assert replay.issues == []
    assert register.calls == 1
    restored = AgentRunResult.from_dict(result.to_dict())
    assert restored and restored.verified
    restored.raw_content = "tampered"
    assert not restored.verified


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (None, "unverified_result"),
        (AcceptancePolicy(lambda _: AcceptanceResult("unavailable")), "unverified_result"),
        (AcceptancePolicy(lambda _: AcceptanceResult("accepted"), strength="model"), "unverified_result"),
        (AcceptancePolicy(lambda _: AcceptanceResult("inconclusive")), "inconclusive"),
        (AcceptancePolicy(lambda _: AcceptanceResult("error")), "inconclusive"),
        (AcceptancePolicy(lambda _: AcceptanceResult("rejected")), "partial_result"),
    ],
)
def test_terminal_candidate_classification_is_distinct_from_acceptance(tmp_path, policy, expected):
    service, _ = build_service(tmp_path, "native", FixtureProvider(LLMCompletionResult(content="draft")), policy)
    result = service.execute(
        spec=StructuredTaskSpec(task_id="bounded", system_prompt="", objective=OBJECTIVE, max_iterations=1),
        context=RunContext(namespace_id="fixture"),
    )
    assert result.status == "completed"
    assert result.outcome == expected
    assert not result.verified
    assert result.raw_content == "draft"
    assert result.ok == (expected == "unverified_result")


def test_schema_repairs_before_semantic_validation(tmp_path):
    inspected: list[Candidate] = []
    provider = FixtureProvider(LLMCompletionResult(content='{"value":"wrong"}'), LLMCompletionResult(content='{"value":42}'))
    service, _ = build_service(
        tmp_path, "native", provider,
        AcceptancePolicy(lambda candidate: (inspected.append(candidate), AcceptanceResult("accepted"))[1]),
    )
    result = service.execute(
        spec=StructuredTaskSpec(
            task_id="schema", objective=OBJECTIVE, system_prompt="",
            output_contract=StructuredOutputContract(
                name="register", schema={"type": "object", "required": ["value"], "properties": {"value": {"type": "integer"}}},
            ),
        ),
        context=RunContext(namespace_id="fixture"),
    )
    assert result.verified and result.output == {"value": 42}
    assert len(inspected) == 1
    assert inspected[0].output == {"value": 42}
    assert any("type at /value" in message.content for message in provider.requests[1])


@pytest.mark.parametrize("backend", ["native", "langgraph"])
def test_direct_zero_allowance_and_provider_failure(tmp_path, backend):
    limited = FixtureProvider(call_register())
    conversation, orchestrator, register = build_conversation(tmp_path / "zero", backend, limited)
    orchestrator.settings.llm_max_output_tokens = 57
    result = conversation.execute_turn(
        thread_id="thread", context=RunContext(namespace_id="fixture"),
        user_input=OBJECTIVE, options=RunOptions.direct(max_tool_calls=0, reasoning_effort="high"),
    )
    assert register.calls == 0
    assert result.outcome == "partial_result"
    assert result.termination_reason == "max_tool_calls"
    assert not result.ok and not result.verified
    assert limited.call_options[0].reasoning_effort == "high"
    assert limited.call_options[0].max_output_tokens == 57

    provider = FixtureProvider(LLMProviderError("request_error", "Provider timed out", stop_reason="timeout"))
    conversation, _, _ = build_conversation(tmp_path / "timeout", backend, provider)
    result = conversation.execute_turn(thread_id="thread", context=RunContext(namespace_id="fixture"), user_input=OBJECTIVE)
    assert result.status == "failed"
    assert result.termination_reason == "provider_timeout"
    assert result.outcome == "failed"
    assert not result.ok and not result.verified


@pytest.mark.parametrize("behavior", ["truncation", "deadline", "budget"])
def test_capacity_stop_never_validates_partial_candidates(tmp_path, behavior):
    called: list[Candidate] = []
    policy = AcceptancePolicy(lambda candidate: (called.append(candidate), AcceptanceResult("accepted"))[1])
    response = call_register() if behavior == "budget" else LLMCompletionResult(
        content="42", stop_reason="output_truncation" if behavior == "truncation" else "natural_completion",
    )
    provider = FixtureProvider(response)
    service, register = build_service(tmp_path, "native", provider, policy)
    kwargs: dict[str, Any] = {}
    if behavior == "deadline":
        kwargs["deadline_seconds"] = 1e-9
    if behavior == "budget":
        kwargs["llm_budget"] = LLMBudget(max_calls=1)
    result = service.execute(
        spec=StructuredTaskSpec(
            task_id="capacity", objective=OBJECTIVE, system_prompt="", allowed_tools=[Register.name], **kwargs,
        ),
        context=RunContext(namespace_id="fixture"),
    )
    assert not called
    assert not result.verified
    assert register.calls == (1 if behavior == "budget" else 0)
    assert result.termination_reason in {"output_truncation", "deadline_exceeded", "budget_exhausted"}


def test_pending_resume_links_namespace_trace_and_retains_redacted_prompt(tmp_path):
    from agent_core.conversation import MemoryUpdate

    class PendingRegister(Register):
        def execute(self, arguments, context):
            self.calls += 1
            return ToolResult.pending_result("working", pending_id="register-receipt")

    settings, _, registry = resources(tmp_path, "native")
    tool = PendingRegister()
    registry.register(tool)
    provider = FixtureProvider(call_register(), LLMCompletionResult(content="42"))
    orchestrator = AgentOrchestrator(
        settings=settings, provider=provider, registry=registry, policy_engine=PolicyEngine(),
        session_manager=SessionManager(SessionRepository(settings.session_file)),
    )
    context = RunContext(namespace_id="namespace", thread_id="thread", run_id="pending-run")
    started = orchestrator.run_turn_result(
        thread_id="thread", context=context, user_input=OBJECTIVE,
        options=RunOptions.direct(max_tool_calls=1, memory_updates=[MemoryUpdate("format", "integer")]),
    )
    assert started.pending_id == "register-receipt"
    finished = orchestrator.resume_turn(
        pending_id="register-receipt", tool_content="42", thread_id="thread", context=context,
    )
    assert finished.metadata["run_trace_id"] == "pending-run"
    state = orchestrator.session_manager.repo.load("thread", namespace_id="namespace")
    assert state["context_blocks"][-1]["metadata"]["memory_updates"][0]["value"] == "integer"
    trace = orchestrator.session_manager.load_run_trace_for_session("thread", "pending-run", namespace_id="namespace")
    assert trace is not None and trace["status"] == "completed"
    assert all(block["redacted"] and block["content"] is None for block in trace["prompt_snapshot"]["blocks"])
    assert tool.calls == 1
