from dataclasses import replace

import pytest

from agent_core import AcceptancePolicy, AcceptanceResult, LLMBudget, RunContext, RunOptions, StructuredTaskSpec
from agent_core.llm.base import LLMCompletionResult, LLMTokenUsage, LLMToolCall, publish_llm_completion
from agent_core.llm.errors import LLMProviderError
from agent_core.llm_budget import provider_request_attempt
from tests.test_model_led_runtime import FixtureProvider, Register, build_conversation, build_service, call_register

IDS = dict(namespace_id="demo", run_id="accounting")
CONTEXT = RunContext(**IDS)
SPEC = StructuredTaskSpec(
    task_id="register", objective="Read and report.", system_prompt="", allowed_tools=[Register.name],
    llm_budget=LLMBudget(max_calls=5),
)


@pytest.mark.parametrize("backend", ["native", "langgraph"])
@pytest.mark.parametrize("publish", [False, True])
def test_exactly_once_even_for_unpublished_memory_calls(tmp_path, backend, publish):
    class TypedProvider(FixtureProvider):
        def complete_with_tools(self, **kwargs):
            result = super().complete_with_tools(**kwargs)
            result.usage = LLMTokenUsage(10, 2, 12)
            return publish_llm_completion(result) if publish else result

        def complete_text(self, **kwargs):
            result = LLMCompletionResult(content=super().complete_text(**kwargs), usage=LLMTokenUsage(7, 3, 10))
            if publish:
                publish_llm_completion(result)
                return result.content
            return result

    provider = TypedProvider(call_register(), LLMCompletionResult(content="42"))
    policy = AcceptancePolicy(
        lambda c: AcceptanceResult("accepted" if c.has_observation(Register.name, content=c.content) else "rejected"),
        required_tools=(Register.name,), version="v1",
    )
    agent, orchestrator, _ = build_conversation(tmp_path, backend, provider, policy)
    request = dict(thread_id="thread", context=CONTEXT, user_input=SPEC.objective)
    options = RunOptions.direct(llm_budget=LLMBudget(max_calls=5))
    result = agent.execute_turn(**request, options=options)
    assert result.verified
    assert agent.execute_turn(**request, options=options).to_dict() == result.to_dict()
    events = orchestrator.journal.read(**IDS, kind="model.completed")
    assert len(result.llm_calls) == len(events) == 3
    assert [c.purpose for c in result.llm_calls] == [e.payload["purpose"] for e in events]
    assert [c.journal_call_id for c in result.llm_calls] == [e.correlation_id for e in events]
    assert result.to_dict()["usage"]["total_tokens"] == sum(e.payload["usage"]["total_tokens"] for e in events) == 34
    assert result.metadata["llm_budget_usage"]["reported_output_tokens"] == 7
    with pytest.raises(ValueError, match="different run options"):
        agent.execute_turn(**request, options=RunOptions.investigate())
    changed, _, _ = build_conversation(tmp_path, backend, provider, replace(policy, version="v2"))
    with pytest.raises(ValueError, match="acceptance policy"):
        changed.execute_turn(**request, options=options)


@pytest.mark.parametrize("unexpected", [False, True])
def test_failure_retains_calls_without_claiming_exact_usage(tmp_path, unexpected):
    class BrokenProvider:
        def complete_with_tools(self, **kwargs):
            if unexpected:
                raise RuntimeError("unavailable")
            raise LLMProviderError(kind="request_error", user_message="unavailable")

    service, _ = build_service(tmp_path, "native", BrokenProvider())
    result = service.execute(spec=SPEC, context=CONTEXT)
    assert not result.verified and result.status == "failed"
    assert len(service.journal.read(**IDS, kind="model.failed")) == 1
    loaded = service.execute(spec=SPEC, context=CONTEXT)
    assert loaded.to_dict()["usage"]["call_count"] == 1
    assert loaded.to_dict()["usage"]["total_tokens"] is None
    assert loaded.llm_calls[0].usage is None
    assert loaded.llm_calls[0].failed
    assert loaded.llm_calls[0].journal_call_id == service.journal.read(**IDS, kind="model.failed")[0].correlation_id


def test_rejected_before_provider_does_not_count_an_invocation(tmp_path):
    provider = FixtureProvider()
    service, _ = build_service(tmp_path, "native", provider)
    result = service.execute(spec=replace(SPEC, llm_budget=LLMBudget(max_calls=0)), context=CONTEXT)
    assert result.llm_calls == provider.requests == []
    assert result.metadata["llm_budget_usage"]["calls_rejected"] == 1
    assert not result.verified


def test_physical_retry_makes_summary_incomplete(tmp_path):
    class RetryingProvider:
        def complete_with_tools(self, **kwargs):
            try:
                with provider_request_attempt(provider="fake", model="fixture"):
                    raise TimeoutError
            except TimeoutError:
                with provider_request_attempt(provider="fake", model="fixture"):
                    return LLMCompletionResult(content="42", usage=LLMTokenUsage(10, 2, 12))

    service, _ = build_service(tmp_path, "native", RetryingProvider())
    result = service.execute(spec=SPEC, context=CONTEXT)
    budget = result.metadata["llm_budget_usage"]
    summary = result.to_dict()["usage"]
    assert summary["call_count"] == 1
    assert budget["provider_requests_started"] == result.llm_calls[0].provider_attempts == 2
    assert budget["provider_requests_failed"] == budget["calls_with_retries"] == 1
    assert not budget["provider_token_usage_complete"] and not summary["token_usage_complete"]
    assert summary["reported_input_tokens"] == 10 and summary["total_tokens"] is None


@pytest.mark.parametrize("invalid", [False, True])
def test_unsuccessful_or_invented_evidence_never_certifies(tmp_path, invalid):
    call = call_register()
    if invalid:
        call.tool_calls = [LLMToolCall("invalid", Register.name, '{"unknown":1}')]
    seen = []

    def validate(candidate):
        seen.append(candidate)
        return AcceptanceResult("accepted", evidence_ids=("missing",))

    service, _ = build_service(
        tmp_path, "native", FixtureProvider(call, LLMCompletionResult(content="42")),
        AcceptancePolicy(validate, max_repairs=0),
    )
    result = service.execute(spec=SPEC, context=CONTEXT)
    assert not result.verified and result.outcome == "inconclusive"
    assert len(seen[0].observations) == 1
    assert bool(seen[0].evidence_ids) is not invalid
    assert seen[0].has_observation(Register.name, content="42") is not invalid


def test_recovery_with_unknown_response_never_claims_an_exact_total(tmp_path):
    class Interrupted:
        def complete_with_tools(self, **kwargs):
            raise SystemExit("lost after reservation")

    service, _ = build_service(tmp_path, "native", Interrupted())
    with pytest.raises(SystemExit):
        service.execute(spec=SPEC, context=CONTEXT)
    provider = FixtureProvider(LLMCompletionResult(content="42", usage=LLMTokenUsage(10, 2, 12)))
    restarted, _ = build_service(tmp_path, "native", provider)
    result = restarted.resume(spec=SPEC, context=CONTEXT, run_id=IDS["run_id"])
    assert result.ok and result.metadata["llm_budget_usage"]["calls_started"] == 2
    assert not result.metadata["llm_budget_usage"]["token_usage_complete"]
    assert result.to_dict()["usage"]["total_tokens"] is None
    assert result.to_dict()["usage"]["reported_input_tokens"] == 10


def test_raw_conversation_turn_verification_is_bound_to_content(tmp_path):
    policy = AcceptancePolicy(lambda c: AcceptanceResult("accepted" if c.content == "42" else "rejected"))
    _, orchestrator, _ = build_conversation(tmp_path, "native", FixtureProvider(LLMCompletionResult(content="42")), policy)
    result = orchestrator.run_turn_result(thread_id="thread", context=CONTEXT, user_input=SPEC.objective)
    assert result.verified
    result.content = "wrong"
    assert not result.verified


def test_provider_declared_retries_without_transport_hooks_are_incomplete(tmp_path):
    provider = FixtureProvider(LLMCompletionResult(content="42", usage=LLMTokenUsage(10, 2, 12), provider_attempts=2))
    service, _ = build_service(tmp_path, "native", provider)
    result = service.execute(spec=SPEC, context=CONTEXT)
    usage = result.metadata["llm_budget_usage"]
    assert usage["calls_with_retries"] == 1
    assert not usage["token_usage_complete"] and not usage["provider_request_accounting_complete"]
    assert result.to_dict()["usage"]["total_tokens"] is None
