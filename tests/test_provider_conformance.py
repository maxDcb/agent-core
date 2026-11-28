from __future__ import annotations

import time
from types import SimpleNamespace

import httpx
import pytest
from anthropic import APIConnectionError as AnthropicConnectionError
from anthropic import APITimeoutError as AnthropicTimeoutError
from anthropic import BadRequestError as AnthropicBadRequestError
from langchain_core.messages import AIMessage
from openai import APIConnectionError, APITimeoutError, BadRequestError

from agent_core.context_planner import LLMContextOverflowError, LLMContextPlanner, LLMContextPolicy, llm_context_scope
from agent_core.context_projection import LLMContextRequest, context_requests_fit
from agent_core.execution_journal import SqliteExecutionJournal, execution_journal_scope
from agent_core.llm.azure_openai_provider import AzureOpenAIProvider
from agent_core.llm.base import LLMCallOptions, LLMCompletionResult, LLMMessage
from agent_core.llm.errors import LLMProviderError
from agent_core.llm.langchain_azure_openai_provider import LangChainAzureOpenAIProvider
from agent_core.llm.openai_provider import OpenAIProvider
from agent_core.llm.provider_contracts import (
    ProviderCapabilities,
    ProviderContinuation,
    get_provider_capabilities,
)
from agent_core.llm_budget import (
    LLMBudget,
    LLMBudgetController,
    LLMBudgetExceededError,
    LLMBudgetUsage,
    llm_budget_scope,
    model_continuation_scope,
    provider_deadline_scope,
    run_budgeted_llm_call,
)
from tests.test_azure_anthropic_provider import ScriptedMessages, _provider_with_scripted_messages
from tests.test_azure_provider_contract import ScriptedLangChainModel, ScriptedNativeCompletions

BACKENDS = ("openai", "azure-openai", "langchain", "anthropic")
MESSAGES = [LLMMessage(role="user", content="Return an answer for this offline fixture.")]


def _response(backend, reason, *, refused=False):
    if backend == "anthropic":
        return SimpleNamespace(
            stop_reason=reason,
            content=[SimpleNamespace(type="text", text="fixture")],
            usage=SimpleNamespace(input_tokens=4, output_tokens=1, cache_read_input_tokens=3),
        )
    if backend == "langchain":
        return AIMessage(
            content="fixture",
            response_metadata={"finish_reason": reason},
            additional_kwargs={"refusal": "fixture refusal"} if refused else {},
            usage_metadata={"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
        )
    return SimpleNamespace(
        choices=[SimpleNamespace(
            finish_reason=reason,
            message=SimpleNamespace(content="fixture", refusal="fixture refusal" if refused else None),
        )],
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=1),
    )


def _scripted_provider(backend, *steps):
    if backend == "anthropic":
        scripted = ScriptedMessages(*steps)
        return _provider_with_scripted_messages(scripted), "claude-fixture", scripted.requests
    model = "gpt-4o"
    if backend == "langchain":
        scripted = ScriptedLangChainModel(list(steps))
        provider = LangChainAzureOpenAIProvider(azure_endpoint="https://example.invalid", api_key="fixture")
        provider._chat_models[model] = scripted
        return provider, model, scripted.requests
    scripted = ScriptedNativeCompletions(list(steps))
    if backend == "openai":
        provider = OpenAIProvider(api_key="fixture")
    else:
        provider = AzureOpenAIProvider(azure_endpoint="https://example.invalid", api_key="fixture")
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=scripted))
    return provider, model, scripted.requests


def _budgeted_text(provider, model, *, options=None):
    return run_budgeted_llm_call(
        messages=MESSAGES,
        purpose="fixture_synthesis",
        category="supervisor",
        provider=provider,
        model=model,
        options=options,
        invoke=lambda messages, opts: provider.complete_text(
            messages=messages, model=model, temperature=0.0, options=opts,
        ),
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("openai_reason", "anthropic_reason", "normalized"),
    [
        ("stop", "end_turn", "natural_completion"),
        ("length", "max_tokens", "output_truncation"),
        ("tool_calls", "tool_use", "tool_request"),
        ("content_filter", "refusal", "refusal"),
        ("new-reason", "new-reason", "unknown"),
    ],
)
def test_builtin_provider_stop_reasons(backend, openai_reason, anthropic_reason, normalized):
    raw = anthropic_reason if backend == "anthropic" else openai_reason
    provider, model, _ = _scripted_provider(backend, _response(backend, raw))
    result = _budgeted_text(provider, model)
    assert result.stop_reason == normalized
    assert result.provider_stop_reason == raw


@pytest.mark.parametrize("backend", BACKENDS[:-1])
def test_openai_refusal_overrides_a_natural_finish_reason(backend):
    provider, model, _ = _scripted_provider(backend, _response(backend, "stop", refused=True))
    assert _budgeted_text(provider, model).stop_reason == "refusal"


@pytest.mark.parametrize("backend", BACKENDS)
def test_physical_admission_gates_every_builtin_provider_retry(backend, monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_CORE_LLM_RETRY_MAX_ATTEMPTS", "2")
    request = httpx.Request("POST", "https://example.invalid")
    timeout_type = AnthropicTimeoutError if backend == "anthropic" else APITimeoutError
    provider, model, requests = _scripted_provider(backend, timeout_type(request=request))
    budget = LLMBudgetController(LLMBudget(max_calls=1, max_provider_requests=1))
    journal = SqliteExecutionJournal(tmp_path / "run.sqlite")

    with llm_budget_scope(budget), execution_journal_scope(journal, namespace_id="fixture", run_id="run-1"):
        with pytest.raises(LLMBudgetExceededError) as exc:
            _budgeted_text(provider, model)

    assert exc.value.dimension == "provider_requests"
    assert len(requests) == 1
    assert budget.usage.calls_started == budget.usage.calls_failed == 1
    assert budget.usage.calls_by_category == {"supervisor": 1}
    assert budget.usage.provider_requests_started == budget.usage.provider_requests_failed == 1
    assert budget.usage.provider_requests_rejected == 1
    assert budget.usage.provider_requests_completed == 0
    events = journal.read(namespace_id="fixture", run_id="run-1")
    assert [event.kind for event in events] == [
        "model.requested", "context.projected", "model.attempt_started", "model.attempt_failed", "model.failed",
    ]
    assert len({event.correlation_id for event in events}) == 1
    assert LLMBudgetUsage.from_any(budget.usage.to_dict()) == budget.usage


@pytest.mark.parametrize("backend", BACKENDS)
def test_timeout_has_distinct_normalized_outcome(backend, monkeypatch):
    monkeypatch.setenv("AGENT_CORE_LLM_RETRY_MAX_ATTEMPTS", "1")
    request = httpx.Request("POST", "https://example.invalid")
    timeout_type = AnthropicTimeoutError if backend == "anthropic" else APITimeoutError
    provider, model, requests = _scripted_provider(backend, timeout_type(request=request))
    with pytest.raises(LLMProviderError) as exc:
        _budgeted_text(provider, model)
    assert exc.value.kind == "request_error"
    assert exc.value.stop_reason == "timeout"
    assert len(requests) == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_transport_failure_has_distinct_normalized_outcome(backend, monkeypatch):
    monkeypatch.setenv("AGENT_CORE_LLM_RETRY_MAX_ATTEMPTS", "1")
    request = httpx.Request("POST", "https://example.invalid")
    connection_error = AnthropicConnectionError if backend == "anthropic" else APIConnectionError
    provider, model, requests = _scripted_provider(backend, connection_error(request=request))
    with pytest.raises(LLMProviderError) as exc:
        _budgeted_text(provider, model)
    assert exc.value.stop_reason == "transport_failure"
    assert len(requests) == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_context_capacity_rejection_maps_to_context_exhaustion(backend):
    request = httpx.Request("POST", "https://example.invalid")
    if backend == "anthropic":
        error_type = AnthropicBadRequestError
        body = {"error": {"type": "invalid_request_error", "message": "prompt is too long: fixture"}}
    else:
        error_type = BadRequestError
        body = {"error": {"code": "context_length_exceeded"}}
    error = error_type("Context limit", response=httpx.Response(400, request=request), body=body)
    provider, model, requests = _scripted_provider(backend, error)
    with pytest.raises(LLMProviderError) as exc:
        _budgeted_text(provider, model)
    assert exc.value.kind == "context_overflow"
    assert exc.value.stop_reason == "context_exhaustion"
    assert len(requests) == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_deadline_caps_request_and_rejects_expired_dispatch(backend):
    provider, model, requests = _scripted_provider(backend, _response(backend, "stop"))
    with provider_deadline_scope(time.monotonic() + 2):
        _budgeted_text(provider, model)
    assert 0 < requests[0]["timeout"] <= 2

    with provider_deadline_scope(time.monotonic() - 1):
        with pytest.raises(LLMBudgetExceededError) as exc:
            _budgeted_text(provider, model)
    assert exc.value.dimension == "deadline"
    assert len(requests) == 1


def test_retry_accounting_records_parameter_fallback_and_estimated_attempt_usage():
    request = httpx.Request("POST", "https://example.invalid")
    bad_argument = BadRequestError(
        "Unsupported parameter: reasoning_effort",
        response=httpx.Response(400, request=request),
        body={"error": {"code": "unsupported_parameter", "param": "reasoning_effort"}},
    )
    response = _response("openai", "stop")
    response.model = "observed-model-revision"
    provider, _, requests = _scripted_provider("openai", bad_argument, response)
    budget = LLMBudgetController(LLMBudget(max_provider_requests=2))
    with llm_budget_scope(budget):
        result = _budgeted_text(provider, "unknown-model", options=LLMCallOptions(reasoning_effort="high"))
    assert len(requests) == result.provider_attempts == budget.usage.provider_requests_started == 2
    assert budget.usage.provider_requests_failed == budget.usage.provider_requests_completed == 1
    assert budget.usage.accounted_input_tokens > budget.usage.reported_input_tokens == 4
    assert budget.usage.to_dict()["provider_token_usage_complete"] is False
    assert result.request_parameters["requested"]["reasoning_effort"] == "high"
    assert result.request_parameters["reported_model"] == "observed-model-revision"
    assert "reasoning_effort" not in result.request_parameters["effective"]
    assert "reasoning_effort" in result.request_parameters["changed_parameters"]
    assert "messages" not in result.request_parameters["effective"]


def test_zero_physical_limit_prevents_builtin_dispatch():
    provider, model, requests = _scripted_provider("openai")
    budget = LLMBudgetController(LLMBudget(max_provider_requests=0))
    with llm_budget_scope(budget), pytest.raises(LLMBudgetExceededError) as exc:
        _budgeted_text(provider, model)
    assert exc.value.dimension == "provider_requests"
    assert budget.usage.calls_started == budget.usage.provider_requests_started == 0
    assert budget.usage.provider_requests_rejected == 1
    assert requests == []


def test_unknown_provider_can_work_without_a_physical_cap_and_cannot_claim_enforcement():
    calls = []

    def invoke(messages, options):
        calls.append(messages)
        return LLMCompletionResult(content="fixture")

    provider = object()
    assert get_provider_capabilities(provider).physical_request_admission == "unknown"
    observed = LLMBudgetController(LLMBudget())
    enforced = LLMBudgetController(LLMBudget(max_provider_requests=2))
    with llm_budget_scope(observed):
        run_budgeted_llm_call(messages=MESSAGES, purpose="actor", provider=provider, options=None, invoke=invoke)
    assert observed.usage.calls_with_unknown_provider_requests == 1
    assert observed.usage.provider_requests_started == 0
    with llm_budget_scope(enforced):
        with pytest.raises(LLMProviderError, match="Physical request admission"):
            run_budgeted_llm_call(messages=MESSAGES, purpose="actor", provider=provider, options=None, invoke=invoke)
    assert len(calls) == 1


def test_native_continuation_is_opaque_and_model_scoped():
    class ContinuationAdapter:
        def describe_capabilities(self, *, model=None):
            return ProviderCapabilities(native_continuation="supported")

        def accepts_continuation(self, *, model, continuation):
            return continuation.adapter_id == "fixture-adapter"

    state = ProviderContinuation("fixture-adapter", "fixture-model", object())
    provider = ContinuationAdapter()

    def invoke(messages, options):
        assert messages == MESSAGES
        return options.continuation

    for model, expected in (("fixture-model", state), ("changed-model", None)):
        value = run_budgeted_llm_call(
            messages=MESSAGES, purpose="actor", provider=provider, model=model,
            options=LLMCallOptions(continuation=state), invoke=invoke,
        )
        assert value is expected

    seen = []

    def respond(messages, options):
        seen.append(options.continuation if options is not None else None)
        return LLMCompletionResult(content="fixture", continuation=state)

    with model_continuation_scope():
        for model in ("fixture-model", "fixture-model", "changed-model"):
            run_budgeted_llm_call(
                messages=MESSAGES, purpose="actor", provider=provider, model=model, options=None, invoke=respond,
            )
    run_budgeted_llm_call(
        messages=MESSAGES, purpose="actor", provider=provider, model="fixture-model", options=None, invoke=respond,
    )
    assert seen == [None, state, None, None]


def test_context_projection_records_retained_objective_and_omissions_without_content_or_probe_writes(tmp_path):
    journal = SqliteExecutionJournal(tmp_path / "trace.sqlite")
    planner = LLMContextPlanner(LLMContextPolicy(
        max_context_tokens=200, reserved_output_tokens=30, safety_margin_tokens=0,
    ))
    prior_text = "synthetic obsolete text " * 200
    objective = LLMMessage(role="user", content="Keep fixture objective", semantic_role="objective")
    messages = [LLMMessage(role="assistant", content=prior_text, semantic_role="history"), objective]

    def invoke(projected, options):
        assert projected == [objective]
        return LLMCompletionResult(content="fixture")

    with llm_context_scope(planner), execution_journal_scope(journal, namespace_id="fixture", run_id="run-1"):
        assert context_requests_fit(LLMContextRequest(messages=messages, purpose="capacity_probe"))
        assert journal.read(namespace_id="fixture", run_id="run-1") == []
        assert planner.usage.plans_created == 0
        run_budgeted_llm_call(
            messages=messages, purpose="fixture_actor", options=None, invoke=invoke,
        )

    events = journal.read(namespace_id="fixture", run_id="run-1")
    assert [event.kind for event in events] == ["model.requested", "context.projected", "model.completed"]
    event = events[1]
    assert event.correlation_id == events[0].correlation_id
    assert event.payload["objective_retained"] is True
    assert event.payload["objective_semantic_role"] == "objective"
    assert event.payload["selected_message_hashes"] == [event.payload["objective_hash"]]
    assert event.payload["omitted_source_message_hashes"] == [event.payload["source_message_hashes"][0]]
    assert event.payload["source_estimated_input_tokens"] > event.payload["selected_estimated_input_tokens"]
    assert "synthetic obsolete text" not in str(event.payload)
    assert "Keep fixture objective" not in str(event.payload)


def test_context_overflow_is_journaled_before_any_provider_attempt(tmp_path):
    journal = SqliteExecutionJournal(tmp_path / "trace.sqlite")
    planner = LLMContextPlanner(LLMContextPolicy(
        max_context_tokens=120, reserved_output_tokens=20, safety_margin_tokens=0,
    ))
    objective = LLMMessage(role="user", content="mandatory fixture " * 180, semantic_role="objective")

    def must_not_invoke(messages, options):
        pytest.fail("Mandatory context overflow reached the provider.")

    with llm_context_scope(planner), execution_journal_scope(journal, namespace_id="fixture", run_id="run-1"):
        with pytest.raises(LLMContextOverflowError):
            run_budgeted_llm_call(
                messages=[objective], purpose="fixture_actor", options=None, invoke=must_not_invoke,
            )

    events = journal.read(namespace_id="fixture", run_id="run-1")
    assert [event.kind for event in events] == ["model.requested", "context.projected", "model.failed"]
    event = events[1]
    assert event.payload["status"] == "context_exhaustion"
    assert event.payload["planner_summary"]["fits"] is False
    assert event.payload["selected_message_hashes"] is None
    assert event.payload["objective_retained"] is None
    assert len({item.correlation_id for item in events}) == 1
