from __future__ import annotations

import json
import time

import httpx
import pytest
from openai import AzureOpenAI, OpenAI

import agent_core.llm.azure_openai_provider as azure_module
from agent_core.llm.azure_openai_responses_provider import AzureOpenAIResponsesProvider
from agent_core.llm.base import LLMCallOptions, LLMMessage, LLMToolCall, LLMToolDefinition
from agent_core.llm.errors import LLMProviderError
from agent_core.llm.provider_factory import LLMProviderConfig, build_memory_provider, build_provider_from_config
from agent_core.llm_budget import (
    LLMBudget,
    LLMBudgetController,
    LLMBudgetExceededError,
    llm_budget_scope,
    model_continuation_scope,
    provider_deadline_scope,
    run_budgeted_llm_call,
)
from agent_core.settings import CoreSettings


@pytest.fixture
def responses_transport(monkeypatch: pytest.MonkeyPatch):
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        if payload.get("input") and any(item.get("type") == "function_call_output" for item in payload["input"]):
            output = [{"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "5", "annotations": []}]}]
        elif payload.get("tools"):
            output = [
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "encrypted-fixture"},
                {"type": "function_call", "call_id": "call_1", "name": payload["tools"][0]["name"], "arguments": '{"a":2,"b":3}', "status": "completed"},
            ]
        else:
            output = [{"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": '{"status":"OK"}', "annotations": []}]}]
        return httpx.Response(200, json={
            "id": "resp_test", "object": "response", "created_at": 1,
            "model": payload["model"], "status": "completed", "output": output,
            "usage": {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13,
                      "output_tokens_details": {"reasoning_tokens": 2}},
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(azure_module, "OpenAI", lambda **kwargs: OpenAI(**kwargs, http_client=http))
        monkeypatch.setattr(azure_module, "AzureOpenAI", lambda **kwargs: AzureOpenAI(**kwargs, http_client=http))
        yield requests


def test_v1_responses_entra_uses_bearer_token_and_structured_output(
    monkeypatch: pytest.MonkeyPatch, responses_transport: list[httpx.Request],
) -> None:
    monkeypatch.setattr(azure_module, "DefaultAzureCredential", lambda: object())
    scopes: list[str] = []
    monkeypatch.setattr(azure_module, "get_bearer_token_provider", lambda credential, scope: scopes.append(scope) or (lambda: "test-token"))
    provider = build_provider_from_config(LLMProviderConfig(
        provider="azure_openai", azure_openai_endpoint="https://test.openai.azure.com/openai/v1",
        azure_openai_auth_mode="entra", azure_openai_api_style="responses",
    ))
    assert isinstance(provider, AzureOpenAIResponsesProvider)
    result = provider.complete_text(
        messages=[LLMMessage(role="system", content="Be brief"), LLMMessage(role="user", content="Return OK")],
        model="gpt-5.5", temperature=0.0,
        options=LLMCallOptions(
            reasoning_effort="low", max_output_tokens=100,
            response_format={"type": "json_schema", "json_schema": {
                "name": "status", "strict": True,
                "schema": {"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"], "additionalProperties": False},
            }},
        ),
    )
    assert scopes == ["https://ai.azure.com/.default"]
    request = responses_transport[0]
    assert request.url.path == "/openai/v1/responses"
    assert request.headers["authorization"] == "Bearer test-token"
    assert "api-key" not in request.headers
    payload = json.loads(request.content)
    assert payload["input"] == [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Return OK"}]
    assert payload["reasoning"] == {"effort": "low"}
    assert payload["text"]["format"]["type"] == "json_schema"
    assert payload["max_output_tokens"] == 100
    assert payload["store"] is False
    assert payload["include"] == ["reasoning.encrypted_content"]
    assert "temperature" not in payload
    assert result.content == '{"status":"OK"}'
    assert result.stop_reason == "natural_completion"
    assert result.usage and result.usage.total_tokens == 13
    assert result.request_parameters["api_style"] == "responses"


def test_versioned_responses_keeps_key_auth_and_api_version(responses_transport: list[httpx.Request]) -> None:
    provider = build_provider_from_config(LLMProviderConfig(
        provider="azure_openai", azure_openai_endpoint="https://test.openai.azure.com",
        azure_openai_api_key="fixture-key", azure_openai_api_version="2025-04-01-preview",
        azure_openai_api_style="responses",
    ))
    result = provider.complete_text(messages=[LLMMessage(role="user", content="Return OK")], model="gpt-5.5", temperature=0)
    request = responses_transport[0]
    assert request.url.path == "/openai/responses"
    assert request.url.params["api-version"] == "2025-04-01-preview"
    assert "include" not in json.loads(request.content)
    assert request.headers["api-key"] == "fixture-key"
    assert result.content == '{"status":"OK"}'


def test_responses_preserves_optional_tool_arguments(responses_transport: list[httpx.Request]) -> None:
    provider = AzureOpenAIResponsesProvider(azure_endpoint="https://test.openai.azure.com/openai/v1", api_key="fixture")
    parameters = {
        "type": "object",
        "properties": {
            "artifact_id": {"type": "string"},
            "continuation": {"type": "string"},
        },
        "required": ["artifact_id"],
        "additionalProperties": False,
    }
    tool = LLMToolDefinition(name="read_artifact", description="Read an artifact", parameters=parameters)

    provider.complete_with_tools(
        messages=[LLMMessage(role="user", content="Inspect the artifact")],
        tools=[tool], model="gpt-5.5", temperature=0,
    )

    payload = json.loads(responses_transport[0].content)
    assert payload["tools"] == [{
        "type": "function", "name": "read_artifact", "description": "Read an artifact",
        "parameters": parameters, "strict": False,
    }]


def test_responses_round_trips_tool_calls_without_server_side_state(responses_transport: list[httpx.Request]) -> None:
    provider = AzureOpenAIResponsesProvider(azure_endpoint="https://test.openai.azure.com/openai/v1", api_key="fixture")
    tool = LLMToolDefinition(name="add", description="Add integers", parameters={"type": "object"})
    messages = [LLMMessage(role="user", content="Add 2 and 3")]
    first = provider.complete_with_tools(messages=messages, tools=[tool], model="gpt-5.5", temperature=0)
    assert first.stop_reason == "tool_request"
    assert first.continuation is not None
    assert first.tool_calls == [LLMToolCall(id="call_1", name="add", arguments_json='{"a":2,"b":3}')]
    second = provider.complete_with_tools(
        messages=messages + [LLMMessage(role="assistant", content="", tool_calls=first.tool_calls), LLMMessage(role="tool", content="5", tool_call_id="call_1")],
        tools=[tool], model="gpt-5.5", temperature=0,
        options=LLMCallOptions(continuation=first.continuation),
    )
    assert second.content == "5"
    assert second.stop_reason == "natural_completion"
    assert json.loads(responses_transport[1].content)["input"][1:] == [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "encrypted-fixture"},
        {"type": "function_call", "call_id": "call_1", "name": "add", "arguments": '{"a":2,"b":3}', "status": "completed"},
        {"type": "function_call_output", "call_id": "call_1", "output": "5"},
    ]


def test_runtime_passes_responses_continuation_to_next_tool_step(responses_transport: list[httpx.Request]) -> None:
    provider = AzureOpenAIResponsesProvider(azure_endpoint="https://test.openai.azure.com/openai/v1", api_key="fixture")
    tool = LLMToolDefinition(name="add", description="Add integers", parameters={"type": "object"})
    messages = [LLMMessage(role="user", content="Add 2 and 3")]

    def call(projected: list[LLMMessage], options: LLMCallOptions | None):
        return provider.complete_with_tools(
            messages=projected, tools=[tool], model="gpt-5.5", temperature=0, options=options,
        )

    with model_continuation_scope():
        first = run_budgeted_llm_call(
            messages=messages, tools=[tool], purpose="tool_loop", options=None,
            invoke=call, provider=provider, model="gpt-5.5",
        )
        second = run_budgeted_llm_call(
            messages=messages + [
                LLMMessage(role="assistant", content=first.content, tool_calls=first.tool_calls),
                LLMMessage(role="tool", content="5", tool_call_id=first.tool_calls[0].id),
            ],
            tools=[tool], purpose="tool_loop", options=None,
            invoke=call, provider=provider, model="gpt-5.5",
        )
    assert second.content == "5"
    assert json.loads(responses_transport[1].content)["input"][1]["encrypted_content"] == "encrypted-fixture"


def test_three_tool_steps_replay_every_prior_reasoning_item(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        index = len(requests)
        output = (
            [
                {"type": "reasoning", "id": f"rs_{index}", "summary": [], "encrypted_content": f"encrypted-{index}"},
                {"type": "function_call", "call_id": f"call_{index}", "name": "add", "arguments": '{"a":2,"b":3}'},
            ] if index < 3 else
            [{"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "done", "annotations": []}]}]
        )
        return httpx.Response(200, json={
            "id": f"resp_{index}", "object": "response", "created_at": 1,
            "model": "gpt-5.5", "status": "completed", "output": output,
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(azure_module, "OpenAI", lambda **kwargs: OpenAI(**kwargs, http_client=http))
        provider = AzureOpenAIResponsesProvider(azure_endpoint="https://test.openai.azure.com/openai/v1", api_key="fixture")
        tool = LLMToolDefinition(name="add", description="Add integers", parameters={"type": "object"})
        messages = [LLMMessage(role="user", content="Make two tool calls")]

        def call(projected: list[LLMMessage], options: LLMCallOptions | None):
            return provider.complete_with_tools(
                messages=projected, tools=[tool], model="gpt-5.5", temperature=0, options=options,
            )

        with model_continuation_scope():
            for step in (1, 2, 3):
                result = run_budgeted_llm_call(
                    messages=messages, tools=[tool], purpose="tool_loop", options=None,
                    invoke=call, provider=provider, model="gpt-5.5",
                )
                if step < 3:
                    messages += [
                        LLMMessage(role="assistant", content=result.content, tool_calls=result.tool_calls),
                        LLMMessage(role="tool", content="5", tool_call_id=result.tool_calls[0].id),
                    ]
        assert result.content == "done"
        third_input = json.loads(requests[2].content)["input"]
        assert [item["encrypted_content"] for item in third_input if item.get("type") == "reasoning"] == [
            "encrypted-1", "encrypted-2",
        ]


def test_unknown_responses_model_learns_unsupported_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        if "temperature" in payload:
            return httpx.Response(400, json={"error": {"code": "unsupported_parameter", "param": "temperature", "message": "Unsupported parameter: temperature"}})
        return httpx.Response(200, json={
            "id": "resp_test", "object": "response", "created_at": 1,
            "model": "custom-deployment", "status": "completed",
            "output": [{"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "OK", "annotations": []}]}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(azure_module, "OpenAI", lambda **kwargs: OpenAI(**kwargs, http_client=http))
        provider = AzureOpenAIResponsesProvider(azure_endpoint="https://test.openai.azure.com/openai/v1", api_key="fixture")
        messages = [LLMMessage(role="user", content="Say OK")]
        first = provider.complete_text(messages=messages, model="custom-deployment", temperature=0.1)
        second = provider.complete_text(messages=messages, model="custom-deployment", temperature=0.1)
        assert first.provider_attempts == 2
        assert second.provider_attempts == 1
        assert len(requests) == 3
        assert "temperature" not in json.loads(requests[2].content)


def test_chat_adapter_remains_default() -> None:
    provider = build_provider_from_config(LLMProviderConfig(provider="azure_openai"))
    assert type(provider) is azure_module.AzureOpenAIProvider


def test_memory_provider_can_use_a_different_api_style() -> None:
    settings = CoreSettings(
        llm_provider="azure_openai", azure_openai_api_style="responses",
        memory_azure_openai_api_style="chat_completions",
    )
    assert type(build_memory_provider(settings)) is azure_module.AzureOpenAIProvider
    settings.memory_azure_openai_api_style = "responses"
    assert isinstance(build_memory_provider(settings), AzureOpenAIResponsesProvider)


def test_unknown_api_style_and_langchain_responses_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported Azure OpenAI API style"):
        build_provider_from_config(LLMProviderConfig(provider="azure_openai", azure_openai_api_style="other"))
    with pytest.raises(ValueError, match="Responses requires model_backend=native"):
        build_provider_from_config(LLMProviderConfig(
            provider="azure_openai", model_backend="langchain", azure_openai_api_style="responses",
        ))


def test_responses_rejects_missing_key_before_request(responses_transport: list[httpx.Request]) -> None:
    provider = AzureOpenAIResponsesProvider(azure_endpoint="https://test.openai.azure.com/openai/v1")
    with pytest.raises(LLMProviderError) as exc:
        provider.complete_text(messages=[LLMMessage(role="user", content="hi")], model="gpt-5.5", temperature=0)
    assert exc.value.kind == "configuration_error"
    assert responses_transport == []


def test_responses_retry_obeys_physical_request_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_CORE_LLM_RETRY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("AGENT_CORE_LLM_RETRY_INITIAL_DELAY_SECONDS", "0")
    monkeypatch.setenv("AGENT_CORE_LLM_RETRY_JITTER_RATIO", "0")
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429, json={"error": {"message": "Rate limited", "code": "rate_limit"}})
        return httpx.Response(200, json={
            "id": "resp_retry", "object": "response", "created_at": 1,
            "model": "gpt-5.5", "status": "completed",
            "output": [{"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "OK", "annotations": []}]}],
            "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(azure_module, "OpenAI", lambda **kwargs: OpenAI(**kwargs, http_client=http))
        provider = AzureOpenAIResponsesProvider(azure_endpoint="https://test.openai.azure.com/openai/v1", api_key="fixture")
        messages = [LLMMessage(role="user", content="Say OK")]
        budget = LLMBudgetController(LLMBudget(max_calls=1, max_provider_requests=1))
        with llm_budget_scope(budget), pytest.raises(LLMBudgetExceededError) as exc:
            run_budgeted_llm_call(
                messages=messages, purpose="test", options=None,
                invoke=lambda projected, options: provider.complete_text(
                    messages=projected, model="gpt-5.5", temperature=0, options=options,
                ), provider=provider, model="gpt-5.5",
            )
        assert exc.value.dimension == "provider_requests"
        assert len(requests) == budget.usage.provider_requests_started == 1
        assert budget.usage.provider_requests_rejected == 1

        requests.clear()
        budget = LLMBudgetController(LLMBudget(max_calls=1, max_provider_requests=2))
        with llm_budget_scope(budget):
            result = run_budgeted_llm_call(
                messages=messages, purpose="test", options=None,
                invoke=lambda projected, options: provider.complete_text(
                    messages=projected, model="gpt-5.5", temperature=0, options=options,
                ), provider=provider, model="gpt-5.5",
            )
        assert result.content == "OK"
        assert result.provider_attempts == budget.usage.provider_requests_started == 2


def test_responses_deadline_limits_transport_timeout(responses_transport: list[httpx.Request]) -> None:
    provider = AzureOpenAIResponsesProvider(azure_endpoint="https://test.openai.azure.com/openai/v1", api_key="fixture")
    with provider_deadline_scope(time.monotonic() + 2):
        provider.complete_text(messages=[LLMMessage(role="user", content="hi")], model="gpt-5.5", temperature=0)
    timeout = responses_transport[0].extensions["timeout"]
    assert 0 < timeout["read"] <= 2
    with provider_deadline_scope(time.monotonic() - 1), pytest.raises(LLMBudgetExceededError):
        provider.complete_text(messages=[LLMMessage(role="user", content="hi")], model="gpt-5.5", temperature=0)
    assert len(responses_transport) == 1

@pytest.mark.parametrize("api_style", ["chat_completions", "responses"])
@pytest.mark.parametrize("path", ["", "/openai/v1"])
def test_entra_requires_https_before_acquiring_credentials(api_style, path, monkeypatch):
    monkeypatch.setattr(azure_module, "DefaultAzureCredential", lambda: pytest.fail("credential acquisition attempted"))
    provider = build_provider_from_config(LLMProviderConfig(
        provider="azure_openai", azure_openai_auth_mode="entra", azure_openai_api_style=api_style,
        azure_openai_endpoint=f"http://example.invalid{path}",
    ))
    with pytest.raises(LLMProviderError, match="HTTPS") as error:
        provider.complete_text(messages=[LLMMessage(role="user", content="test")], model="test", temperature=0)
    assert error.value.kind == "configuration_error"


@pytest.mark.parametrize("backend", ["native", "langchain"])
def test_factory_rejects_unknown_auth_mode_even_with_key(backend):
    with pytest.raises(ValueError, match="authentication mode"):
        build_provider_from_config(LLMProviderConfig(
            provider="azure_openai", model_backend=backend,
            azure_openai_auth_mode="entraa", azure_openai_api_key="fixture",
        ))


def test_versioned_reasoning_tool_call_requires_v1(responses_transport):
    provider = AzureOpenAIResponsesProvider(
        azure_endpoint="https://test.openai.azure.com", api_key="fixture", api_version="2025-04-01-preview",
    )
    tool = LLMToolDefinition(name="add", description="Add integers", parameters={"type": "object"})
    with pytest.raises(LLMProviderError, match="/openai/v1"):
        provider.complete_with_tools(messages=[LLMMessage(role="user", content="Add")], tools=[tool],
                                     model="gpt-5.5", temperature=0)
    assert len(responses_transport) == 1
    assert provider.describe_capabilities().native_continuation == "unsupported"


@pytest.mark.parametrize(("reason", "expected"), [("max_output_tokens", "output_truncation"), ("content_filter", "refusal")])
def test_incomplete_response_does_not_dispatch_partial_tool_calls(monkeypatch, reason, expected):
    def respond(request):
        return httpx.Response(200, json={
            "id": "resp_partial", "object": "response", "model": "test", "created_at": 1,
            "status": "incomplete", "incomplete_details": {"reason": reason},
            "output": [{"type": "function_call", "call_id": "call", "name": "add",
                        "arguments": "", "status": "incomplete"}],
        })
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(azure_module, "OpenAI", lambda **kw: OpenAI(**kw, http_client=http))
        provider = AzureOpenAIResponsesProvider(azure_endpoint="https://test.openai.azure.com/openai/v1", api_key="fixture")
        result = provider.complete_with_tools(messages=[LLMMessage(role="user", content="Add")], tools=[],
                                              model="test", temperature=0)
    assert result.stop_reason == expected
    assert result.tool_calls == []
    assert result.continuation is None
