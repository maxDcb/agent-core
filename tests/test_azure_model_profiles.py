from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
from openai import AzureOpenAI, OpenAI

import agent_core.llm.azure_openai_provider as azure_provider_module
from agent_core.llm.azure_openai_provider import AzureOpenAIProvider
from agent_core.llm.base import LLMCallOptions, LLMMessage
from agent_core.llm.errors import LLMProviderError

FOUNDRY_ENDPOINT = "https://test.services.ai.azure.com/openai/v1"
VERSIONED_ENDPOINT = "https://test.openai.azure.com"
API_VERSION = "2025-01-01-preview"
MESSAGES = [LLMMessage(role="user", content="Return the word ready.")]


@contextmanager
def _mock_azure_transport(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reject_effort: bool = False,
) -> Iterator[list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        if reject_effort and "reasoning_effort" in payload:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "unsupported_parameter",
                        "message": "Unsupported parameter: reasoning_effort",
                        "param": "reasoning_effort",
                    },
                },
            )

        reported_model = "gpt-5.5-2026-04-24" if payload["model"] == "gpt-5.5" else payload["model"]
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-profile-test",
                "object": "chat.completion",
                "created": 1,
                "model": reported_model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ready"}, "finish_reason": "stop"},
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 5,
                    "total_tokens": 16,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        def v1_sdk(**kwargs: Any) -> OpenAI:
            return OpenAI(**kwargs, http_client=client)

        def versioned_sdk(**kwargs: Any) -> AzureOpenAI:
            return AzureOpenAI(**kwargs, http_client=client)

        monkeypatch.setattr(azure_provider_module, "OpenAI", v1_sdk)
        monkeypatch.setattr(azure_provider_module, "AzureOpenAI", versioned_sdk)
        yield requests


@pytest.mark.parametrize("requested_effort", ["high", None])
def test_deepseek_profile_maps_requested_thinking_to_azure_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch, requested_effort: str | None
) -> None:
    with _mock_azure_transport(monkeypatch) as requests:
        provider = AzureOpenAIProvider(azure_endpoint=FOUNDRY_ENDPOINT, api_key="fixture")
        result = provider.complete_with_tools(
            messages=MESSAGES,
            tools=[],
            model="DeepSeek-V4-Pro",
            temperature=0.3,
            options=LLMCallOptions(thinking_mode="enabled", reasoning_effort=requested_effort, max_output_tokens=512),
        )

    assert len(requests) == 1
    request = requests[0]
    assert request.url.path == "/openai/v1/chat/completions"
    assert not request.url.query
    payload = json.loads(request.content)
    assert payload["model"] == "DeepSeek-V4-Pro"
    assert payload["reasoning_effort"] == "high"
    assert payload["max_completion_tokens"] == 512
    assert "thinking" not in payload
    assert "temperature" not in payload
    assert "max_tokens" not in payload
    assert result.content == "ready"
    assert result.request_parameters["requested"]["thinking"] == "enabled"
    if requested_effort is None:
        assert "reasoning_effort" not in result.request_parameters["requested"]
        assert "reasoning_effort" in result.request_parameters["changed_parameters"]
    else:
        assert result.request_parameters["requested"]["reasoning_effort"] == "high"
    assert result.request_parameters["effective"]["reasoning_effort"] == "high"
    assert "thinking" not in result.request_parameters["effective"]
    assert "thinking" in result.request_parameters["changed_parameters"]
    assert any(
        "thinking" in change and "reasoning_effort" in change
        for change in result.request_parameters["adaptations"]
    )
    capabilities = provider.describe_capabilities(model="DeepSeek-V4-Pro")
    assert capabilities.model_profile == "azure-deepseek-v4-pro"
    assert capabilities.thinking_mode == "supported"
    assert set(capabilities.supported_reasoning_efforts) == {"low", "high"}
    assert capabilities.output_token_semantics == "visible_and_reasoning"


def test_gpt55_profile_serializes_effort_and_cap_with_versioned_azure_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    with _mock_azure_transport(monkeypatch) as requests:
        provider = AzureOpenAIProvider(
            azure_endpoint=VERSIONED_ENDPOINT,
            api_key="fixture",
            api_version=API_VERSION,
        )
        result = provider.complete_with_tools(
            messages=MESSAGES,
            tools=[],
            model="gpt-5.5",
            temperature=0.3,
            options=LLMCallOptions(reasoning_effort="high", max_output_tokens=512),
        )

    assert len(requests) == 1
    request = requests[0]
    assert request.url.path == "/openai/deployments/gpt-5.5/chat/completions"
    assert request.url.params["api-version"] == API_VERSION
    payload = json.loads(request.content)
    assert payload["model"] == "gpt-5.5"
    assert payload["reasoning_effort"] == "high"
    assert payload["max_completion_tokens"] == 512
    assert "thinking" not in payload
    assert "temperature" not in payload
    assert "max_tokens" not in payload
    assert result.request_parameters["effective"]["reasoning_effort"] == "high"
    assert result.request_parameters["reported_model"] == "gpt-5.5-2026-04-24"
    capabilities = provider.describe_capabilities(model="gpt-5.5")
    assert capabilities.model_profile == "azure-gpt-5.5"
    assert capabilities.thinking_mode == "unsupported"
    assert set(capabilities.supported_reasoning_efforts) == {"none", "low", "medium", "high", "xhigh"}


@pytest.mark.parametrize(
    ("model", "options"),
    [
        ("DeepSeek-V4-Pro", {"thinking_mode": "disabled", "reasoning_effort": "high"}),
        ("gpt-5.5", {"thinking_mode": "enabled", "reasoning_effort": "high"}),
        ("gpt-5.5", {"reasoning_effort": "minimal"}),
    ],
)
def test_azure_model_profile_rejects_incompatible_reasoning_before_http(
    monkeypatch: pytest.MonkeyPatch, model: str, options: dict[str, Any]
) -> None:
    with _mock_azure_transport(monkeypatch) as requests:
        provider = AzureOpenAIProvider(azure_endpoint=FOUNDRY_ENDPOINT, api_key="fixture")
        with pytest.raises(LLMProviderError) as exc:
            provider.complete_text(
                messages=MESSAGES,
                model=model,
                temperature=0.3,
                options=LLMCallOptions(**options),
            )

    assert exc.value.kind == "configuration_error"
    assert requests == []


@pytest.mark.parametrize("model", ["DeepSeek-V4-Pro", "gpt-5.5"])
def test_azure_model_profile_preserves_explicit_effort_when_provider_rejects_it(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    with _mock_azure_transport(monkeypatch, reject_effort=True) as requests:
        provider = AzureOpenAIProvider(azure_endpoint=FOUNDRY_ENDPOINT, api_key="fixture")
        with pytest.raises(LLMProviderError) as exc:
            provider.complete_text(
                messages=MESSAGES,
                model=model,
                temperature=0.3,
                options=LLMCallOptions(reasoning_effort="high"),
            )

    assert exc.value.kind == "request_error"
    assert len(requests) == 1
    assert json.loads(requests[0].content)["reasoning_effort"] == "high"
