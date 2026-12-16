from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any

import httpx
import pytest
from langchain_openai import AzureChatOpenAI
from openai import OpenAI, RateLimitError

import agent_core.llm.langchain_azure_openai_provider as langchain
import agent_core.llm.openai_compat as compat
from agent_core.llm.azure_openai_provider import AzureOpenAIProvider
from agent_core.llm.azure_openai_responses_provider import AzureOpenAIResponsesProvider
from agent_core.llm.base import LLMMessage
from agent_core.llm.errors import LLMProviderError
from agent_core.llm.rate_limit import RateLimitCoordinator, RateLimitKey
from agent_core.llm_budget import (
    LLMBudget,
    LLMBudgetController,
    LLMBudgetExceededError,
    llm_budget_scope,
    provider_deadline_scope,
)

ENDPOINT = "https://test.openai.azure.com"
V1 = ENDPOINT + "/openai/v1/"
LOGGER = logging.getLogger(__name__)


def throttled(headers: dict[str, str]) -> RateLimitError:
    response = httpx.Response(429, request=httpx.Request("POST", V1), headers=headers)
    return RateLimitError("slow down", response=response, body=None)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"Retry-After-Ms": "1500", "Retry-After": "4"}, 1.5),
        ({"retry-after-ms": "45000"}, 45),
        ({"retry-after": "180"}, 180),
        ({"retry-after-ms": "0"}, 0),
        ({"retry-after-ms": "invalid", "retry-after": "2.5"}, 2.5),
        ({"retry-after-ms": "NaN", "retry-after": "inf"}, 10),
        ({"retry-after-ms": "-100", "retry-after": "bad date"}, 10),
        ({"retry-after": "Thu, 01 Jan 1970 00:01:00 GMT"}, 40),
    ],
)
def test_server_delay_precedes_capped_backoff(headers, expected, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 20.0)
    policy = compat.OpenAIRateLimitRetryPolicy(max_delay_seconds=10, jitter_ratio=0)
    assert policy.retry_delay_seconds(exc=throttled(headers), attempt_index=2, random_value=0) == expected


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        now = 100.0

    fake = Clock()
    monkeypatch.setattr(compat, "_azure_rate_limits", RateLimitCoordinator(lambda: fake.now))
    return fake


def test_workers_share_wait_before_admission_and_recheck_extensions(clock):
    key = RateLimitKey.azure(ENDPOINT, "a")
    waiting = Event()
    resume = Event()
    delays = []
    attempts = []

    def send(request):
        attempts.append(clock.now)
        if len(attempts) == 1:
            raise throttled({"retry-after-ms": "1500"})
        return "ok"

    def pause(seconds):
        delays.append(seconds)
        waiting.set()
        assert resume.wait(3)
        clock.now += seconds

    def call(endpoint, model, invoke):
        return compat.invoke_openai_request_with_adaptive_retry(
            invoke=invoke,
            request={"model": model},
            azure_endpoint=endpoint,
            provider_name="Azure OpenAI",
            logger=LOGGER,
            sleeper=pause,
        )

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(call, V1, "a", send)
        try:
            assert waiting.wait(3)
            budget = LLMBudgetController(LLMBudget(max_provider_requests=2))
            with llm_budget_scope(budget), provider_deadline_scope(time.monotonic() + 1):
                with pytest.raises(LLMBudgetExceededError, match="deadline"):
                    call(ENDPOINT, "a", send)
                assert budget.usage.provider_requests_started == 0
                assert call(ENDPOINT, "b", lambda _: "other deployment") == "other deployment"
                assert call("https://other.invalid", "a", lambda _: "other endpoint") == "other endpoint"
                assert budget.usage.provider_requests_started == 2

            # Two late responses arrive out of order. Neither a shorter
            # delay nor a successful request can cancel the longer wait.
            compat._azure_rate_limits.defer(key, 4)
            compat._azure_rate_limits.defer(key, 1)
        finally:
            resume.set()
        assert first.result(timeout=3) == "ok"

    assert delays == [1.5, 2.5]
    assert attempts == [100, 104]


def test_retry_recomputes_timeout_and_counts_only_sends(clock, monkeypatch):
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    timeouts = []
    budget = LLMBudgetController(LLMBudget(max_provider_requests=2))

    def send(request):
        timeouts.append(request["timeout"])
        if len(timeouts) == 1:
            raise throttled({"retry-after-ms": "1500"})
        return "ok"

    with llm_budget_scope(budget), provider_deadline_scope(clock.now + 5):
        result = compat.invoke_openai_request_with_adaptive_retry(
            invoke=send,
            request={"model": "a"},
            azure_endpoint=V1,
            request_timeout_seconds=120,
            provider_name="Azure OpenAI",
            logger=LOGGER,
            sleeper=lambda delay: setattr(clock, "now", clock.now + delay),
        )
    assert result == "ok"
    assert timeouts == [5, 3.5]
    assert budget.usage.provider_requests_started == 2
    assert budget.usage.provider_requests_failed == 1


@pytest.mark.parametrize("backend", ["chat", "responses", "langchain"])
def test_quota_headers_and_final_429_shared_across_adapters(backend, clock, monkeypatch, caplog):
    monkeypatch.setenv("AGENT_CORE_LLM_RETRY_MAX_ATTEMPTS", "1")
    caplog.set_level(logging.DEBUG, logger="agent_core.llm.rate_limit")
    sent = []

    def respond(request):
        sent.append(request)
        headers = {"X-Ratelimit-Remaining-Tokens": "42", "x-private": "omit-me", "x-ratelimit-reset-requests": "2s"}
        if len(sent) == 2:
            headers.update({"retry-after-ms": "45000", "X-Ratelimit-Remaining-Tokens": "0"})
            return httpx.Response(429, headers=headers, json={"error": {"message": "slow down"}})
        if backend == "responses":
            body = {
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "model": "reported",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "OK", "annotations": []}],
                    }
                ],
            }
        else:
            body = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "reported",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            }
        return httpx.Response(200, headers=headers, json=body)

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = OpenAI(api_key="fixture", base_url=V1, http_client=http, max_retries=0)
        provider: Any
        if backend == "langchain":
            monkeypatch.setattr(langchain, "AzureChatOpenAI", lambda **kw: AzureChatOpenAI(http_client=http, **kw))
            provider = langchain.LangChainAzureOpenAIProvider(azure_endpoint=ENDPOINT, api_key="fixture")
        else:
            cls = AzureOpenAIResponsesProvider if backend == "responses" else AzureOpenAIProvider
            provider = cls(azure_endpoint=V1, api_key="fixture")
            provider.client = client

        args = dict(messages=[LLMMessage(role="user", content="ping")], model="deployment", temperature=0)
        assert provider.complete_text(**args).content == "OK"
        with pytest.raises(LLMProviderError) as error:
            provider.complete_text(**args)
        assert error.value.kind == "rate_limit_error"

        other = AzureOpenAIProvider(azure_endpoint=ENDPOINT, api_key="fixture")
        other.client = client
        with provider_deadline_scope(time.monotonic() + 20), pytest.raises(LLMBudgetExceededError):
            other.complete_text(**args)
        assert len(sent) == 2

    quota = [r for r in caplog.records if r.name == "agent_core.llm.rate_limit"]
    assert [r.ratelimit_remaining_tokens for r in quota] == ["42", "0"]
    assert all(r.model == "deployment" and r.ratelimit_reset_requests == "2s" for r in quota)
    assert all("omit-me" not in repr(vars(r)) for r in quota)


def test_fallback_backoff_survives_caller_deadline_and_expires(clock):
    policy = compat.OpenAIRateLimitRetryPolicy(initial_delay_seconds=8, jitter_ratio=0)
    calls = []

    def send(request):
        calls.append(clock.now)
        if len(calls) == 1:
            raise throttled({})
        return "ok"

    def call():
        return compat.invoke_openai_request_with_adaptive_retry(
            invoke=send,
            request={"model": "a"},
            azure_endpoint=ENDPOINT,
            rate_limit_policy=policy,
            provider_name="Azure OpenAI",
            logger=LOGGER,
            sleeper=lambda delay: pytest.fail("unexpected sleep"),
        )

    with provider_deadline_scope(time.monotonic() + 2):
        with pytest.raises(LLMBudgetExceededError):
            call()
        clock.now += 3
        with pytest.raises(LLMBudgetExceededError):
            call()
    clock.now += 5
    assert call() == "ok"
    assert calls == [100, 108]


def test_normalization_keeps_gateway_routes_separate():
    key = RateLimitKey.azure("https://HOST.invalid:443/tenant/openai/v1/?v=1", "deployment")
    assert key == RateLimitKey.azure("https://host.invalid/tenant", "deployment")
    assert key != RateLimitKey.azure("https://host.invalid/other", "deployment")
    assert key != RateLimitKey.azure("https://host.invalid:8443/tenant", "deployment")
