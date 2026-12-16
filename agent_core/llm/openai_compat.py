from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError, RateLimitError

from agent_core.llm.openai_request_policy import OpenAIModelCapabilityResolver, select_bad_request_retry_action
from agent_core.llm.provider_contracts import request_parameter_snapshot
from agent_core.llm.rate_limit import RateLimitCoordinator, RateLimitKey, observe_quota_headers
from agent_core.llm_budget import (
    check_provider_deadline,
    provider_request_attempt,
    remaining_provider_seconds,
    schedule_provider_retry,
)

_azure_rate_limits = RateLimitCoordinator()

DEFAULT_RATE_LIMIT_MAX_ATTEMPTS = 5
DEFAULT_RATE_LIMIT_INITIAL_DELAY_SECONDS = 10.0
DEFAULT_RATE_LIMIT_MAX_DELAY_SECONDS = 120.0
DEFAULT_RATE_LIMIT_BACKOFF_MULTIPLIER = 2.0
DEFAULT_RATE_LIMIT_JITTER_RATIO = 0.1


@dataclass(frozen=True, slots=True)
class OpenAIRateLimitRetryPolicy:
    max_attempts: int = DEFAULT_RATE_LIMIT_MAX_ATTEMPTS
    initial_delay_seconds: float = DEFAULT_RATE_LIMIT_INITIAL_DELAY_SECONDS
    max_delay_seconds: float = DEFAULT_RATE_LIMIT_MAX_DELAY_SECONDS
    backoff_multiplier: float = DEFAULT_RATE_LIMIT_BACKOFF_MULTIPLIER
    jitter_ratio: float = DEFAULT_RATE_LIMIT_JITTER_RATIO

    @classmethod
    def from_env(cls, prefix: str = "AGENT_CORE_LLM_RETRY_") -> OpenAIRateLimitRetryPolicy:
        return cls(
            max_attempts=_env_int(f"{prefix}MAX_ATTEMPTS", DEFAULT_RATE_LIMIT_MAX_ATTEMPTS),
            initial_delay_seconds=_env_float(
                f"{prefix}INITIAL_DELAY_SECONDS",
                DEFAULT_RATE_LIMIT_INITIAL_DELAY_SECONDS,
            ),
            max_delay_seconds=_env_float(f"{prefix}MAX_DELAY_SECONDS", DEFAULT_RATE_LIMIT_MAX_DELAY_SECONDS),
            backoff_multiplier=_env_float(f"{prefix}BACKOFF_MULTIPLIER", DEFAULT_RATE_LIMIT_BACKOFF_MULTIPLIER),
            jitter_ratio=_env_float(f"{prefix}JITTER_RATIO", DEFAULT_RATE_LIMIT_JITTER_RATIO),
        )

    def retry_delay_seconds(self, *, exc: BaseException, attempt_index: int, random_value: float) -> float:
        retry_after = _retry_after_seconds(exc)
        if retry_after is not None:
            return retry_after

        base_delay = self.initial_delay_seconds * (self.backoff_multiplier ** max(attempt_index - 1, 0))
        capped_delay = min(self.max_delay_seconds, max(0.0, base_delay))
        if self.jitter_ratio <= 0 or capped_delay <= 0:
            return capped_delay

        jitter_window = capped_delay * self.jitter_ratio
        jitter = (random_value * 2.0 - 1.0) * jitter_window
        return max(0.0, min(self.max_delay_seconds, capped_delay + jitter))


def create_azure_completion(resource: Any, request: dict[str, Any]) -> Any:
    """Collect quota headers while preserving the SDK's parsed return value."""
    raw_resource = getattr(resource, "with_raw_response", None)
    if raw_resource is None:  # Custom clients may only implement create().
        return resource.create(**request)
    raw = raw_resource.create(**request)
    observe_quota_headers(raw.headers, str(request["model"]))
    return raw.parse()


def create_chat_completion_with_adaptive_retry(
    *,
    completions: Any,
    request: dict[str, Any],
    provider_name: str,
    logger: Any,
    capability_resolver: OpenAIModelCapabilityResolver | None = None,
    rate_limit_policy: OpenAIRateLimitRetryPolicy | None = None,
    response_format_fallback: dict[str, Any] | None = None,
    sleeper: Any = time.sleep,
    random_fn: Any = random.random,
    on_attempt: Any = None,
    on_request: Callable[[dict[str, Any]], None] | None = None,
    request_timeout_seconds: float | None = None,
    azure_endpoint: str | None = None,
) -> Any:
    return invoke_openai_request_with_adaptive_retry(
        invoke=lambda current_request: (
            create_azure_completion(completions, current_request)
            if azure_endpoint else completions.create(**current_request)
        ),
        azure_endpoint=azure_endpoint,
        request=request,
        provider_name=provider_name,
        logger=logger,
        capability_resolver=capability_resolver,
        rate_limit_policy=rate_limit_policy,
        response_format_fallback=response_format_fallback,
        sleeper=sleeper,
        random_fn=random_fn,
        on_attempt=on_attempt,
        on_request=on_request,
        request_timeout_seconds=request_timeout_seconds,
    )


def invoke_openai_request_with_adaptive_retry(
    *,
    invoke: Callable[[dict[str, Any]], Any],
    request: dict[str, Any],
    provider_name: str,
    logger: Any,
    capability_resolver: OpenAIModelCapabilityResolver | None = None,
    rate_limit_policy: OpenAIRateLimitRetryPolicy | None = None,
    response_format_fallback: dict[str, Any] | None = None,
    sleeper: Any = time.sleep,
    random_fn: Any = random.random,
    on_attempt: Any = None,
    on_request: Callable[[dict[str, Any]], None] | None = None,
    request_timeout_seconds: float | None = None,
    azure_endpoint: str | None = None,
    account_transport_requests: bool = True,
) -> Any:
    """Invoke an OpenAI-compatible request while preserving agent-core retry semantics.

    The callback boundary lets SDK adapters such as LangChain share the same
    capability learning, structured-output safeguards, and transient retry policy
    as the native OpenAI clients.
    """
    fallback_request = dict(request)
    retried_without: set[str] = set()
    required_parameters = (
        capability_resolver.resolve(str(request.get("model", ""))).required_request_parameters
        if capability_resolver is not None else frozenset()
    )
    policy = rate_limit_policy or OpenAIRateLimitRetryPolicy.from_env()
    attempt = 1
    key = RateLimitKey.azure(azure_endpoint, str(request["model"])) if azure_endpoint else None

    while True:
        if key is not None:
            _azure_rate_limits.wait(key, sleeper)
        current_request = dict(fallback_request)
        remaining_seconds = remaining_provider_seconds()
        if remaining_seconds is not None and request_timeout_seconds is not None:
            current_request["timeout"] = min(remaining_seconds, request_timeout_seconds)
        attempt_started_at = time.monotonic()
        try:
            accounting = (
                provider_request_attempt(
                    provider=provider_name,
                    model=str(current_request["model"]) if "model" in current_request else None,
                    request_parameters=request_parameter_snapshot(current_request),
                ) if account_transport_requests else nullcontext()
            )
            with accounting:
                check_provider_deadline()
                if on_attempt is not None:
                    on_attempt()
                if on_request is not None:
                    on_request(current_request)
                try:
                    return invoke(current_request)
                except APIStatusError as exc:
                    if key is not None:
                        observe_quota_headers(exc.response.headers, key.deployment)
                    raise
        except BadRequestError as exc:
            retry_action = select_bad_request_retry_action(exc, fallback_request)
            if retry_action is None or retry_action.parameter in retried_without or retry_action.parameter in required_parameters:
                raise

            if retry_action.parameter == "response_format":
                if _response_format_type(fallback_request.get("response_format")) == "json_schema":
                    logger.warning(
                        "%s rejected json_schema response_format; not downgrading structured output contract",
                        provider_name,
                        extra={
                            "model": fallback_request.get("model"),
                            "elapsed_seconds": round(time.monotonic() - attempt_started_at, 3),
                        },
                    )
                    raise
                fallback_description = "fallback response_format" if response_format_fallback is not None else "no response_format"
                if response_format_fallback is not None:
                    fallback_request["response_format"] = response_format_fallback
                else:
                    fallback_request.pop("response_format", None)
                    if capability_resolver is not None:
                        capability_resolver.record_unsupported_parameter(
                            model=str(fallback_request.get("model", "")),
                            parameter=retry_action.parameter,
                        )
                retried_without.add(retry_action.parameter)
                logger.warning(
                    "%s rejected response_format; retrying with %s",
                    provider_name,
                    fallback_description,
                    extra={
                        "model": fallback_request.get("model"),
                        "elapsed_seconds": round(time.monotonic() - attempt_started_at, 3),
                    },
                )
                schedule_provider_retry(reason="unsupported_response_format")
                continue

            if capability_resolver is not None:
                capability_resolver.record_unsupported_parameter(
                    model=str(fallback_request.get("model", "")),
                    parameter=retry_action.parameter,
                )

            if retry_action.replacement_parameter is not None and retry_action.replacement_parameter not in fallback_request:
                fallback_request[retry_action.replacement_parameter] = fallback_request[retry_action.parameter]

            logger.warning(
                "%s rejected %s; retrying with adjusted request",
                provider_name,
                retry_action.parameter,
                extra={
                    "model": fallback_request.get("model"),
                    "elapsed_seconds": round(time.monotonic() - attempt_started_at, 3),
                },
            )
            fallback_request.pop(retry_action.parameter, None)
            retried_without.add(retry_action.parameter)
            schedule_provider_retry(reason=f"unsupported_{retry_action.parameter}")
        except (APIConnectionError, APITimeoutError, APIStatusError) as exc:
            if not _is_retryable_transient_error(exc):
                raise
            attempt = _retry_after_transient_error(
                exc=exc,
                attempt=attempt,
                elapsed_seconds=round(time.monotonic() - attempt_started_at, 3),
                policy=policy,
                provider_name=provider_name,
                logger=logger,
                fallback_request=fallback_request,
                sleeper=sleeper,
                random_fn=random_fn,
                key=key,
            )


def create_chat_completion_with_reasoning_fallback(
    *,
    completions: Any,
    request: dict[str, Any],
    provider_name: str,
    logger: Any,
) -> Any:
    return create_chat_completion_with_adaptive_retry(
        completions=completions,
        request=request,
        provider_name=provider_name,
        logger=logger,
    )


def _retry_after_transient_error(
    *,
    exc: BaseException,
    attempt: int,
    elapsed_seconds: float,
    policy: OpenAIRateLimitRetryPolicy,
    provider_name: str,
    logger: Any,
    fallback_request: dict[str, Any],
    sleeper: Any,
    random_fn: Any,
    key: RateLimitKey | None,
) -> int:
    throttled = isinstance(exc, RateLimitError) or getattr(exc, "status_code", None) == 429
    delay_seconds = policy.retry_delay_seconds(
        exc=exc,
        attempt_index=attempt,
        random_value=float(random_fn()),
    )
    # Publish even when this caller has exhausted its retries or run budget.
    if throttled and key is not None:
        _azure_rate_limits.defer(key, delay_seconds)
    if attempt >= policy.max_attempts:
        raise exc

    logger.warning(
        "%s rate limited request; retrying" if throttled else "%s transient request error; retrying",
        provider_name,
        extra={
            "model": fallback_request.get("model"),
            "attempt": attempt,
            "max_attempts": policy.max_attempts,
            "elapsed_seconds": elapsed_seconds,
            "delay_seconds": round(delay_seconds, 3),
            "error_type": type(exc).__name__,
            "status_code": getattr(exc, "status_code", None),
        },
    )
    schedule_provider_retry(reason=type(exc).__name__, delay_seconds=delay_seconds)
    # Shared 429 waits happen at admission, including any concurrent extension.
    if not throttled or key is None:
        sleeper(delay_seconds)
    return attempt + 1


def _is_retryable_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        status_code = getattr(exc, "status_code", None)
        return status_code in {408, 409, 425, 429} or (isinstance(status_code, int) and status_code >= 500)
    return False


def _retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None

    values = {name.lower(): value for name, value in headers.items()}
    for name, scale in (("retry-after-ms", 1000), ("retry-after", 1)):
        value = values.get(name)
        if value is None:
            continue
        try:
            delay = float(value) / scale
        except (TypeError, ValueError, OverflowError):
            if name != "retry-after" or not isinstance(value, str):
                continue
            try:
                delay = max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError, OSError):
                continue
        if math.isfinite(delay) and delay >= 0:
            return delay
    return None


def _response_format_type(response_format: Any) -> str | None:
    if isinstance(response_format, dict):
        value = response_format.get("type")
        return str(value) if value is not None else None
    return None


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return max(1, int(value))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return max(0.0, float(value))
    except ValueError:
        return default
