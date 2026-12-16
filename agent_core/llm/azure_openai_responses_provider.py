from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import replace
from typing import Any, Never

from azure.core.exceptions import ClientAuthenticationError
from azure.identity import CredentialUnavailableError
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)

from agent_core.llm.azure_openai_provider import AzureOpenAIProvider, _call_purpose
from agent_core.llm.base import (
    LLMCallOptions,
    LLMCompletionResult,
    LLMMessage,
    LLMTokenUsage,
    LLMToolCall,
    LLMToolDefinition,
    audit_request_parameters,
    provider_request_id,
    publish_llm_completion,
)
from agent_core.llm.errors import LLMProviderError
from agent_core.llm.openai_compat import create_azure_completion, invoke_openai_request_with_adaptive_retry
from agent_core.llm.provider_contracts import (
    LLMStopReason,
    ProviderCapabilities,
    ProviderContinuation,
    provider_rejection_reason,
)
from agent_core.logging_utils import get_logger

logger = get_logger(__name__)
_CONTINUATION_ADAPTER = "azure_openai_responses"


def _response_format(value: dict[str, Any]) -> dict[str, Any]:
    kind = value.get("type")
    if kind == "json_schema":
        schema = value.get("json_schema")
        if not isinstance(schema, dict):
            raise LLMProviderError(kind="configuration_error", user_message="Invalid JSON Schema response format.")
        return {"type": "json_schema", **schema}
    if kind in {"json_object", "text"}:
        return {"type": kind}
    raise LLMProviderError(kind="configuration_error", user_message="Unsupported Responses output format.")


def _response_input(
    messages: list[LLMMessage], continuation: ProviderContinuation | None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    state = continuation.opaque_state if continuation is not None else None
    segments = state.get("segments", []) if isinstance(state, dict) else []
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            call_ids = [call.id for call in message.tool_calls]
            segment = next((segment for segment in segments if segment["call_ids"] == call_ids), None)
            if segment is not None:
                items.extend(deepcopy(segment["output_items"]))
                continue
        if message.role == "tool":
            if not message.tool_call_id:
                raise LLMProviderError(kind="configuration_error", user_message="A tool result has no call ID.")
            items.append({"type": "function_call_output", "call_id": message.tool_call_id, "output": message.content})
            continue
        if message.content or not message.tool_calls:
            items.append({"role": message.role, "content": message.content})
        for call in message.tool_calls:
            items.append({"type": "function_call", "call_id": call.id, "name": call.name, "arguments": call.arguments_json})
    return items


def _response_usage(response: Any) -> LLMTokenUsage | None:
    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        return None
    details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    return LLMTokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=getattr(usage, "total_tokens", None) or input_tokens + output_tokens,
        cached_input_tokens=getattr(details, "cached_tokens", None),
        reasoning_output_tokens=getattr(output_details, "reasoning_tokens", None),
    )


class AzureOpenAIResponsesProvider(AzureOpenAIProvider):
    """Stateless Responses adapter for Azure OpenAI's v1 and versioned endpoints."""

    def describe_capabilities(self, *, model: str | None = None) -> ProviderCapabilities:
        capabilities = super().describe_capabilities(model=model)
        return replace(
            capabilities,
            native_tool_calling="supported" if capabilities.model_profile else "unknown",
            structured_outputs="supported" if capabilities.model_profile else "unknown",
            native_continuation="supported" if self._uses_v1_endpoint else "unsupported",
            constraints=("Responses support varies by model and deployment.",),
        )

    def accepts_continuation(self, *, model: str, continuation: ProviderContinuation) -> bool:
        state = continuation.opaque_state
        return (
            self._uses_v1_endpoint
            and continuation.adapter_id == _CONTINUATION_ADAPTER
            and continuation.model == model
            and isinstance(state, dict)
            and isinstance(state.get("segments"), list)
            and bool(state["segments"])
            and all(
                isinstance(segment, dict)
                and isinstance(segment.get("output_items"), list)
                and isinstance(segment.get("call_ids"), list)
                and bool(segment["call_ids"])
                for segment in state["segments"]
            )
        )

    def complete_text(
        self, *, messages: list[LLMMessage], model: str, temperature: float,
        options: LLMCallOptions | None = None,
    ) -> LLMCompletionResult:
        return self._complete(messages=messages, tools=None, model=model, temperature=temperature, options=options)

    def complete_with_tools(
        self, *, messages: list[LLMMessage], tools: list[LLMToolDefinition], model: str,
        temperature: float, options: LLMCallOptions | None = None,
    ) -> LLMCompletionResult:
        return self._complete(messages=messages, tools=tools, model=model, temperature=temperature, options=options)

    def _complete(
        self, *, messages: list[LLMMessage], tools: list[LLMToolDefinition] | None,
        model: str, temperature: float, options: LLMCallOptions | None,
    ) -> LLMCompletionResult:
        self._validate_configuration()

        profile = self.capability_resolver.resolve(model)
        effort = options.reasoning_effort if options else None
        thinking = options.thinking_mode if options else None
        if thinking is not None:
            if thinking != "enabled" or profile.thinking_enable_effort is None:
                raise LLMProviderError(kind="configuration_error", user_message="This Azure model profile does not support the requested thinking mode.")
            effort = effort or profile.thinking_enable_effort
        if effort is not None and profile.known and effort not in profile.supported_reasoning_efforts:
            raise LLMProviderError(kind="configuration_error", user_message="The requested reasoning effort is incompatible with this Azure model profile.")

        continuation = options.continuation if options else None
        if continuation is not None and not self.accepts_continuation(model=model, continuation=continuation):
            continuation = None
        request: dict[str, Any] = {
            "model": model, "input": _response_input(messages, continuation),
            "store": False,
        }
        if self._uses_v1_endpoint:
            request["include"] = ["reasoning.encrypted_content"]
        audit_request: dict[str, Any] = {"model": model, "temperature": temperature}
        adaptations: list[str] = []
        unsupported = self.capability_resolver.unsupported_parameters_for(model)
        if profile.temperature_mode == "omit" or "temperature" in unsupported:
            adaptations.append(f"omitted temperature for {profile.family}")
        else:
            request["temperature"] = temperature
        if tools:
            # Responses may otherwise make optional tool arguments required during schema normalization.
            request["tools"] = [
                {
                    "type": "function", "name": tool.name, "description": tool.description,
                    "parameters": tool.parameters, "strict": False,
                }
                for tool in tools
            ]
            request["tool_choice"] = "auto"
            if "parallel_tool_calls" not in unsupported:
                request["parallel_tool_calls"] = profile.supports_parallel_tool_calls
                audit_request["parallel_tool_calls"] = profile.supports_parallel_tool_calls
        if options:
            if options.max_output_tokens is not None:
                request["max_output_tokens"] = options.max_output_tokens
                audit_request["max_output_tokens"] = options.max_output_tokens
            if options.response_format:
                request["text"] = {"format": _response_format(options.response_format)}
                audit_request["response_format"] = options.response_format
            if options.reasoning_summary:
                request.setdefault("reasoning", {})["summary"] = options.reasoning_summary
        if effort:
            request.setdefault("reasoning", {})["effort"] = effort
            audit_request["reasoning_effort"] = effort
            if thinking:
                adaptations.append("mapped thinking=enabled to Responses reasoning.effort")

        audit = audit_request_parameters(audit_request, options)
        audit.adaptations = tuple(adaptations)

        def record_request(current_request: dict[str, Any]) -> None:
            effective: dict[str, Any] = {
                key: current_request[key]
                for key in ("model", "temperature", "max_output_tokens", "parallel_tool_calls", "timeout")
                if key in current_request
            }
            reasoning = current_request.get("reasoning") or {}
            if reasoning.get("effort"):
                effective["reasoning_effort"] = reasoning["effort"]
            output_format = (current_request.get("text") or {}).get("format")
            if output_format:
                effective["response_format"] = output_format
            audit.record_effective(effective)

        started_at = time.monotonic()
        attempts = 0

        def count_attempt() -> None:
            nonlocal attempts
            attempts += 1

        def invoke(current_request: dict[str, Any]) -> Any:
            return create_azure_completion(self._get_client().responses, current_request)

        def send(current_request: dict[str, Any]) -> Any:
            return invoke_openai_request_with_adaptive_retry(
                azure_endpoint=self.azure_endpoint,
                invoke=invoke, request=current_request, provider_name="Azure OpenAI Responses",
                logger=logger, capability_resolver=self.capability_resolver,
                on_attempt=count_attempt, on_request=record_request,
                request_timeout_seconds=self.timeout_seconds,
            )

        try:
            response = send(request)
        except BadRequestError as exc:
            fallback = options.response_format_fallback if options else None
            if not (fallback and "text" in request and request["text"]["format"]["type"] != "json_schema" and any(
                marker in str(exc).lower() for marker in ("json_schema", "text.format", "response_format")
            )):
                self._raise_provider_error(exc)
            request["text"] = {"format": _response_format(fallback)}
            audit.adaptations += ("used Responses output format fallback",)
            try:
                response = send(request)
            except Exception as retry_exc:
                self._raise_provider_error(retry_exc)
        except Exception as exc:
            self._raise_provider_error(exc)

        status = getattr(response, "status", None)
        if status not in {"completed", "incomplete"}:
            raise LLMProviderError(kind="response_error", user_message="Azure OpenAI did not return a completed or incomplete response.")
        output = getattr(response, "output", None)
        if not isinstance(output, list):
            raise LLMProviderError(kind="response_error", user_message="Azure OpenAI returned an unusable response.")
        content: list[str] = []
        tool_calls: list[LLMToolCall] = []
        refused = False
        for item in output:
            item_type = getattr(item, "type", None)
            if item_type == "function_call" and status == "completed":
                tool_calls.append(LLMToolCall(
                    id=item.call_id, name=item.name, arguments_json=item.arguments or "{}",
                ))
            elif item_type == "message":
                for part in getattr(item, "content", ()):
                    if getattr(part, "type", None) == "output_text":
                        content.append(part.text)
                    elif getattr(part, "type", None) == "refusal":
                        refused = True
        incomplete = getattr(getattr(response, "incomplete_details", None), "reason", None)
        stop_reason: LLMStopReason = (
            "refusal" if refused or incomplete == "content_filter" else
            "tool_request" if tool_calls else
            "output_truncation" if status == "incomplete" and incomplete == "max_output_tokens" else
            "natural_completion" if status == "completed" else "unknown"
        )
        request_parameters = audit.to_dict(reported_model=getattr(response, "model", None))
        request_parameters["api_style"] = "responses"
        if profile.profile_id:
            request_parameters["model_profile"] = profile.profile_id
        returned_continuation = None
        if tool_calls and not self._uses_v1_endpoint and any(item.type == "reasoning" for item in output):
            raise LLMProviderError(
                kind="configuration_error",
                user_message="Stateless reasoning tool calls require an Azure OpenAI /openai/v1 endpoint.",
            )
        if tool_calls and self._uses_v1_endpoint:
            state = continuation.opaque_state if continuation is not None else None
            prior_segments = state["segments"] if isinstance(state, dict) else []
            returned_continuation = ProviderContinuation(
                adapter_id=_CONTINUATION_ADAPTER, model=model,
                opaque_state={
                    "segments": [
                        *deepcopy(prior_segments),
                        {
                            "output_items": [item.model_dump(mode="json", exclude_none=True) for item in output],
                            "call_ids": [call.id for call in tool_calls],
                        },
                    ],
                },
            )
        return publish_llm_completion(
            LLMCompletionResult(
                content="".join(content), tool_calls=tool_calls, usage=_response_usage(response),
                provider="azure_openai", model_backend="native", model=model,
                provider_request_id=provider_request_id(response),
                duration_seconds=round(time.monotonic() - started_at, 3), provider_attempts=attempts,
                stop_reason=stop_reason, provider_stop_reason=incomplete or status,
                request_parameters=request_parameters,
                continuation=returned_continuation,
            ),
            purpose=_call_purpose(options, default="tool_loop" if tools is not None else "text"),
        )

    def _raise_provider_error(self, exc: Exception) -> Never:
        if isinstance(exc, (ClientAuthenticationError, CredentialUnavailableError)):
            raise LLMProviderError(kind="configuration_error", user_message="The Azure OpenAI Entra identity is unavailable. Check Azure credential configuration.", detail=str(exc)) from exc
        if isinstance(exc, AuthenticationError):
            raise LLMProviderError(kind="configuration_error", user_message="Azure OpenAI rejected the configured identity or credentials.", detail=str(exc)) from exc
        if isinstance(exc, PermissionDeniedError):
            raise LLMProviderError(kind="configuration_error", user_message="Azure OpenAI denied access to the Responses operation. Check the identity's resource permissions.", detail=str(exc)) from exc
        if isinstance(exc, (APIConnectionError, APITimeoutError)):
            raise LLMProviderError(kind="request_error", user_message="The assistant could not reach Azure OpenAI.", detail=str(exc), stop_reason="timeout" if isinstance(exc, APITimeoutError) else "transport_failure") from exc
        if isinstance(exc, RateLimitError):
            raise LLMProviderError(kind="rate_limit_error", user_message="Azure OpenAI rate-limited the request. Wait briefly and try again.", detail=str(exc)) from exc
        if isinstance(exc, (BadRequestError, APIStatusError)):
            reason = provider_rejection_reason(exc)
            raise LLMProviderError(
                kind="context_overflow" if reason == "context_exhaustion" else "request_error",
                user_message="Azure OpenAI rejected the Responses request. Review the model, API version, and payload.",
                detail=str(exc),
                stop_reason=reason,
            ) from exc
        if isinstance(exc, OpenAIError):
            raise LLMProviderError(kind="unexpected_error", user_message="Azure OpenAI failed unexpectedly.", detail=str(exc)) from exc
        if isinstance(exc, LLMProviderError):
            raise exc
        raise LLMProviderError(kind="unexpected_error", user_message="The assistant encountered an unexpected Azure provider failure.", detail=str(exc)) from exc
