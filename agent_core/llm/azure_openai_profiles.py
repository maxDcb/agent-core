"""Model-specific contracts for the native Azure Chat Completions adapter."""

from agent_core.llm.openai_request_policy import OpenAIModelCapabilities

AZURE_DEEPSEEK_V4_PRO = OpenAIModelCapabilities(
    family="deepseek-v4-pro",
    known=True,
    temperature_mode="omit",
    supports_reasoning_effort=True,
    supported_reasoning_efforts=frozenset({"low", "high"}),
    token_limit_parameter="max_completion_tokens",
    profile_id="azure-deepseek-v4-pro",
    thinking_enable_effort="high",
    required_request_parameters=frozenset({"reasoning_effort", "max_completion_tokens"}),
)

AZURE_GPT_5_5 = OpenAIModelCapabilities(
    family="gpt-5.5",
    known=True,
    temperature_mode="omit",
    supports_reasoning_effort=True,
    supported_reasoning_efforts=frozenset({"none", "low", "medium", "high", "xhigh"}),
    token_limit_parameter="max_completion_tokens",
    profile_id="azure-gpt-5.5",
    required_request_parameters=frozenset({"reasoning_effort", "max_completion_tokens"}),
)

AZURE_OPENAI_MODEL_PROFILES = {
    "deepseek-v4-pro": AZURE_DEEPSEEK_V4_PRO,
    "gpt-5.5": AZURE_GPT_5_5,
    "gpt-5.5-2026-04-24": AZURE_GPT_5_5,
}
