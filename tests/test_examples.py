from __future__ import annotations

import importlib.util
from pathlib import Path

from agent_core.llm.base import LLMCompletionResult, LLMTokenUsage

ROOT = Path(__file__).resolve().parents[1]


def load_example(name: str):
    path = ROOT / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quickstart_registry_registers_demo_tools() -> None:
    quickstart = load_example("quickstart")

    registry = quickstart.build_registry()

    assert registry.list_tool_names() == ["echo", "get_current_time"]


def test_quickstart_loads_dotenv_without_overwriting_existing_values(tmp_path, monkeypatch) -> None:
    quickstart = load_example("quickstart")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "OPENAI_API_KEY=from-file",
                "AGENT_CORE_MODEL=demo-model",
                "AGENT_CORE_MEMORY_MODEL='demo-memory-model'",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    monkeypatch.delenv("AGENT_CORE_MODEL", raising=False)
    monkeypatch.delenv("AGENT_CORE_MEMORY_MODEL", raising=False)

    quickstart.load_dotenv(env_file)

    assert quickstart.os.environ["OPENAI_API_KEY"] == "from-env"
    assert quickstart.os.environ["AGENT_CORE_MODEL"] == "demo-model"
    assert quickstart.os.environ["AGENT_CORE_MEMORY_MODEL"] == "demo-memory-model"


def test_quickstart_build_settings_reads_azure_anthropic_env(tmp_path, monkeypatch) -> None:
    quickstart = load_example("quickstart")
    monkeypatch.setenv("LLM_PROVIDER", "azure_anthropic")
    monkeypatch.setenv("AZURE_ANTHROPIC_ENDPOINT", "https://example.services.ai.azure.com/anthropic")
    monkeypatch.setenv("AZURE_ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("AZURE_ANTHROPIC_API_VERSION", raising=False)
    monkeypatch.setenv("AZURE_ANTHROPIC_VERSION", "2023-06-01")
    monkeypatch.setenv("AGENT_CORE_MEMORY_LLM_PROVIDER", "azure_openai")
    monkeypatch.setenv("AGENT_CORE_MEMORY_AZURE_OPENAI_ENDPOINT", "https://memory.openai.azure.com")
    monkeypatch.setenv("AGENT_CORE_MEMORY_AZURE_OPENAI_API_KEY", "memory-key")
    monkeypatch.setenv("AGENT_CORE_MEMORY_AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
    monkeypatch.setenv("AGENT_CORE_LLM_TIMEOUT_SECONDS", "321")
    monkeypatch.setenv("AGENT_CORE_LLM_MAX_OUTPUT_TOKENS", "12345")

    settings = quickstart.build_settings(
        model="claude-opus-4-6",
        memory_model="claude-opus-4-6",
        session_file=tmp_path / "session.json",
    )

    assert settings.llm_provider == "azure_anthropic"
    assert settings.azure_anthropic_endpoint == "https://example.services.ai.azure.com/anthropic"
    assert settings.azure_anthropic_api_key == "test-key"
    assert settings.azure_anthropic_api_version is None
    assert settings.azure_anthropic_version == "2023-06-01"
    assert settings.memory_llm_provider == "azure_openai"
    assert settings.memory_azure_openai_endpoint == "https://memory.openai.azure.com"
    assert settings.memory_azure_openai_api_key == "memory-key"
    assert settings.memory_azure_openai_api_version == "2025-01-01-preview"
    assert settings.llm_timeout_seconds == 321
    assert settings.llm_max_output_tokens == 12345
    assert quickstart.missing_provider_config(settings) == []


def test_quickstart_build_settings_reads_langchain_model_backends(tmp_path, monkeypatch) -> None:
    quickstart = load_example("quickstart")
    monkeypatch.setenv("LLM_PROVIDER", "azure_openai")
    monkeypatch.setenv("AGENT_CORE_MODEL_BACKEND", "langchain")
    monkeypatch.setenv("AGENT_CORE_MEMORY_MODEL_BACKEND", "native")
    monkeypatch.setenv("AGENT_CORE_AGENT_KERNEL_BACKEND", "langgraph")
    monkeypatch.setenv("AGENT_CORE_LANGCHAIN_TRACING_ENABLED", "true")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")

    settings = quickstart.build_settings(
        model="deployment-name",
        memory_model="memory-deployment",
        session_file=tmp_path / "session.json",
    )

    assert settings.llm_model_backend == "langchain"
    assert settings.memory_llm_model_backend == "native"
    assert settings.agent_kernel_backend == "langgraph"
    assert settings.langchain_tracing_enabled is True
    assert quickstart.missing_provider_config(settings) == []


def test_quickstart_accepts_entra_without_api_key(tmp_path, monkeypatch) -> None:
    quickstart = load_example("quickstart")
    monkeypatch.setenv("LLM_PROVIDER", "azure_openai")
    monkeypatch.setenv("AGENT_CORE_MODEL_BACKEND", "native")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/openai/v1")
    monkeypatch.setenv("AZURE_OPENAI_AUTH_MODE", "entra")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)

    settings = quickstart.build_settings(
        model="gpt-5.5", memory_model="gpt-5.5", session_file=tmp_path / "session.json"
    )

    assert settings.azure_openai_auth_mode == "entra"
    assert quickstart.missing_provider_config(settings) == []


def test_quickstart_accepts_versioned_endpoint_with_entra(tmp_path, monkeypatch) -> None:
    quickstart = load_example("quickstart")
    monkeypatch.setenv("LLM_PROVIDER", "azure_openai")
    monkeypatch.setenv("AGENT_CORE_MODEL_BACKEND", "native")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_AUTH_MODE", "entra")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)

    settings = quickstart.build_settings(
        model="gpt-5.5", memory_model="gpt-5.5", session_file=tmp_path / "session.json"
    )

    assert quickstart.missing_provider_config(settings) == []


def test_quickstart_structured_task_compat_check_returns_bool(tmp_path) -> None:
    quickstart = load_example("quickstart")

    class FakeProvider:
        def complete_with_tools(self, **kwargs):
            return LLMCompletionResult(content='{"ok": true, "component": "structured_task"}')

    settings = quickstart.build_settings(
        model="fake-model",
        memory_model="fake-memory-model",
        session_file=tmp_path / "session.json",
    )

    assert quickstart._run_structured_task_check(settings, FakeProvider()) is True


def test_quickstart_plain_chat_check_accepts_typed_completion_result() -> None:
    quickstart = load_example("quickstart")

    class FakeProvider:
        def complete_text(self, **kwargs):
            return LLMCompletionResult(
                content="OK",
                usage=LLMTokenUsage(input_tokens=3, output_tokens=1, total_tokens=4),
            )

    assert quickstart._run_plain_chat_check(FakeProvider(), model="fake-model") is True


def test_quickstart_json_schema_check_accepts_typed_completion_result() -> None:
    quickstart = load_example("quickstart")

    class FakeProvider:
        def complete_text(self, **kwargs):
            return LLMCompletionResult(content='{"ok": true, "mode": "json_schema"}')

    assert quickstart._run_json_schema_check(FakeProvider(), model="fake-model") is True


def test_pending_tool_resume_example_runs(tmp_path) -> None:
    pending_demo = load_example("pending_tool_resume")

    pending_status, final_content = pending_demo.run_demo(tmp_path / "session.json")

    assert pending_status == "pending_tool_result"
    assert final_content == "The external job completed successfully: demo-user"
