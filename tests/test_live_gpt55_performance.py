"""Opt-in Azure test with synthetic inputs and a strict physical request cap."""

import json
import os
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

import pytest

from agent_core import (
    AcceptancePolicy,
    AcceptanceResult,
    AgentRunService,
    CoreSettings,
    JsonFileRunStore,
    LLMBudget,
    RunContext,
    StructuredTaskSpec,
)
from agent_core.execution_journal import SqliteExecutionJournal
from agent_core.spi import PolicyEngine, ToolRegistry, build_provider
from examples.benchmark_scaling import ReadNumber
from examples.quickstart import load_dotenv


@pytest.mark.live_llm
@pytest.mark.skipif(not os.getenv("AGENT_CORE_LIVE_READ_MODEL"), reason="Explicit Azure model opt-in required")
@pytest.mark.parametrize("mode", ["standard", "hint", "initial"])
def test_azure_independent_reads(tmp_path, mode):
    model = os.environ["AGENT_CORE_LIVE_READ_MODEL"]
    assert model in {"gpt-5.5", "gpt-5.5-2026-04-24", "gpt-5.4-mini"}
    load_dotenv(Path(".env"))
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    url = urlparse(endpoint)
    if url.scheme != "https" or not (url.hostname or "").endswith((
        ".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com",
    )):
        pytest.fail("The test requires an Azure HTTPS endpoint")
    if os.getenv("AGENT_CORE_LIVE_AZURE_V1") == "1" and url.path in {"", "/"}:
        endpoint = endpoint.rstrip("/") + "/openai/v1/"
    settings = CoreSettings(
        llm_provider="azure_openai", model=model, llm_model_backend="native",
        azure_openai_endpoint=endpoint, azure_openai_api_key=os.environ["AZURE_OPENAI_API_KEY"],
        azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
        llm_timeout_seconds=45, llm_max_output_tokens=1500,
        allowed_read_roots=[], allowed_http_hosts=[], knowledge_base_dir=Path("C:/demo" if os.name == "nt" else "/demo"),
        session_file=tmp_path / "session.json", artifacts_directory=tmp_path / "artifacts",
        base_system_prompt="Use the supplied synthetic cells.",
    )
    values = (17, 23, 31)
    tool = ReadNumber(values)
    registry = ToolRegistry()
    registry.register(tool, independent_read=mode != "standard")
    journal = SqliteExecutionJournal(tmp_path / "events.sqlite3")

    def verify(candidate):
        observed = all(candidate.has_observation(tool.name, arguments={"index": i}, content=str(value))
                       for i, value in enumerate(values))
        return AcceptanceResult("accepted" if observed and candidate.content.strip() == str(sum(values)) else "rejected")

    service = AgentRunService(
        settings=settings, provider=build_provider(settings), tool_registry=registry, policy_engine=PolicyEngine(),
        acceptance=AcceptancePolicy(verify, max_repairs=0, version="sum-v1", required_tools=(tool.name,)),
        run_store=JsonFileRunStore(tmp_path / "runs"), journal=journal,
    )
    spec = StructuredTaskSpec(
        task_id="sum", objective="Sum cells 0, 1 and 2. Return only the integer.",
        system_prompt="Use exactly one reading per cell. Reuse readings if already provided.",
        allowed_tools=[tool.name],
        initial_reads=[(tool.name, {"index": i}) for i in (0, 1, 2, 1)] if mode == "initial" else [],
        max_tool_calls=3, max_iterations=4, reasoning_effort="low", deadline_seconds=90,
        llm_budget=LLMBudget(max_calls=4, max_provider_requests=4, max_total_tokens=12000, max_output_tokens=1500),
    )
    ids = dict(namespace_id="demo", run_id="cells")
    context = RunContext(**ids)
    start = perf_counter()
    result = service.execute(spec=spec, context=context)
    elapsed = round(perf_counter() - start, 3)
    if not result.verified:
        failed = journal.read(**ids, kind="model.failed")
        kinds = [event.payload.get("error_kind") for event in failed]
        attempts = journal.read(**ids, kind="model.attempt_failed")
        errors = [(event.payload.get("status_code"), event.payload.get("error_type")) for event in attempts]
        pytest.fail(f"Unverified run: {result.outcome}, {result.termination_reason}, provider errors {kinds}, {errors}")
    assert service.execute(spec=spec, context=context).verified
    budget = result.metadata["llm_budget_usage"]
    usage = result.to_dict()["usage"]
    events = journal.read(**ids, kind="model.completed")
    assert sorted(tool.reads) == [0, 1, 2]
    assert len(result.llm_calls) == len(events) == budget["calls_completed"] == usage["call_count"]
    assert [c.journal_call_id for c in result.llm_calls] == [event.correlation_id for event in events]
    if mode == "initial":
        assert len(events) == 1
    assert len(journal.read(**ids, kind="model.attempt_started")) == budget["provider_requests_started"]
    reported = result.llm_calls[0].request_parameters["reported_model"]
    assert reported == model or reported.startswith(f"{model}-")
    tokens = [event.payload["usage"] for event in events]
    assert budget["reported_input_tokens"] == usage["reported_input_tokens"] == sum(t["input_tokens"] for t in tokens)
    assert budget["reported_output_tokens"] == usage["reported_output_tokens"] == sum(t["output_tokens"] for t in tokens)
    assert usage["token_usage_complete"] == budget["provider_token_usage_complete"]
    if usage["token_usage_complete"]:
        assert usage["total_tokens"] == sum(t["total_tokens"] for t in tokens) > 0
    print(json.dumps({"mode": mode, "model": reported, "seconds": elapsed, "verified": result.verified,
                      "requests": budget["provider_requests_started"], "usage": usage}))
