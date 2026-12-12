from dataclasses import replace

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
from agent_core.execution_context import ExecutionContext
from agent_core.spi import PolicyEngine, ToolRegistry, ToolResult
from agent_core.types import AuthorizationResult
from examples.benchmark_scaling import Actor, ReadNumber
from tests.test_model_led_runtime import FixtureProvider, LLMCompletionResult

CONTEXT = RunContext(namespace_id="test", run_id="cells", application_context={"environment_revision": "rev1"})


def verify(candidate):
    if candidate.content != "42" or len(candidate.evidence_ids) != 3:
        return AcceptanceResult("rejected")
    for index, value in enumerate([10, 12, 20]):
        if not candidate.has_observation(
            "read_number", arguments={"index": index}, content=str(value), environment_revision="rev1",
        ):
            return AcceptanceResult("rejected")
    assert not candidate.has_observation("read_number", arguments={"index": 1}, content="20")
    assert not candidate.has_observation("read_number", environment_revision="rev2")
    return AcceptanceResult("accepted", evidence_ids=candidate.evidence_ids)


def setup_case(path, backend="native", *, independent=True, reader=None, provider=None, version="v1"):
    reader = reader or ReadNumber([10, 12, 20])
    tools = ToolRegistry()
    tools.register(reader, independent_read=independent)
    settings = CoreSettings(
        session_file=path / "session.json", artifacts_directory=path / "artifacts", agent_kernel_backend=backend,
    )
    service = AgentRunService(
        settings=settings, provider=provider or Actor(3, 1), tool_registry=tools, policy_engine=PolicyEngine(),
        run_store=JsonFileRunStore(path / "runs"),
        acceptance=AcceptancePolicy(verify, required_tools=(reader.name,), max_repairs=0, version=version),
    )
    spec = StructuredTaskSpec(
        task_id="sum", system_prompt="", objective="Read and sum.", allowed_tools=[reader.name],
        initial_reads=[(reader.name, {"index": i}) for i in [0, 1, 0, 2]],
        max_tool_calls=3, max_iterations=1, llm_budget=LLMBudget(max_calls=1),
    )
    return service, reader, spec


@pytest.mark.parametrize("backend", ["native", "langgraph"])
@pytest.mark.parametrize("standalone", [False, True])
def test_prepared_reads_spend_one_iteration_and_require_proof(tmp_path, backend, standalone):
    service, reader, spec = setup_case(tmp_path, backend)
    assert len(spec.initial_reads) == 3
    assert spec.fingerprint() != replace(spec, initial_reads=[]).fingerprint()
    if standalone:
        context = ExecutionContext.from_run_context(context=CONTEXT, settings=service.settings)
        result = service.executor.run(spec=spec, context=context)
    else:
        result = service.execute(spec=spec, context=CONTEXT)
        assert service.execute(spec=spec, context=CONTEXT).verified
    assert reader.reads == [0, 1, 2]
    assert result.verified and result.to_dict()["verified"]
    assert result.tool_calls_used == 3
    assert result.iterations == len(result.llm_calls) == 1
    assert result.llm_calls[0].purpose == "structured_tool_loop"
    result.raw_content = "41"
    assert not result.verified


def test_initial_reads_require_explicit_permission_and_capacity(tmp_path):
    service, reader, spec = setup_case(tmp_path, independent=False)
    with pytest.raises(ValueError, match="max_tool_calls"):
        replace(spec, max_tool_calls=2)
    with pytest.raises(ValueError, match="allowed tool"):
        replace(spec, allowed_tools=[])
    with pytest.raises(ValueError):
        replace(spec, initial_reads=[(reader.name, {"index": float("nan")})])
    result = service.execute(spec=spec, context=CONTEXT)
    assert not result.verified and not result.llm_calls and not reader.reads
    tools = ToolRegistry()
    tools.register(reader, independent_read=True)
    assert "Group independent" in tools.build_subset([reader.name]).get_tool_specs()[0].description
    tools.register(reader)
    assert not tools.is_independent_read(reader.name)
    assert tools.get_tool_specs()[0].description == reader.description


@pytest.mark.parametrize("denied", [True, False])
def test_initial_reads_still_pass_mediation(tmp_path, denied):
    provider = FixtureProvider(LLMCompletionResult(content="42"))
    service, reader, spec = setup_case(tmp_path, provider=provider)
    if denied:
        service.executor.policy_engine.register_validator(reader.name, lambda *_: AuthorizationResult(False, "no"))
    else:
        spec = replace(spec, initial_reads=[(reader.name, {"index": -1})])
    result = service.execute(spec=spec, context=CONTEXT)
    assert result.tool_history[0]["status"] == ("policy_denied" if denied else "invalid_arguments")
    assert not reader.reads and not result.verified
    assert result.metadata["acceptance"]["missing_tools"] == [reader.name]
    assert not result.metadata["acceptance"]["validator_invoked"]
    assert result.metadata["acceptance"]["evidence_ids"] == []


@pytest.mark.parametrize("backend", ["native", "langgraph"])
def test_resuming_prepared_batch_preserves_cursor_and_policy(tmp_path, backend):
    class PendingRead(ReadNumber):
        def execute(self, arguments, context):
            if arguments["index"] == 1:
                self.reads.append(1)
                return ToolResult.pending_result("Waiting", pending_id="pending-one")
            return super().execute(arguments, context)

    reader = PendingRead([10, 12, 20])
    service, _, spec = setup_case(tmp_path, backend, reader=reader)
    pending = service.execute(spec=spec, context=CONTEXT)
    assert pending.status == "pending" and not pending.verified and reader.reads == [0, 1]
    args = dict(spec=spec, context=CONTEXT, run_id="cells", pending_id="pending-one", tool_content="12")
    changed, _, _ = setup_case(tmp_path, backend, reader=reader, version="v2")
    with pytest.raises(ValueError, match="acceptance policy"):
        changed.resume_pending_tool(**args)
    resumed, _, _ = setup_case(tmp_path, backend, reader=reader)
    result = resumed.resume_pending_tool(**args)
    assert result.verified and reader.reads == [0, 1, 2]
    assert result.tool_calls_used == 3 and len(result.llm_calls) == 1
    with pytest.raises(ValueError, match="acceptance policy"):
        changed.execute(spec=spec, context=CONTEXT)
    assert not list((tmp_path / "runs").rglob("history-*.json"))


def test_continuation_repeats_only_newly_requested_observations(tmp_path):
    provider = FixtureProvider(LLMCompletionResult(content="42"), LLMCompletionResult(content="42"))
    service, reader, spec = setup_case(tmp_path, provider=provider)
    first = service.execute(spec=spec, context=CONTEXT)
    second = service.continue_run(
        spec=spec, context=CONTEXT, run_id="new", source_run_id="cells", instruction="Check again.",
    )
    assert first.verified and second.verified
    assert reader.reads == [0, 1, 2] * 2
    assert not set(first.metadata["acceptance"]["evidence_ids"]) & set(second.metadata["acceptance"]["evidence_ids"])
    ids = [message.tool_call_id for message in provider.requests[-1] if message.role == "tool"]
    assert len(set(ids)) == len(ids) == 6
