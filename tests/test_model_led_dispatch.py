from __future__ import annotations

import time

import pytest

from agent_core.evidence import EVIDENCE_TOOL_NAME
from agent_core.execution_journal import SqliteExecutionJournal, execution_journal_scope
from agent_core.llm_budget import provider_deadline_scope
from agent_core.policy_engine import PolicyEngine
from agent_core.settings import CoreSettings
from agent_core.tool_dispatch import dispatch_tool
from agent_core.tool_registry import ToolRegistry
from agent_core.tools import build_tool_definition
from agent_core.types import AuthorizationResult, ToolResult
from tests.run_helpers import execution_context


class RecordTool:
    name = "record_sample"
    description = "Record a synthetic sample in memory."

    def __init__(self, outcome: ToolResult | Exception | None = None) -> None:
        self.outcome = outcome
        self.arguments: list[dict] = []

    def schema(self):
        return build_tool_definition(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {"sample": {"type": "string"}},
                "required": ["sample"],
                "additionalProperties": False,
            },
        )

    def execute(self, arguments, context):
        self.arguments.append(dict(arguments))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome or ToolResult(ok=True, content="sample recorded")


@pytest.fixture
def local_dispatch(tmp_path):
    context = execution_context(CoreSettings(session_file=tmp_path / "session.json"))
    journal = SqliteExecutionJournal(tmp_path / "events.sqlite")

    def run(tool, arguments_json, *, name=None, policy=None, call_id="sample-call"):
        registry = ToolRegistry()
        registry.register(tool)
        with execution_journal_scope(journal, namespace_id=context.namespace_id, run_id=context.run_id):
            result = dispatch_tool(
                registry=registry,
                policy=policy or PolicyEngine(),
                context=context,
                name=name or tool.name,
                call_id=call_id,
                arguments_json=arguments_json,
            )
        return result, journal.read(namespace_id=context.namespace_id, run_id=context.run_id)

    return run


@pytest.mark.parametrize(
    ("arguments_json", "code"),
    [
        ("{", "invalid_json"),
        ('{"sample":NaN}', "invalid_json"),
        ("[]", "arguments_not_object"),
        ("true", "arguments_not_object"),
        ("null", "arguments_not_object"),
        ("{}", "argument_schema"),
        ('{"sample":3}', "argument_schema"),
        ('{"sample":"value","other":true}', "argument_schema"),
    ],
)
def test_invalid_arguments_are_proposed_but_never_authorized_or_dispatched(local_dispatch, arguments_json, code):
    tool = RecordTool()

    def should_not_authorize(arguments, context):
        pytest.fail("Invalid tool arguments reached policy.")

    result, events = local_dispatch(
        tool, arguments_json, policy=PolicyEngine(validators={tool.name: should_not_authorize}),
    )
    assert result.status == "invalid_arguments"
    assert result.result.error_code == code
    assert not result.executed
    assert tool.arguments == []
    assert [event.kind for event in events] == ["tool.proposed", "tool.completed"]
    assert not events[-1].payload["executed"]


def test_unknown_tool_is_classified_before_registry_dispatch(local_dispatch):
    tool = RecordTool()
    result, events = local_dispatch(tool, '{"sample":"fixture"}', name="unknown")
    assert result.status == "unknown_tool"
    assert result.result.error_code == "unknown_tool"
    assert tool.arguments == []
    assert [event.kind for event in events] == ["tool.proposed", "tool.completed"]


def test_policy_denial_is_a_proposal_with_no_effect(local_dispatch):
    tool = RecordTool()
    checks = []

    def deny(arguments, context):
        checks.append(arguments)
        return AuthorizationResult(False, "fixture rule")

    result, events = local_dispatch(
        tool, '{"sample":"fixture"}', policy=PolicyEngine(validators={tool.name: deny}),
    )
    assert checks == [{"sample": "fixture"}]
    assert result.status == result.result.error_code == "policy_denied"
    assert not result.executed
    assert tool.arguments == []
    assert [event.kind for event in events] == ["tool.proposed", "tool.authorized", "tool.completed"]
    assert events[1].payload["allowed"] is False


def test_preparation_exception_remains_in_band_and_does_not_dispatch(local_dispatch):
    tool = RecordTool()

    def broken_validator(arguments, context):
        raise ValueError("fixture private detail")

    result, events = local_dispatch(
        tool, '{"sample":"fixture"}', policy=PolicyEngine(validators={tool.name: broken_validator}),
    )
    assert result.status == "execution_failed"
    assert result.result.error_code == "authorization_error"
    assert "fixture private detail" not in result.result.content
    assert not result.executed
    assert tool.arguments == []
    assert [event.kind for event in events] == ["tool.proposed", "tool.completed"]


def test_rejected_attempt_and_actual_execution_have_distinct_counts(local_dispatch):
    tool = RecordTool()
    first, _ = local_dispatch(tool, "{}", call_id="invalid")
    second, events = local_dispatch(tool, '{"sample":"fixture"}', call_id="valid")
    assert first.operation_id != second.operation_id
    assert [event.kind for event in events].count("tool.proposed") == 2
    assert [event.kind for event in events].count("tool.started") == 1
    assert tool.arguments == [{"sample": "fixture"}]


def test_pre_dispatch_wall_deadline_blocks_tool_execution(local_dispatch):
    tool = RecordTool()
    with provider_deadline_scope(time.monotonic() - 1):
        result, events = local_dispatch(tool, '{"sample":"fixture"}')
    assert result.status == "timeout"
    assert result.result.error_code == "deadline_exceeded"
    assert result.duration_seconds == 0
    assert not result.executed
    assert tool.arguments == []
    assert "tool.started" not in [event.kind for event in events]


def test_tool_timeout_is_an_executed_attempt_with_a_sanitized_error(local_dispatch):
    tool = RecordTool(TimeoutError("fixture private detail"))
    result, events = local_dispatch(tool, '{"sample":"fixture"}')
    assert result.status == "timeout"
    assert result.result.error_code == "tool_timeout"
    assert "fixture private detail" not in result.result.content
    assert result.executed
    assert tool.arguments == [{"sample": "fixture"}]
    assert [event.kind for event in events] == ["tool.proposed", "tool.authorized", "tool.started", "tool.completed"]
    assert {event.correlation_id for event in events} == {result.operation_id}


@pytest.mark.parametrize(
    ("status", "retryable"),
    [("transient_failure", True), ("permanent_failure", False), ("cancelled", False), ("ambiguous_effect", False)],
)
def test_typed_tool_failures_provide_diagnostics_without_retrying_the_effect(local_dispatch, status, retryable):
    receipt = ToolResult(
        ok=False, content="fixture failure", failure_status=status, error_code="sample_failure", retryable=retryable,
    )
    tool = RecordTool(receipt)
    result, events = local_dispatch(tool, '{"sample":"fixture"}')
    assert result.status == status
    assert result.result is receipt
    assert result.diagnostics()["retryable"] is retryable
    assert result.executed
    assert tool.arguments == [{"sample": "fixture"}]
    assert [event.kind for event in events].count("tool.started") == 1
    assert events[-1].payload["status"] == status
    assert events[-1].payload["retryable"] is retryable
    assert events[-1].payload["error_code"] == "sample_failure"


def test_runtime_tool_is_identified_separately_from_application_effects(local_dispatch):
    tool = RecordTool()
    result, events = local_dispatch(tool, '{"limit": 2}', name=EVIDENCE_TOOL_NAME)
    assert result.status == "ok"
    assert result.executed
    assert result.arguments == {"limit": 2}
    assert tool.arguments == []
    assert [event.kind for event in events] == ["tool.proposed", "tool.started", "evidence.lookup", "tool.completed"]
    assert {event.payload["tool_kind"] for event in events if event.kind.startswith("tool.")} == {"runtime"}
