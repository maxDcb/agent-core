"""Offline probe for continuation replay and run-store writes. Works on revision 5b39aee too."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_core import (
    AcceptancePolicy,
    AcceptanceResult,
    AgentRunService,
    CoreSettings,
    JsonFileRunStore,
    RunContext,
    StructuredTaskSpec,
)
from agent_core.spi import LLMCompletionResult, PolicyEngine, ToolRegistry


class Store(JsonFileRunStore):
    written = 0

    def _atomic_write(self, path, payload):
        super()._atomic_write(path, payload)
        self.written += path.stat().st_size


class Actor:
    def __init__(self):
        self.sizes = []
        self.leaks = 0

    def complete_with_tools(self, *, messages, **kwargs):
        self.sizes.append(sum(len(m.content) for m in messages))
        self.leaks += int(any("REJECTED-49" in m.content for m in messages))
        return LLMCompletionResult(content="REJECTED-49" if len(self.sizes) == 1 else "OK")


def run(root, length=25):
    actor = Actor()
    store = Store(root / "runs")
    engine = AgentRunService(
        settings=CoreSettings(
            allowed_read_roots=[], allowed_http_hosts=[], allowed_http_methods=[],
            knowledge_base_dir=Path("C:/demo"), session_file=root / "session.json",
            artifacts_directory=root / "artifacts",
        ),
        provider=actor, tool_registry=ToolRegistry(), policy_engine=PolicyEngine(), run_store=store,
        acceptance=AcceptancePolicy(
            lambda c: AcceptanceResult("accepted" if c.content == "OK" else "rejected"), max_repairs=0, version="v1",
        ),
    )
    spec = StructuredTaskSpec(task_id="probe", system_prompt="", objective="Check.", context="a" * 2048)
    context = RunContext(namespace_id="demo")
    result = engine.execute(spec=spec, context=context, run_id="run-00")
    assert result.outcome == "partial_result"
    for index in range(1, length):
        result = engine.continue_run(
            source_run_id=result.run_id, instruction="Recheck.", spec=spec, context=context, run_id=f"run-{index:02}",
        )
        assert result.verified
    return {
        "calls": len(actor.sizes), "requests_with_rejected_text": actor.leaks,
        "message_chars": {i: actor.sizes[i - 1] for i in (1, 2, 5, length)},
        "total_chars": sum(actor.sizes), "run_store_bytes_written": store.written,
    }


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(json.dumps(run(Path(directory)), indent=2))
