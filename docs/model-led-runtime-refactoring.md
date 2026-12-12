# Model-led runtime refactoring

## Baseline

The refactoring starts from `637b92b69b58ce625eb17b1a85da29206e5ab4b6` on `refactor/model-led-agent-runtime`. The previous branch had no commits after the audited revision. The original scientific audit remains in the checkout as the existing untracked file `docs/agent-core-scientific-audit.md`.

On Windows with Python 3.12.10, the offline baseline had 379 passing tests, one failing test, and 28 deselected paid integration cases. Statement-and-branch coverage was 84.41%. The failing public API assertion omitted the newly exported structured investigation runner. Ruff 0.15.21 reported two unsorted imports and mypy 2.2.0 reported an optional state assignment in the same investigation change. The audit's scripted cases describe the mechanism-level baseline.

```powershell
python -m pytest -m "not live_llm" --cov=agent_core --cov-report=term -p no:cacheprovider
python -m ruff check --no-cache agent_core tests examples
python -m mypy --no-incremental agent_core
```

## Implementation plan

1. Correct objective retention, outcome classification, budgets, progress and recovery.
2. Share tool mediation, acceptance, evidence and journaling across public entrypoints.
3. Normalize provider capabilities and physical attempt accounting, and provide a reproducible evaluation harness.
4. Consolidate runtime guarantees around the existing actor loops. Preserve the compatible conversation and headless checkpoint contracts, then document the remaining convergence boundaries.

The refactoring will use synthetic tools and providers for verification. A matched-budget study across real models is a separate evaluation.

## Implemented architecture

The actor chooses actions from the eligible tool catalog and interprets observations. A shared dispatcher parses JSON, checks the declared schema, authorizes the action, admits it against the execution deadline and records the boundary before invoking the tool. Conversation and headless execution use the same context planner, model-call accounting, tool dispatcher, evidence ledger, acceptance protocol and event schema. The headless runner owns explicit phase checkpoints. Conversation owns thread memory and the pending-turn adapter. The native and LangGraph kernels use the same node operations within each entrypoint, with equivalent runtime rules exercised in tests.

```mermaid
flowchart TD
    A["Bind objective, environment, budget and acceptance"] --> B["Project actor context"]
    B --> C["Invoke provider and classify stop reason"]
    C -->|Tool proposal| D["Validate, authorize, reserve and execute"]
    D -->|Pending or ambiguous| E["Save receipt or reconcile with application"]
    D -->|Observation| F["Store artifact and evidence reference"]
    E --> F
    F --> B
    C -->|Candidate| G["Validate shape and obtain semantic verdict"]
    G -->|Actionable rejection within budget| B
    G -->|Terminal outcome| H["Persist outcome and candidate identity"]
    D -.-> J["Append-only journal"]
    F -.-> J
    G -.-> J
```

### Objective and context

A semantic message marker binds the canonical objective independently of the provider role and message position. Structured task payloads protect the objective, constraints, target and task ID while allowing auxiliary context to be projected. Conversation marks the current objective and restores it from the pending record on resume. Application instructions and execution constraints remain mandatory. Plans, derived memory, hypotheses and validation feedback are marked as guidance or observations. Context admission rejects a request when mandatory content cannot fit. Current built-in provider adapters serialize the canonical actor messages into their native roles. The context event records retained and omitted message hashes and the actual context envelope.

The durable evidence source consists of artifact bodies and run-scoped ledger entries. The working context uses recent exchanges, explicitly pinned inputs, and bounded references. The actor can call `agent_core_read_evidence` to find known evidence by ID, tool call, action, scope, kind, status or text. It can then page an artifact body with `agent_core_read_artifact`. Marked payload and old conversation history archives use the existing artifact store. A derived summary may omit a fact without deleting its retained source. Structured supervision tracks canonical action identity and negative observations. An advisory progress signal can prompt a different test, and distinct actions returning the same bytes remain distinguishable.

### Acceptance and lifecycle

`AgentRunResult.status` describes operational state. Read `outcome` for verified success, unverified candidate, partial result, failure, inconclusive result or a request for more input. Read `termination_reason` for the reason a run ended. The `verified` flag requires an accepted deterministic or external verdict attached to the exact submitted content and parsed output. `ok` is a compatibility convenience for a completed candidate. A model critic may guide correction, and an external verifier may certify a candidate independently of an advisory model verdict.

`AcceptancePolicy` binds an application callback, evidential strength and a bounded repair count. It supplies `Candidate` with objective, content, output, contract, run context, evidence IDs and execution-state counters. A rejected candidate can return corrective feedback to the actor for a new tool or reasoning step. Each replacement receives a new bound decision. Schema errors are handled before semantic verification, with bounded structured repair. If an exhausted allowance blocks further work, the runtime can retain a rejected or partial candidate and its diagnostics. Reported model truncation, refusal and required continuation never reach ordinary acceptance as natural completions.

### Tool execution and budgets

`ToolResult` still supports the original `ok`, `content`, `metadata` and pending fields. Tools can additionally report `failure_status`, `error_code` and `retryable`. The common dispatcher differentiates invalid arguments, unknown tools, policy denial, transport-independent execution errors, timeouts, application failures and externally pending work. It records an operation ID derived from run, call and dispatch ordinal. Users can attach a resource revision in result metadata. The runtime owns dispatch and the application owns permissions, execution isolation and any idempotency or compensation contract. Generic failure classification supports actor recovery without automatically repeating a side effect.

- Application caps count attempted application calls admitted to mediation, including rejected arguments and denied requests. Executed tool count is a separate journal measurement. Internal readers have their own accounting, and provider/model budgets cover the calls proposing them. Direct mode applies the stricter of its explicit per-run tool cap and the settings cap. Structured mode applies its spec cap. Conversation investigation uses its selected strategy cap.
- `LLMBudget.max_calls` limits logical calls. The call category distinguishes actor, supervision and validation where a callback routes a model through a budgeted invocation. `max_provider_requests` requires an adapter that can admit each physical request and counts retries separately. Requested and effective parameters and reported usage appear in the request events. Estimated or unknown usage has an explicit provenance. Unreported physical requests remain unknown.
- Input, output and total token limits reserve estimated prompt/completion capacity before a request. Reported use reconciles that reservation. A mismatch can surface after a provider returns. Already-consumed remote tokens cannot be recalled. An enforce-mode overage prevents acceptance as verified.
- `LLMBudget.max_duration_seconds` covers accumulated model invocation time. `deadline_seconds` on `RunOptions` or `StructuredTaskSpec` is an elapsed run deadline and remains in force during pending waits and resume. Admission gates new calls, provider retries and tools before dispatch. Supported providers receive a bounded request timeout. A synchronous callback already executing may finish after its deadline. A late result can be retained without certification.
- Price estimation belongs to benchmarking or the application, using date-stamped pricing and reported accounting. Exact provider billing and separately attributed validation time require integration telemetry when the verifier uses an external service.

### Persistence, telemetry and providers

Conversation isolates explicit nondefault namespaces from legacy unscoped sessions. File-backed sessions use an interprocess fence and revision checks, and release acquired locks even when loading fails. Structured v6 checkpoints remain readable, and v7 records the deadline, operation identity and candidate decision across resume. When a side-effecting operation has no committed result, an application can supply an authoritative reconciliation. A pending receipt continues the same run, leaving already committed calls intact.

`SqliteExecutionJournal` adds atomically ordered, append-only events to the existing snapshot stores. Journal entries correlate objective, context projection, model requests and physical attempts, tool operations, evidence, candidates, acceptance and termination. `replay_execution` reconstructs recorded decisions without calling external code. Default trace snapshots store message classifications, digests and counts. The legacy prompt snapshot can be enabled through `CoreSettings.capture_trace_payloads`. Ledger argument or preview retention is opt-in through `EvidencePolicy`. Its `max_reads_per_run` setting bounds actor lookups across resumed attempts. With `EvidencePolicy(retain_model_responses=True)`, `load_execution_tape` supplies the recorded visible completions and artifact-backed tool observations for a deterministic rerun. Each retained completion has a 32 KiB ceiling. Use a fresh fixture and replay tool adapters that read the original artifact by operation ID. Gaps and unavailable artifacts fail closed. Provider-opaque continuation does not enter the tape. Checkpoint and artifact files may still contain application data needed for replay and resume. Apply local access control and retention to all stores, including old trace files.

Providers declare capabilities through the optional `describe_capabilities` contract. Unknown support is explicit. SDK-backed adapters map applicable stop reasons, capture selected effective parameters and count physical starts before transport. Compatible custom providers can supply adapter-scoped opaque continuation. Runtime traces never decode that state. Switching adapters falls back to canonical messages and evidence. SDK/provider limitations are described in the conformance tests and adapter profile. See [OpenAI API](https://developers.openai.com/api/reference/resources/chat), [Azure OpenAI Chat](https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/azureopenai/chat), and [Anthropic stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons).

### Strategy and component decisions

| Component | Decision |
| --- | --- |
| `StructuredTaskSpec`, `AgentRunService`, artifacts and pending/reconciliation | Retained as integration contracts. Enhanced outcome, evidence, objective and recovery invariants. |
| Raw tool parsing, authorization and dispatch | Consolidated under one dispatcher. Preserved existing registration, schema and policy seams. |
| Model invocation, provider accounting and context projection | Consolidated at the existing budgeted invocation boundary and shared runtime tool catalog. |
| Supervision | Structured investigation remains opt-in. `investigation_plan` and `investigation_review` can be disabled. The default `investigation_reflection="on_stagnation"` intervenes once on a repeated-action streak. Explicit `every_batch` supports reproduction of supervised comparisons, and `disabled` suppresses reflection. |
| Conversation and alternative kernels | Kept the existing thread integration and native/LangGraph adapters. The graph-specific scheduling and persisted continuation formats remain separate. Common guarantees are implemented in shared services. Further removal of controllers requires equivalence evidence for pending conversation, thread memory, and investigation rendering. |
| Legacy named policy rules | Kept for compatibility with existing integrations. Applications can provide their own policy engine. Migration toward tool-specific declaration can be evaluated with application fixtures. |
| Business semantics, advanced search and model routing | Remain integration or experiment responsibilities. The refactoring adds no required workflow scheduler or routing model. |

## Audit remediation matrix

Status applies to the audited defects and stated mechanism. Comparative success effects need model evaluation.

| Audit ID | Original behavior and cause | Remediation and affected surfaces | Regression and status | Remaining limitation |
| --- | --- | --- | --- | --- |
| AC-01 | Returned content and provider error could share success. Schema shape substituted for acceptance in callers. | Explicit outcome, termination reason and candidate-bound acceptance in `run_models`, `acceptance`, direct and structured entrypoints. | `test_terminal_candidate_classification_is_distinct_from_acceptance` and `test_direct_zero_allowance_and_provider_failure`. Fixed. | Domain validation remains application-owned. |
| AC-02 | Direct dispatch used a settings cap and omitted effective call options. | Direct state carries the effective cap and provider options, and persists its run options at pending. Shared call budgets include physical attempts. | `test_direct_zero_allowance_and_provider_failure`, `test_provider_conformance.py`. Fixed. | Capability-aware gates apply to opt-in adapters. |
| AC-03 | A trailing guidance message made the original objective evictable. | Semantic objective, protected fields, old checkpoint restoration, explicit capacity failure. | `test_context_projection.py`, `test_structured_investigation.py`. Fixed. | Provider-specific exact token counting remains adapter-dependent. |
| AC-04 | Review fallback and exhausted attempts could release a rejected candidate as success. | Exact review digest and typed rejected/inconclusive outcomes. Only independent semantic validation sets verified success. | `test_structured_investigation.py`, `test_model_led_runtime.py`. Fixed. | Reviewer judgment remains advisory. |
| AC-05 | Identical output hashes conflated disjoint negative searches. | Action identity incorporates arguments, scope and resource revision where provided. Stagnation triggers advice rather than hard stop. | Five-slot and repeated-action regressions in `test_structured_investigation.py`. Fixed. | Semantic progress still depends on useful observations and validators. |
| AC-06 | Artifact recovery showed narrow viability. | Shared catalog and bounded reader preserve range and corrective feedback. | `test_artifact_read_recovery.py` and `test_context_projection.py`. Preserved. | Historical cases are narrow, with paid comparative testing deferred. |
| AC-07 | Archived or evicted evidence could become inaccessible. | Context admission coordinates reader policy with projection. Run evidence lookup and prior-thread archive references preserve access. | `test_context_projection.py` and `test_execution_journal.py`. Mitigated. | An extremely small window can exclude optional tool schemas. Host lookup still works. |
| AC-08 | Provider normalization lost truncation and optional control details. | Tri-state capability profile, normalized stop reasons, per-attempt telemetry and adapter-scoped continuation contract. | `test_provider_conformance.py` and `test_capacity_stop_never_validates_partial_candidates`. Fixed for tested adapters and cases. | Opaque continuity is opt-in, and cancellation varies. |
| AC-09 | Argument shape and policy path differed by runner. | Shared dispatch, real schema validation, typed observations and operation IDs. | `test_model_led_dispatch.py`. Fixed. | Runtime isolation and idempotency require the host environment. |
| AC-10 | Session load errors could strand locks, with divergent recovery semantics. | Namespace binding, fault-safe locks, stale-write checks, exact dispatch intent and structured reconciliation. | `test_session_repo.py`, `test_run_recovery.py`. Mitigated. | Conversation resumes explicit pending turns. Arbitrary conversation crashes still need host inspection. |
| AC-11 | Trace lookup used different IDs and reported requested knobs as if effective. | Actual thread trace identity, journal record per projection/logical/physical call and effective parameters. | `test_pending_resume_links_namespace_trace_and_retains_redacted_prompt`, provider conformance. Fixed for monitored surfaces. | External adapters can report unknown usage. |
| AC-12 | Supervision added many untested model calls. | Model-led default and structured opt-in trigger policies, plus matched experiment framework. | Selective supervision tests and smoke benchmark. Mitigated. | Conversation investigation presets retain explicit controller behavior. Relative efficacy is unmeasured. |
| AC-13 | Public API/type/lint failures and weak comparative evidence. | Updated public contract tests, quality gates and repeatable synthetic and historical baselines. | Full run and benchmark results below. Fixed for configured offline gates. | Paid repeated trials remain necessary for performance claims. |
| AC-14 | Old checkpoint compatibility and repeated full writes. | v6 read compatibility, v7 explicit candidate/deadline, append-only evidence and event store. | `test_run_recovery.py` and journal tests. Mitigated. | JSON snapshots still replace the full checkpoint at durability boundaries. Versions earlier than v6 remain unsupported. |
| AC-15 | Model-generated memory could be promoted to verified observations. | Separate neutral guidance, source ledger records, durable negative evidence and comparable candidate decisions. | `test_incremental_memory.py`, `test_execution_journal.py`. Mitigated. | Optional prose summaries remain lossy projections. |
| AC-16 | Local trace prompts were retained by default. | Content-free default prompt snapshots and event metadata, with explicit opt-in for sensitive replay material. | Trace and provider conformance tests. Mitigated. | Operational artifact/checkpoint storage retains source data under host policy. |

## Migration guide

Use `result.verified` to authorize downstream automation that requires a demonstrated outcome. A run with `outcome="unverified_result"` can still supply a usable candidate to a human or an independent oracle. Continue reading `status` for lifecycle and `termination_reason` for attribution. Structured forced/rejected results now have accurate nonverified outcomes. Cached legacy runs do not acquire a semantic verdict on upgrade.

Configure `RunOptions.direct(max_tool_calls=0)` for an actor that should not run application tools. The effective direct cap is now honored on retry and resume. A provider integration that cannot count physical requests must omit the hard physical cap or implement the admission contract. Validate every package tool's `parameters` shape before deployment. Valid JSON arrays and invalid shapes are now rejected before policy execution.

The following example uses a synthetic local register. Replace the scripted provider with a deployment adapter for actual use. The validator compares the exact fixture value and requires evidence references.

```python
from pathlib import Path

from agent_core import (
    AcceptancePolicy, AcceptanceResult, AgentRunService, CoreSettings,
    JsonFileRunStore, LLMBudget, RunContext, StructuredTaskSpec,
)
from agent_core.spi import PolicyEngine, ToolRegistry, ToolResult, build_tool_definition

class ReadRegister:
    name = "read_register"
    description = "Read the value in the current register"

    def schema(self):
        return build_tool_definition(
            name=self.name, description=self.description,
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        )

    def execute(self, arguments, context):
        return ToolResult(ok=True, content="42", metadata={"environment_revision": "register-v1"})

def verify(candidate):
    if candidate.content.strip() == "42" and candidate.has_observation(
        "read_register", arguments={}, content="42", environment_revision="register-v1",
    ):
        return AcceptanceResult("accepted", evidence_ids=candidate.evidence_ids)
    return AcceptanceResult("rejected", ("Read the register and submit its exact value.",))

def run(provider, working_directory: Path, *, investigate=False):
    registry = ToolRegistry()
    registry.register(ReadRegister(), independent_read=True)
    service = AgentRunService(
        settings=CoreSettings(artifacts_directory=working_directory / "artifacts"),
        provider=provider, tool_registry=registry, policy_engine=PolicyEngine(),
        run_store=JsonFileRunStore(working_directory / "runs"),
        acceptance=AcceptancePolicy(verify, required_tools=("read_register",), max_repairs=1, version="register-v1"),
    )
    context = RunContext(namespace_id="demo")
    spec = StructuredTaskSpec(
        task_id="read-value", objective="Return the exact register value.",
        system_prompt="Return the value alone.", allowed_tools=["read_register"],
        llm_budget=LLMBudget(max_calls=6), investigation=investigate,
    )
    result = service.execute(spec=spec, context=context)
    page = service.evidence.retrieve(namespace_id="demo", run_id=result.run_id, limit=5)
    return result, page
```

The default branch of the example is the model-led structured execution. Pass `investigate=True` to enable the optional planning and review hooks. Add `StructuredOutputContract` when consumers need a typed object, then check `candidate.output` in the semantic validator. For ordinary conversation create `AgentOrchestrator` from the conversation facade with the same `acceptance=AcceptancePolicy(verify)`, registry and policy. Wrap it in `ConversationAgent` and call `execute_turn(thread_id=..., context=..., user_input=..., options=RunOptions.direct(...))`.

When a tool intentionally returns `ToolResult.pending_result(...)`, store the returned run and pending IDs and call `AgentRunService.resume_pending_tool(spec=..., context=..., run_id=..., pending_id=..., tool_content=...)` on receipt. Use `resume` after interruption, and use `resolve_ambiguous_tool` with an authoritative result if the stored run blocks on an ambiguous effect. Conversation has a corresponding `ConversationAgent.resume` method. Lookup for nondefault thread traces must include the namespace. Legacy unscoped state requires an explicit application migration when assigning it to a new namespace.

Use [benchmark readiness](benchmark_readiness.md) for the external fixture/oracle API, the offline comparison CLI, pinned predecessor driver and interpretation limits.

## Test report and delivery status

| Check | Pre-refactoring | Refactored |
| --- | --- | --- |
| Offline pytest on Windows and Python 3.12.10 | 379 passed, one failed, 28 deselected | 496 passed, 28 deselected |
| Statement-and-branch coverage | 84.41% | 85.85% |
| Ruff for core, tests and examples | Two import-order diagnostics | Passed |
| mypy for core | One assignment error | Passed across 68 source files |
| Pinned-predecessor benchmark smoke | Historical reference `637b92b` | 20 of 20 deterministic oracle passes across five arms |

The final offline suite includes integration coverage for both kernels, isolated namespaces, stale-write protection, pending and ambiguous tool recovery, provider normalization and physical retries, schema and semantic candidate repair, the five-slot search, ledger retrieval under quota, and side-effect-free event and tape replay. The migration example also ran with a scripted provider. The 28 opt-in live tests were excluded. It remains for the subsequent model study to measure task success and resource differences.

| Phase | Delivery |
| --- | --- |
| P0 Runtime correctness | Implemented objective retention, enforceable budgets, typed outcomes, advisory progress, scoped state and recovery guards. |
| P1 Deterministic foundations | Implemented shared dispatch and candidate acceptance, evidence retrieval and ordered journal with opt-in replay tape. |
| P2 Portability and evaluation | Implemented capability and stop profiles, physical request accounting and reproducible paired comparisons against the pinned predecessor. |
| P3 Convergence | Shared the runtime guarantees and made structured supervision optional. Kept entrypoint-specific phase routing and durable snapshot format for compatibility with conversation memory and checkpoint resume. |

Source checkpoints still contain complete snapshots at persisted boundaries. Arbitrary interrupted conversation runs require host inspection. Provider-native handles stay in memory for a compatible actor attempt and the runtime resumes from canonical messages and evidence across process or provider changes. The benchmark can test the value of deeper convergence before replacing those surfaces.

## Final engineering assessment

The refactoring preserved the predictable lifecycle, application tool and policy seams, artifact navigation, and explicit side-effect reconciliation. It replaced duplicated tool mediation and misleading completion semantics, made structured supervisors configurable, and added provenance, replay, provider conformance and repeatable evaluation. The remaining architectural duplication is the entrypoint-specific phase routing and persistence contract. A wholesale convergence would require modeling conversation memory and arbitrary conversation recovery in the same checkpoint transaction. The implemented shared boundaries cover the audited failure mechanisms without rewriting those contracts.

The runtime deterministically protects the objective, validates tool input and enforceable budgets, keeps recoverable evidence and separates verified success from result delivery. Candidate quality, useful planning and whether a model can recover using the available evidence remain model-dependent. The comparative harness makes those effects measurable. No real-model superiority claim follows from the offline trials.
