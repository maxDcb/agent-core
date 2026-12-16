# agent-core

Reusable, domain-agnostic runtime for tool-using LLM agents.

`agent-core` provides the orchestration layer that applications can compose with
their own prompts, tools, policy rules, storage and domain memory. It is meant
to be the generic runtime under an agent application, not a domain-specific
agent package.

Version `0.10.1` is an alpha release. The runtime is usable and tested, but the
public API may still evolve before `1.0.0`.

See the [model-led runtime and migration guide](docs/model-led-runtime-refactoring.md)
for verified outcomes, bounded repair, evidence retrieval and execution replay.
See [benchmark readiness](docs/benchmark_readiness.md) for the offline evaluation harness.

## What It Provides

- Tool-calling assistant loop with pending tool result and resume support
- Three run modes: `direct`, `investigate`, and `deep_investigate`
- Bounded investigation state with auditable facts, gaps, actions and confidence
- Run trace persistence with prompt snapshots, events and compact summaries
- Generic structured task runner for bounded JSON-producing subtasks
- Optional structured investigation runner with a checkpointed plan, after-tool revisions, and final draft critique
- Tool registry and small tool protocol
- Persisted, idempotent autonomous run lifecycle
- Scoped facts, corrections and bounded memory for structured task continuations
- Optional conversation threads and memory lifecycle helpers
- Policy guardrail entry points for tool execution
- Domain hooks for application-specific prompt and memory extensions
- Provider adapters for OpenAI, Azure OpenAI and Azure Anthropic backends
- Exact provider token usage, per-call telemetry and run-level usage summaries
- Optional run-level LLM budgets covering main, reflection, finalization and memory calls
- Optional provider-window context planning with atomic history compaction
- Always-on lossless tool-result artifacts with bounded on-demand rereads
- Provider-enforced JSON Schema contracts for structured task final outputs
- OpenAI/Azure request normalization and adaptive retry handling
- Typed Python package marker (`py.typed`)

## What Stays Outside Core

`agent-core` intentionally does not ship domain-specific prompts, checklists,
tools, reports or integrations. Domain packages should depend on this runtime
and provide their own behavior through:

- application prompts
- `DomainHooks`
- registered tools
- policy rules
- external storage or domain memory

This keeps the repository usable for many application domains instead of
specializing it for one workflow.

## Structured investigations

Set `StructuredTaskSpec(investigation=True)` to select `StructuredInvestigationRunner`
through `AgentRunService`. It uses the same tool registry, policy engine,
artifact store, LLM budget, context planner, output contract, and run store as
the ordinary structured runner. The task specification also accepts
`reasoning_effort` for providers that support it.

The runner synthesizes an initial plan, reflects on stagnation by default
(set `investigation_reflection="every_batch"` to review each completed tool batch),
and critiques the actual final response,
including the provider's JSON contract output when one is required.
These supervisory calls consume the same LLM budget and appear in run call
telemetry. Their compact state is saved in the structured checkpoint and
reintroduced as planning guidance. Model summaries are not promoted to
verified evidence; applications must validate findings against tool output.
If a supervisory synthesis fails, the run retains its usable work and records
the warning in its investigation state. Model-derived planning suggestions are
passed as untrusted data at user priority, never as system instructions. A
final critique can request up to two bounded revisions; the task's normal
iteration, tool, and LLM budgets still apply. Under a strict call budget,
supervision yields capacity to execution and finalization.

## Install

From a tagged Git repository:

```bash
python -m pip install "agent-core @ git+https://github.com/maxDcb/agent-core.git@v0.10.1"
```

For local development:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## Quickstart

The repository includes a minimal working example with two small tools:
`get_current_time` and `echo`.

```bash
python -m venv .venv
.venv/bin/python -m pip install -e .
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`, then run:

```bash
.venv/bin/python examples/quickstart.py
```

Use a custom one-shot prompt:

```bash
.venv/bin/python examples/quickstart.py "Echo hello through the echo tool."
```

Or run a small REPL:

```bash
.venv/bin/python examples/quickstart.py --interactive
```

### Native Azure model profiles

The native Azure adapters select a model profile from the deployment name.
The profiles describe accepted reasoning efforts. Chat Completions uses
`max_completion_tokens`, while Responses uses `max_output_tokens`, for a
budget that includes reasoning and visible output.

| Deployment | Reasoning options | Endpoint |
| --- | --- | --- |
| `gpt-5.5` | `reasoning_effort` accepts `none`, `low`, `medium`, `high`, and `xhigh`. | Azure resource URL or `/openai/v1` base URL. |
| `DeepSeek-V4-Pro` | `reasoning_effort` accepts `low` and `high`. `thinking_mode="enabled"` uses the requested effort or defaults to `high`. | Full Azure Foundry `/openai/v1` base URL. |

Set the base URL in `AZURE_OPENAI_ENDPOINT`. A versioned resource URL uses
`AZURE_OPENAI_API_VERSION`. A full `/openai/v1` base URL selects the v1 client.
Deployments with custom names can bind a profile through the native adapter’s
`OpenAIModelCapabilityResolver` overrides.

For resources that disable API keys, the native adapter supports Microsoft
Entra authentication on both Azure resource URLs and `/openai/v1` endpoints:

```bash
LLM_PROVIDER=azure_openai
AGENT_CORE_MODEL_BACKEND=native
AZURE_OPENAI_AUTH_MODE=entra
AZURE_OPENAI_API_STYLE=responses
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/openai/v1
AGENT_CORE_MODEL=<deployment-name>
```

The host application passes `azure_openai_auth_mode="entra"` through
`CoreSettings` or `LLMProviderConfig`. The adapter uses
`DefaultAzureCredential` and a renewable token provider with the
`https://ai.azure.com/.default` scope for v1 endpoints, or the
`https://cognitiveservices.azure.com/.default` scope for versioned resource
URLs. For local use, sign in with Azure CLI under an identity authorized on
the resource and ensure `az` is on the application's `PATH`. For unattended
execution, configure a managed identity, federated workload identity, or service principal. The selected
identity needs the `Cognitive Services OpenAI User` role. In this mode,
`AZURE_OPENAI_API_KEY` is not required and is never sent. The optional memory
provider inherits the primary authentication mode unless
`memory_azure_openai_auth_mode` overrides it. The LangChain backend currently
supports API key authentication only; choose the native backend for Entra.
See [Microsoft's Entra authentication guide](https://learn.microsoft.com/azure/ai-services/openai/how-to/managed-identity).

In a local development container, install Azure CLI, set
`AZURE_TOKEN_CREDENTIALS=AzureCliCredential`, and mount a writable named volume
at `AZURE_CONFIG_DIR`. Run `az login --use-device-code` inside the container.
For Azure Container Apps, enable a managed identity, grant it the resource
role above, and set `AZURE_TOKEN_CREDENTIALS=ManagedIdentityCredential`.

`azure_openai_api_style` selects `chat_completions` (the default) or `responses`
independently of authentication. The native Responses adapter sends canonical
messages and function call results as stateless Responses input, maps JSON
Schema output to `text.format`, and reports Responses token usage and stop
status. Function tools use `strict=false` so their optional arguments remain
optional; this does not change strict JSON Schema output formats. It requests
`store=false`. Use `/openai/v1` for stateless reasoning
tool calls. This endpoint supports encrypted reasoning output, which the
adapter replays during an active tool continuation. Both API key
and Entra modes remain available. A `/openai/v1` base URL
calls `/openai/v1/responses`; a resource URL with
`AZURE_OPENAI_API_VERSION=2025-04-01-preview` calls the versioned
`/openai/responses` route. Do not configure an operation URL as the base URL.
The optional memory provider can override the style with
`memory_azure_openai_api_style`. LangChain supports Chat Completions only.

On the tested Azure Foundry endpoint, the DeepSeek `thinking` JSON field is
rejected. The native adapter translates `LLMCallOptions(thinking_mode="enabled")`
into Azure's `reasoning_effort` field. This profile supports enabling thinking.
An explicit disable request fails configuration validation. Request telemetry
records the option requested by the caller, the fields sent to Azure and the
model reported by Azure. If Azure rejects a required reasoning option, the
adapter surfaces the error. The reported usage records observed reasoning tokens.

### Azure OpenAI rate limits

After a 429, agent-core pauses new requests to the same Azure endpoint and
deployment across threads and provider instances in the process. Native Chat
Completions, Responses and LangChain share the pause. The resource URL and its
`/openai/v1` form share a key. Other deployments can continue independently.
Requests already in flight can extend the pause, even on their last attempt.

The retry policy prefers `retry-after-ms`, then `Retry-After` in seconds or as
an HTTP date. Without a usable delay, it applies exponential backoff with
jitter. `AGENT_CORE_LLM_RETRY_MAX_DELAY_SECONDS` caps the calculated backoff.
A run whose deadline cannot accommodate the wait stops before sending another
request. Waiting consumes no provider request budget.

Set `AGENT_CORE_LOG_LEVEL=DEBUG` to see the request and token limits, remaining
capacity and reset times returned by Azure. These fields are diagnostic.
There is no proactive quota reservation or coordination across processes.

### Optional LangChain model backend for Azure OpenAI

Azure OpenAI can use LangChain for model invocation while the agent loop,
tools, policies, checkpoints, memory lifecycle, and public provider contract
remain owned by agent-core. The native SDK backend remains the default.

```bash
LLM_PROVIDER=azure_openai
AGENT_CORE_MODEL_BACKEND=langchain
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_API_VERSION=2025-01-01-preview
AGENT_CORE_MODEL=<deployment-name>
AGENT_CORE_MEMORY_MODEL=<deployment-name>

.venv/bin/python examples/quickstart.py --compat-check
```

`AGENT_CORE_MEMORY_MODEL_BACKEND` can override the backend for a dedicated
memory provider. If it is omitted, memory synthesis uses the primary backend;
`native` and `langchain` can therefore be compared without changing the agent
or memory contracts. The LangChain backend currently supports Azure OpenAI
only.

LangSmith tracing is forcibly disabled around LangChain model calls by default,
including when the process inherits `LANGSMITH_TRACING=true`. A host that has
reviewed its data-handling requirements can explicitly opt in with
`AGENT_CORE_LANGCHAIN_TRACING_ENABLED=true`.

Provider telemetry keeps `provider="azure_openai"` stable and records the
implementation separately as `model_backend="native"` or `"langchain"` in
completion records, run results, structured-task checkpoints, and conversation
trace response events.

### Optional LangGraph conversation-agent kernel

The conversation orchestrator can use LangGraph for the internal control flow
of `direct`, `investigate`, and `deep_investigate` turns. This switch is
independent from the model backend: native or LangChain model invocation can be
used with either agent kernel.

```bash
AGENT_CORE_AGENT_KERNEL_BACKEND=langgraph
```

The default remains `native`. LangGraph owns the direct model/tool loop plus the
planning, assistant, tool, reflection/decision, critique, and terminal routes
for investigation modes. The existing controller operations still implement
the domain semantics shared by both kernels. Session persistence, pending-tool
payloads, resume idempotence, budgets, artifacts, traces, and memory commits
remain owned by agent-core. A versioned graph cursor is stored in pending
payloads, while the LangGraph graphs are intentionally compiled without their
own durable checkpointer to avoid two competing state stores.

The same explicit LangSmith privacy boundary applies to graph execution:
tracing stays disabled unless `AGENT_CORE_LANGCHAIN_TRACING_ENABLED=true`, even
if the process inherits `LANGSMITH_TRACING=true`.

See [docs/langgraph_migration.md](docs/langgraph_migration.md) for the state and
transition map, current ownership boundaries, and the remaining full-graph
migration work.

Paid Azure integration tests are excluded from normal test runs. To execute the
same behavioral matrix against both backends:

```bash
AGENT_CORE_RUN_LIVE_LLM_TESTS=1 \
AGENT_CORE_LIVE_LLM_MODEL=gpt-5.4-mini \
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com \
AZURE_OPENAI_API_KEY=... \
.venv/bin/python -m pytest -m live_llm -q -s
```

Use `AGENT_CORE_LIVE_LLM_BACKENDS=native` or `langchain` to test only one
implementation. The live suite covers reasoning and usage metadata, strict JSON
Schema output, a complete tool-result roundtrip, and `StructuredTaskRunner`.
When the LangChain model backend is selected, it also compares native and
LangGraph direct-agent kernels through the full conversation tool loop,
validates pending/resume for both kernels, and runs paired investigation and
deep-investigation scenarios. The extended matrix covers competing-tool
selection, structured final output, initial planning, reflection, decision,
final critique, and final synthesis. Lines prefixed with
`LIVE_KERNEL_EVAL` report per-kernel wall/provider latency, model-call count,
token usage, selected tools, persistence projections, and trace-event paths.
Latency and token deltas are observations rather than pass/fail thresholds;
repeat the paid suite before drawing performance conclusions from them.

See [examples/README.md](examples/README.md) for the pending tool result and
resume example.

For a complete application built on the supported public API, see the official
[maxDcb/agent-core-exemple](https://github.com/maxDcb/agent-core-exemple)
repository.

## Core Concepts

- `RunContext` carries the namespace, run identity, execution scope,
  correlation and caller-owned application context.
- `AgentRunService` executes and persists autonomous headless runs without a
  conversation or session manager.
- `ConversationAgent` optionally adds thread memory and pending-tool resumes.
- `ToolRegistry` stores application tools and exposes model-facing tool
  definitions.
- `PolicyEngine` authorizes tool calls before execution.
- `RunStore` persists run state; `JsonFileRunStore` is the reference
  local filesystem implementation with thread and process execution locks.
- Structured runs persist lossless checkpoints and can resume after process
  interruption without replaying completed tools.
- Ambiguous tool effects fail closed until the host supplies a reconciled
  result.
- `RunOptions` selects the execution mode and investigation budgets.
- `DomainHooks` let applications add domain prompt blocks and memory payloads
  without adding domain logic to the core package.

## Incremental Conversation Memory

Each completed turn records the raw messages, validation verdict and exchange
events before producing a bounded `TurnMemory`. The current `SessionView` is
rebuilt from that journal. Rejected answers remain available for audit and are
withheld from normal replay. The default `memory_synthesis="adaptive"` handles
simple acknowledgements and explicit updates locally. More involved turns use
the configured memory model.

Applications can preserve facts, constraints and open tasks across compaction.

```python
from agent_core import MemoryUpdate, RunOptions

options = RunOptions.direct(memory_updates=(
    MemoryUpdate("participants", "32", action="correct"),
    MemoryUpdate("seats_per_table", "6", kind="constraint"),
))
```

Pass these options to `ConversationAgent.execute_turn`. Active constraints
must all fit within `memory_retrieval_limit` and `memory_retrieval_chars`.
Both runtimes fail before dispatch if they cannot fit. Only declare values
supplied by the user. For independently verified values, return updates from
the validator in `AcceptanceResult`. See [memory and storage](docs/memory_and_artifacts.md)
for conflict resolution, token limits, deferred synthesis and segmented backups.

The turn-memory synthesizer never receives the complete conversation or an
overflow backlog. A synthesis failure commits a deterministic fallback, so it
cannot block the user-visible answer or leave the same historical backlog to be
retried indefinitely. If execution stops after the raw conversation block is
saved but before its memory commit, the next prompt build reconstructs the
missing exchange and turn records without an LLM call.

The prose handoff is best effort. Explicit records survive a missing summary
and remain available to bounded retrieval within their conversation scope.

`CoreSettings.turn_memory_synthesis_prompt` customizes the single post-turn
memory call. `memory_max_turn_input_chars`, `memory_max_handoff_chars`, and
`memory_max_turn_summary_chars` bound its input and prose outputs. The complete
turn journal remains persisted. Later prompts receive the latest compact
handoff and selected records alongside recent history.

For long turns, cumulative controller state and runtime/domain JSON are
projected first. The serialized fixed payload is then measured and its exact
remaining character budget is used for ordered exchange memories, prioritizing
facts, evidence and artifact references, tested actions, hypotheses, risks and
next actions.

Raw history compaction keeps a contiguous suffix of complete turn groups. It
stops at the first older group that does not fit instead of creating holes or
retaining isolated pinned groups. The newest group is always kept, even when it
alone exceeds the soft `max_active_context_tokens` history budget. Configure an
enforced `LLMContextPolicy` when the complete provider request must stay inside
a hard context limit.

Memory journal schema 2 is intentionally breaking while the package is
pre-1.0. Schema 1 memory payloads are ignored; no compatibility parser or
migration path is provided.

Domain packages can implement `DomainHooks.extend_turn_memory_payload()` and
`DomainHooks.turn_memory_guidance()` to add bounded context and prose guidance
without introducing a second memory schema. Headless structured tasks and
application pipelines do not use this conversation journal.

See [docs/memory_and_artifacts.md](docs/memory_and_artifacts.md) for the memory
commit, compaction, recovery and persistence contracts.

## Run Modes

The default mode is `direct`, which preserves the ordinary assistant/tool loop.
For multi-step work, `investigate` and `deep_investigate` add bounded planning,
reflection, decision and optional final critique phases while storing only
auditable artifacts, not raw chain-of-thought.

Investigation modes are conversation modes by default: after the investigation
stops, a dedicated no-tool model call renders the user-visible answer as natural
text from the original request, candidate draft, and auditable state. Empty,
tool-calling, raw-JSON, or failed final responses fall back to the bounded
deterministic state renderer so the conversation still completes. The result
metadata reports `final_response_origin` as `model`, `fallback` or `draft`.
An independent validator can certify a complete draft when rendering is
unavailable. Check `result.verified` before using the answer automatically.

Both APIs accept [`investigation_reflection`](docs/investigation_modes.md).
With independent acceptance, supervised conversations use `adaptive` by
default. Tool failures or repeated evidence can trigger reflection. Without
independent acceptance, conversation keeps `every_batch`. Structured tasks
default to `on_stagnation`.

Planning, reflection, decision and critique phases use internal JSON synthesis.
If a caller needs a structured final answer, pass
`final_output_mode="json_schema"` with a `StructuredOutputContract`; this stays
on its separate provider-enforced and locally validated JSON Schema path.

```python
from agent_core import RunContext, RunOptions

result = conversation_agent.execute_turn(
    thread_id="incident-1",
    context=RunContext(namespace_id="workspace-1", thread_id="incident-1"),
    user_input="Investigate this issue using the available tools.",
    options=RunOptions.investigate(),
)
```

See [docs/investigation_modes.md](docs/investigation_modes.md) for mode details
and metadata returned by completed investigation runs.

## Structured Tasks

`StructuredTaskRunner` runs a bounded tool-using subtask. Without an
`output_contract`, it returns raw text and the caller owns any parsing. With an
`output_contract`, the provider JSON Schema contract is enforced only on the
final no-tool output, after any tool investigation is complete. Providers that
cannot enforce the contract fail the task instead of silently downgrading to
loose JSON mode. Provider enforcement is not trusted as the application
boundary: agent-core also validates the parsed object locally with JSON Schema
Draft 2020-12 and format checking before returning success. The contract schema
itself is checked when `StructuredOutputContract` is constructed.

An invalid structured result fails explicitly. agent-core does not silently
coerce values, remove extra fields, invent missing fields, or retry. Validation
metadata contains the contract name, validation phase, validator, instance
path, schema path, and a safe message; payload values are excluded so secrets
are not copied into diagnostics. The original raw completion remains available
on the failed task result for controlled recovery or audit by the caller.

```python
from agent_core import StructuredOutputContract, StructuredTaskSpec

spec = StructuredTaskSpec(
    task_id="workspace_summary",
    system_prompt="Return JSON only.",
    objective="Summarize the provided workspace context.",
    allowed_tools=["search_code"],
    output_contract=StructuredOutputContract(
        name="workspace_summary",
        strict=True,
        schema={
            "type": "object",
            "required": ["summary"],
            "additionalProperties": False,
            "properties": {"summary": {"type": "string"}},
        },
    ),
)

from pathlib import Path
from agent_core import AgentRunService, JsonFileRunStore, RunContext

service = AgentRunService(
    settings=settings,
    provider=provider,
    tool_registry=tool_registry,
    policy_engine=policy_engine,
    run_store=JsonFileRunStore(Path(".agent-core/runs")),
)
result = service.execute(
    spec=spec,
    context=RunContext(namespace_id="workspace-1", parent_id="job-1"),
)
```

Structured tools may also return `ToolResult.pending_result(...)`. In that
case `execute()` returns a persisted `pending` run without keeping a worker
active. The host keeps the external correlation ID from the tool metadata and
injects the eventual result with:

```python
completed = service.resume_pending_tool(
    spec=spec,
    context=context,
    run_id=pending.run_id,
    pending_id=pending.metadata["pending_id"],
    tool_content="external result",
    ok=True,
)
```

The same pending result can be read after process restart. Repeating
`resume_pending_tool()` after completion returns the stored result without
executing the tool again. A tool interrupted before it returned `pending`
still uses the existing ambiguous-effect recovery path.

### Memory for autonomous tasks

Each structured task has its own checkpointed memory, including tasks without
a thread. Only `continue_run()` inherits memory. A new `execute()` starts
independently even under the same parent. The ordinary and investigation
runners use the same `MemoryUpdate` type as conversations.

```python
from dataclasses import replace
from agent_core import MemoryUpdate, RunContext, StructuredTaskSpec

context = RunContext(namespace_id="workshop", application_context={"environment_revision": "v1"})
spec = StructuredTaskSpec(
    task_id="seating", system_prompt="Use the supplied constraints.",
    objective="Calculate the number of tables.",
    memory_updates=(MemoryUpdate("participants", "24"), MemoryUpdate("seats_per_table", "6", kind="constraint")),
)
first = service.execute(spec=spec, context=context)
revised = service.continue_run(
    source_run_id=first.run_id, instruction="Recalculate after the attendance correction.",
    spec=replace(spec, memory_updates=(MemoryUpdate("participants", "32", action="correct"),)),
    context=context,
)
```

The default `memory_action="local"` adds no model call. Set it to `"auto"`
to follow `CoreSettings.memory_synthesis` or `"synthesize"` to request a
bounded handoff. Rejected and incomplete candidates stay out of subsequent
prompts. Only independent validation can publish verified facts through
`AcceptanceResult.memory_updates`. See [task memory](docs/memory_and_artifacts.md#autonomous-task-memory)
for replay limits, deferred work and recovery.

## Verify a task and group independent reads

Use `result.verified` as the success criterion for automated consumers. A valid
schema and a model critique alone cannot certify an answer. Pass an
`AcceptancePolicy` to `AgentRunService`, `StructuredTaskRunner` or
`AgentOrchestrator`. The application owns the expected value and validation rules.
This example assumes a read-only `read_number` tool and a trusted test fixture.

```python
from agent_core import AcceptancePolicy, AcceptanceResult, StructuredTaskSpec

expected = (17, 23, 31)

def verify_sum(candidate):
    observed = all(
        candidate.has_observation("read_number", arguments={"index": i}, content=str(value))
        for i, value in enumerate(expected)
    )
    correct = candidate.content.strip() == str(sum(expected))
    return AcceptanceResult("accepted" if observed and correct else "rejected")

policy = AcceptancePolicy(verify_sum, required_tools=("read_number",), version="sum-v1")
tool_registry.register(reader, independent_read=True)
spec = StructuredTaskSpec(
    task_id="sum", system_prompt="Return only the integer.", objective="Sum cells 0 to 2.",
    allowed_tools=["read_number"], max_tool_calls=3,
    initial_reads=[("read_number", {"index": i}) for i in range(3)],
)
service = AgentRunService(
    settings=settings, provider=provider, tool_registry=tool_registry, policy_engine=policy_engine,
    run_store=JsonFileRunStore(Path(".agent-core/runs")), acceptance=policy,
)
result = service.execute(spec=spec, context=RunContext(namespace_id="cells"))
if not result.verified:
    raise RuntimeError(f"Unverified task outcome {result.outcome}")
```

- `required_tools` checks for successful observations before validation. Check the
  actual arguments, returned content and optional environment revision in the callback.
  `candidate.observations` includes failures for diagnostics. `evidence_ids` only
  lists successful tool observations in the recent window of up to 100 records.
- Change `version` when validator semantics change. The runtime cannot infer changes
  inside a callback. Use a new run ID for a different policy, task or conversation options.
- Register only side-effect-free reads as independent. This hints to the model that
  it can request several reads in a turn. If all arguments are already known,
  `initial_reads` deduplicates identical requests and performs the ordered batch before
  the first actor call. Each request still passes schema, policy, budget and recovery
  checks. Dependent reads remain model-driven. See [the runnable example](examples/benchmark_scaling.py).
- The SQLite journal defaults to WAL with full synchronization and one connection
  per execution scope and thread. Use `SqliteExecutionJournal(path, wal=False)` for a
  rollback journal. Switch modes while the database is idle.
- `JsonFileRunStore` shares immutable pages of 16 facts across structured runs
  in the same namespace, including pending and terminal runs. Read through
  `load()` or `list()`. Back up the entire namespace including `facts/`.
  Use `incremental=False` for new writes that need self-contained snapshots.

## Run-Level LLM Budgets

`LLMBudget` applies one shared budget to every model call made by a run,
including assistant steps, internal investigation synthesis, finalization and
post-turn memory refresh. No budget is applied unless one is configured, so
existing integrations preserve their current behavior.

Set a default on `CoreSettings`, or override it for one conversation or
structured task through `RunOptions.llm_budget` or
`StructuredTaskSpec.llm_budget`:

```python
from agent_core import LLMBudget, RunOptions

budget = LLMBudget(
    max_calls=12,
    max_input_tokens=80_000,
    max_output_tokens=12_000,
    max_total_tokens=90_000,
    max_duration_seconds=180,
    mode="enforce",
)

options = RunOptions.investigate(llm_budget=budget)
```

`mode="observe"` records limit violations without blocking calls or changing
provider output limits. In enforcement mode, a call that would exceed the call,
input-token, total-token or cumulative provider-call-duration limit is rejected
before provider invocation. The duration limit is checked between calls; it
does not cancel a provider request already in flight. The controller also caps
the provider's per-call maximum output to the remaining output/total budget
when the provider accepts call options.

Completed and pending results expose `llm_budget` and `llm_budget_usage` in
their metadata. Pending conversation state and structured-task checkpoints
persist the same usage so resume cannot reset a budget. Exact provider token
usage replaces pre-call estimates when available; otherwise the controller
retains its conservative estimate.

`result.llm_calls` counts admitted invocations, including failures and memory calls.
Each record has a sequential `call_id`, a `failed` flag and an optional `journal_call_id`
matching model events by correlation ID. Rejections before invocation have no call
record. A provider may publish a completion or simply return it. The runtime
records it once. Check `result.to_dict()["usage"]["token_usage_complete"]` before
using exact totals. Missing usage, retries and unmatched budget reservations can
leave totals unknown. Partial counts remain available in `reported_input_tokens`
and `reported_output_tokens`. For instrumented transports inspect
`provider_requests_started` and `provider_token_usage_complete` in the budget metadata.

## Provider-Window Context Planning

`LLMContextPolicy` plans the complete provider input immediately before every
LLM call. Unlike history-only compaction, it counts system prompts, conversation
messages, tool definitions and structured response schemas, then reserves room
for the model output and a safety margin.

Set a default on `CoreSettings`, or override it through
`RunOptions.llm_context_policy` or `StructuredTaskSpec.llm_context_policy`:

```python
from agent_core import LLMContextPolicy, RunOptions

context_policy = LLMContextPolicy(
    max_context_tokens=128_000,
    reserved_output_tokens=8_192,
    safety_margin_tokens=512,
    mode="enforce",
)

options = RunOptions.investigate(llm_context_policy=context_policy)
```

Conversation and structured tasks use the same admission policy. The provider
receives a projected copy; the complete transcript remains available for audit
and checkpoint resume. Large runtime state payloads receive a bounded view and
an exact source artifact reference. When older exchanges must leave the prompt,
their full transcript is archived with bounded tool-data excerpts and explicit
uncertainty. No extra model call is needed to create these projections.

System instructions, the current user request, and the latest exchange remain
mandatory during execution. Tool calls stay paired with their responses. A
no-tool finalization may also archive the latest exchange to return a supported
partial answer. Before delivering an artifact page, the runtime verifies both
the continuation and its actual finalization envelope, including the output
schema and output reserve. Reads shrink to fit; exhausted context or read budgets
stop further tools and lead to finalization in both conversation and structured
tasks. Runtime payloads in investigation reflection, decision, critique and final
rendering use the same projection.

Fixed instructions, live requests and provider schemas are never silently
truncated. If these cannot fit even after projection, `LLMContextOverflowError`
still rejects the call before provider invocation. `mode="observe"` records the
overflow without compacting runtime payloads or archiving exchanges.

Results expose `llm_context_policy` and `llm_context_usage`; pending turns and
structured checkpoints persist the same planner usage across resume. Token
planning uses a deterministic character heuristic, so the safety margin should
cover tokenizer variance. Output reservation is provider-enforced only when
the provider supports `LLMCallOptions.max_output_tokens`.

## Lossless Tool-Result Artifacts

Every application-tool result is stored outside the transcript, including
pending, failed, denied and budget-exhausted results.
The model always receives an `artifact_result` envelope: a small result is
`complete`, a large result is a bounded `preview`, and an older result that has
left the hot context is a `reference`. The runtime exposes
`agent_core_read_artifact` after at least one readable artifact exists so the
model can continue reading bounded chunks on demand.

```python
from pathlib import Path

from agent_core import CoreSettings, ToolArtifactPolicy

settings = CoreSettings(
    artifacts_directory=Path("./artifacts"),
    tool_artifact_policy=ToolArtifactPolicy(
        hot_context_bytes=64 * 1024,
        max_complete_result_bytes=32 * 1024,
        preview_bytes=4 * 1024,
        max_read_bytes=16 * 1024,
        max_reads_per_run=20,
        max_total_read_bytes=256 * 1024,
    ),
)
```

The policy can also be overridden with `RunOptions.tool_artifact_policy` or
`StructuredTaskSpec.tool_artifact_policy`. `JsonFileArtifactStore` is the
default; hosts may inject an `ArtifactStore` into `AgentRunService` or
`AgentOrchestrator` for remote or transactional storage. Artifact reads are
namespace-scoped, never accept a filesystem path, have their own call/byte
limits, and do not consume the application tool-call budget. Continue a
`preview` from its `next_offset`; subsequent `artifact_chunk` responses provide
another `next_offset` and an `eof` flag. Pending conversation state schema
version 2 and structured checkpoint schema versions 6–8 persist `artifact_result`
references and artifact usage rather than copying the full result.

Artifact storage is always enabled. `JsonFileArtifactStore` stores plaintext
UTF-8 files and is intended for trusted local deployments; production hosts
handling credentials or browser session data should inject an encrypted store
with explicit access control and retention.

See [docs/artifact_navigation.md](docs/artifact_navigation.md) for bounded JSON
selection, literal search, continuation cursors, and recoverable reading errors.

See [docs/memory_and_artifacts.md](docs/memory_and_artifacts.md) for the envelope
schema, projection rules, read limits and custom-store contract.

## Pending Tool Result Flow

Tools that need an external asynchronous result can return:

```python
from agent_core.spi import ToolResult

return ToolResult.pending_result(
    "Waiting for command output.",
    metadata={"command_id": "cmd-123"},
)
```

The application stores the returned `pending_id`, then resumes the turn when the
external result arrives:

```python
completed = conversation_agent.resume(
    namespace_id="workspace-1",
    run_id=pending.run_id,
    pending_id=pending.metadata["pending_id"],
    tool_content="command output",
)
```

## Minimal Integration Pattern

1. Build `CoreSettings` from your application config.
2. Create a `BaseLLMProvider` implementation or configure a bundled provider
   through the factories exported by `agent_core.spi`.
3. Register tools in `ToolRegistry`.
4. Instantiate a `RunStore` and `PolicyEngine`.
5. Build `AgentRunService` and execute a `StructuredTaskSpec` with an explicit
   `RunContext`.
6. Only if conversation is needed, add `SessionManager`, `AgentOrchestrator`
   and `ConversationAgent`.

See [docs/run_architecture.md](docs/run_architecture.md) for identifier,
context, idempotence and pipeline ownership rules.

To give a completed structured run a new instruction, call
`AgentRunService.continue_run(source_run_id=..., instruction=..., spec=...,
context=..., run_id=...)`. The continuation is a new run linked to its source;
`resume()` remains reserved for recovery of an interrupted run. The caller
chooses the continuation's tools and budget; its namespace, parent, thread,
and execution scope must match the source run.

## Public API

The supported API is intentionally split by responsibility. The package root
contains the autonomous run engine:

```python
from agent_core import (
    AgentRunResult,
    AgentRunService,
    AgentRunState,
    AgentRunMode,
    ArtifactChunk,
    ArtifactResultEnvelope,
    ArtifactStore,
    CoreSettings,
    ExecutionContext,
    ExecutionScope,
    JsonFileArtifactStore,
    JsonFileRunStore,
    LLMBudget,
    LLMBudgetExceededError,
    LLMBudgetUsage,
    LLMContextOverflowError,
    LLMContextPlan,
    LLMContextPolicy,
    LLMContextUsage,
    MemoryUpdate,
    RunContext,
    RunOptions,
    RunStore,
    StructuredOutputContract,
    StructuredTaskResult,
    StructuredTaskRunner,
    StructuredTaskSpec,
    ToolArtifactDescriptor,
    ToolArtifactPolicy,
    ToolArtifactUsage,
)
```

Provider, policy, domain and tool extension contracts live in `agent_core.spi`:

```python
from agent_core.spi import (
    BaseLLMProvider,
    DomainHooks,
    LLMProviderError,
    PolicyEngine,
    ToolRegistry,
    ToolResult,
    build_tool_definition,
)
```

Conversation and session support is optional and imported separately:

```python
from agent_core.conversation import (
    AgentOrchestrator,
    ConversationAgent,
    SessionManager,
    SessionRepository,
)
from agent_core.observability import RunTrace, configure_logging, get_logger
```

Only names exported by these four facades are covered by the public compatibility
contract. Direct imports from other `agent_core.*` modules are implementation
dependencies and may change without notice.

See [docs/public_api.md](docs/public_api.md) for the ownership and compatibility
rules of each facade.

## Development Checks

```bash
.venv/bin/python -m ruff check agent_core tests examples
.venv/bin/python -m mypy agent_core
.venv/bin/python -m pytest
.venv/bin/python -m pytest --cov=agent_core --cov-report=term
.venv/bin/python -m build
```

The coverage configuration measures branches and enforces a ratchetable global
minimum. Deterministic fault-injection tests use the `chaos` marker and can be
run separately with `python -m pytest -m chaos`. Property-based resilience
tests are part of the normal suite; longer diagnostic runs are scheduled in CI.

## Repository Scope

This repository should stay focused on the generic runtime. Domain packages
should depend on it instead of adding their prompts, tools or reporting logic
here.
