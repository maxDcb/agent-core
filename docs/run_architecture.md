# Run-first architecture

`agent-core` is a run engine. A run is the durable unit of execution; a
conversation is an optional adapter that groups turns in a thread.

## Identifiers

- `namespace_id` partitions application data and agent runs. Its meaning is
  caller-owned (workspace, assessment, tenant, etc.).
- `run_id` identifies exactly one technical execution. It is mandatory before
  a tool can execute.
- `parent_id` links a run to an application aggregate such as a job.
- `thread_id` is present only for conversational runs.

The core never interprets `parent_id` or values in `correlation`.
The execution journal exposes `purge_namespace(namespace_id=...)` for an
application's explicit retention action. The runtime owns the journal schema
and deletion transaction; the caller owns the decision to purge a namespace.

## Context contract

`RunContext` separates four concerns that were previously easy to conflate:

- `scope`: enforceable filesystem and HTTP boundaries;
- `correlation`: operational identifiers such as phase and attempt;
- `application_context`: domain configuration visible to tools;
- `thread_id`: optional conversation memory selection.

`ExecutionContext` is derived from a bound `RunContext`. Tools receive
`namespace_id`, `run_id`, the effective scope, correlation and application
context. They do not receive conversation storage or mutable session state.

## Headless runs

`AgentRunService` executes a `StructuredTaskSpec` without a session manager. It
persists `AgentRunState` before execution and its terminal `AgentRunResult`
after execution. Repeating a completed or failed `run_id` with the identical
request returns the stored result and never replays tools. Rebinding a run id
to another specification or context is rejected.

During execution, the structured runner persists a lossless, versioned
checkpoint before each provider request, before and after every tool call, and
after receiving the final provider response. The checkpoint contains the exact
transcript, counters, tool cursor, tool history and a fingerprint of the task
specification. `AgentRunService.resume()` continues a non-terminal run from
that checkpoint. A changed specification is rejected.

`AgentRunService.continue_run()` starts a new, linked structured run after a
completed run. It rebuilds the system, task and scope prompts, selects
applicable records and a bounded history from the immediate source, then
appends the protected new instruction. Each run keeps its own complete
execution transcript. The source result remains terminal and immutable.
An optional deferred synthesis can refine its checkpointed handoff.

The new run has its own budget, tool-call counters, repair allowance and
evidence. The source and continuation share a namespace, application parent,
thread and execution scope. The caller selects the tools and validates
instructions proposed by other agents. Repeating the same continuation run
ID with the same instruction and specification returns its stored result.
Changing either is rejected. See [autonomous task memory](memory_and_artifacts.md#autonomous-task-memory)
for the validation, revision and policy filters.

Every successful provider response also contributes a typed `LLMCallRecord`.
OpenAI, Azure OpenAI and Azure Anthropic usage fields are normalized without
estimating missing values. Calls and token usage are persisted at the same
checkpoint boundary as the response, then exposed on `AgentRunResult` with an
aggregate usage summary. Exact totals are `null` whenever any call lacks
provider usage; partial reported totals remain available separately. Cached
input and reasoning-token details are retained when the provider exposes them.

When configured, one `LLMBudget` controller spans every LLM call in the run,
including internal synthesis and post-turn memory calls. It accounts before a
request, reconciles estimates with provider usage after the response, and
persists its usage in pending conversation payloads or structured checkpoints.
`observe` mode reports violations without altering execution; `enforce` mode
rejects the next request before provider invocation. A resumed run restores the
previous counters instead of receiving a fresh budget. The duration counter is
the cumulative time spent in provider calls and is enforced between calls; it
does not interrupt a request already in flight.

An optional `LLMContextPolicy` is evaluated before the run-level budget for
every provider call. The planner measures the complete request envelope:
messages, tool definitions and structured response schema. It subtracts the
configured output reserve and safety margin from the provider context window,
then removes only complete historical message groups until the request fits.
`context_projection.prepare_llm_context` is the shared boundary for direct,
investigation, structured-task and synthesis calls. It produces a separate
provider view, so planning cannot remove exchanges from resumable checkpoints.
Large runtime payloads and omitted exchanges are stored through the existing
run-scoped artifact store. Bounded excerpts retain their labels and source
references and omitted counts, explicitly mark incomplete data, and never
establish findings by themselves. Tool excerpts stay in an assistant data message
and are never promoted to system instructions. Tool-less synthesis receives an
operational view retaining old and recent facts, open hypotheses and gaps, with
source identifiers and a warning that retrieval is unavailable. The deterministic projection does not rewrite the full controller
state or the persisted transcript.

Context archives reuse immutable 4096-character parts through the existing
artifact store. The file store hides its ordered part manifests behind a single
logical artifact: ordinary raw reads and structured navigation expose the exact
original source, with the usual byte pagination and budgets. Content-addressed
reuse is scoped to namespace, run and tool, and survives checkpoint resume.
This avoids repeatedly writing full growing transcript/state prefixes. The
small manifests and genuinely changed parts still consume storage.

System instructions, the live user request and the latest exchange stay
mandatory while tools remain available. No-tool finalization may project out
the latest exchange as well, with an archived source and incomplete excerpts.
Tool calls are never separated from their responses. Artifact read admission
uses the exact same projection for both the continuation and the finalization
request. Probes neither publish archives nor charge read budgets. If no safe
page remains, or cumulative read limits are exhausted, both execution modes
finalize with available evidence and uncertainty. Fixed instructions or schemas
which cannot fit still fail before provider invocation. Planner aggregates are
persisted in pending turns and structured checkpoints and exposed in results.

Tool-result artifact storage is always active. Every application-tool result is
published to an `ArtifactStore` before its execution state is persisted.
Provider-facing results use a stable `artifact_result` envelope: small results
are `complete`, large results expose a bounded `preview`, and results outside
the newest hot-byte window become `reference` envelopes. Persisted transcripts
always contain the reference form, so checkpoints do not duplicate raw tool
output. Provider projection walks artifacts from newest to oldest and
rehydrates complete results or previews while the hot-byte budget permits.

Once a readable artifact exists, the model can use the bounded
`agent_core_read_artifact` runtime tool. Reads accept an opaque artifact id,
byte offset and bounded limit, then return an `artifact_chunk` with
`next_offset` and `eof`. Runtime reads bypass application policy and
application tool-call accounting, but remain namespace-scoped and enforce
separate per-run call and byte limits. The default file store is plaintext and
local; deployments with sensitive tool outputs must provide storage encryption,
permissions and retention through a custom `ArtifactStore`.

A tool call persisted as completed is never replayed. A tool call left in
`running` is considered ambiguous because its external effect may have happened
before the process stopped. Recovery becomes `blocked` until the host reconciles
the effect and calls `resolve_ambiguous_tool()` with the observed result.

Each execution or recovery is recorded as an `AgentRunAttempt`. Interrupted,
blocked and completed attempts remain in the run state for audit.

`RunStore` is a protocol and includes an execution-ownership context manager.
`JsonFileRunStore` uses an in-process lock plus an OS file lock, so two local
threads or processes cannot execute or resume the same run concurrently.
Applications can supply a transactional distributed store implementing the
same ownership contract.

## Lifecycle test matrix

The lifecycle suite treats persistence boundaries as public behavior:

- declared transitions are accepted and illegal terminal transitions are rejected;
- checkpoints, attempts and terminal results survive serialization round trips;
- missing, foreign or unsupported checkpoints block recovery without calling the provider;
- completed and blocked runs remain idempotent across repeated resume requests;
- continuations retain task history with fresh counters and never replay source tools;
- completed tools are not replayed, while ambiguous effects require explicit reconciliation;
- invalid reconciliation and context rebinding leave the persisted run unchanged;
- multi-tool recovery executes only the remaining calls;
- locks reject duplicate ownership while allowing unrelated runs and namespaces;
- the conversation adapter preserves pending, resumed and terminal attempts.

Deterministic crash injection scenarios use the `chaos` marker and can be run
independently with `python -m pytest -m chaos`.

## Optional conversation

`ConversationAgent` adds thread memory and pending-tool resume semantics over
the same persisted lifecycle. `AgentOrchestrator`, `SessionManager` and the
session repository are implementation components of this adapter, not a
requirement for headless pipeline runs.

Conversation execution captures all built-in provider calls made in the turn,
including internal synthesis calls. Pending resumes append stable call records
instead of replacing or duplicating previous usage.

Session state and conversation traces are selected by namespace and thread.
Use `session_scope(thread_id, namespace_id=namespace_id)` for application
session operations and `load_run_trace_for_session(..., namespace_id=namespace_id)`
when retrieving a trace. Omitted namespace and `default` address the legacy
session files. Named namespaces use independent storage and require an
explicit migration of legacy data belonging to them. The file-backed store
rejects concurrent ownership and uses persisted revisions to fence stale writes.
Custom session stores receive a qualified key for named namespaces and own
their consistency guarantees.

Conversation memory has three layers:

1. `ExchangeMemory` records each atomic assistant/tool interaction. Runtime
   records are written atomically with their context block. Investigation
   reflections add provisional interpretations, gaps, and proposed next actions.
2. `TurnMemory` stores one immutable turn summary and the complete replacement
   operational handoff synthesized from the previous bounded handoff and the
   completed current turn. It never reads the full thread or a historical
   overflow. The default synthesis prompt retains prior facts, constraints,
   failed approaches and unresolved contradictions while they remain relevant;
   absence from the current turn is not treated as evidence of obsolescence.
3. `SessionView` is the latest valid bounded handoff. Its generation and
   terminal turn id make it rebuildable deterministically from the append-only
   journal without a semantic merge.

The raw transcript remains the recovery source until a turn memory is
committed. Invalid model JSON, provider failure or budget exhaustion produces a
deterministic `TurnMemory` fallback. An interruption between transcript and
memory persistence is reconciled on the next prompt build without calling the
model. Memory persistence failure is isolated from the user-visible result;
the persisted raw turn remains available for the same reconciliation path.

Recent raw history is selected as a contiguous suffix of whole turn groups.
The newest group remains eligible even if it alone exceeds the soft budget.
Older groups remain durable and can be reached through a thread-scoped archive
reference when the reader fits. An enforced `LLMContextPolicy` measures the
complete provider request, keeps the canonical objective and mandatory
instructions, and returns an explicit capacity failure if they cannot fit.

## Application pipelines

Applications own jobs, phases, retries, domain artifacts and domain state.
Agent-core owns the always-on storage lifecycle for raw tool-result artifacts
needed to virtualize its internal transcript. A pipeline
creates one core run per LLM/tool execution and links its `run_id` to the
application attempt. Pipeline state is passed through explicit correlation;
it is never injected into conversation memory.

The detailed memory and tool-result artifact contracts are documented in
[memory_and_artifacts.md](memory_and_artifacts.md).
