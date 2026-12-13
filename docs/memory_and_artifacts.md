# Memory and tool-result artifacts

This document defines the current runtime contracts for incremental conversation
memory and lossless application-tool results. Conversation memory is optional
because headless structured tasks do not use sessions. Tool-result artifact
storage is always enabled for both conversation and structured runs.

## Autonomous task memory

`StructuredTaskRunner` and `StructuredInvestigationRunner` store application
records, validation and a working note in the structured checkpoint. They
require no conversation session or thread. Use `MemoryUpdate` from
`agent_core` with `StructuredTaskSpec.memory_updates`. The actions, limits
and ranking rules are [shared with conversations](#validation-and-durable-records).
The specification fingerprint includes the updates and synthesis choice.

### Execution and continuation

1. A new task projects its explicit changes before the first model call.
   The objective, constraints, selected records and continuation instruction
   are protected during context reduction. Planning, reflection and critique
   receive the same records. Pending tools retain this state across restarts.
2. The checkpoint stores the candidate ID, outcome, verdict, policy fingerprint,
   evidence references, available revisions and the source of each change.
   Application input survives rejection. Validator updates require
   `verified_success`. A model verdict alone cannot certify a record.
3. `AgentRunService.continue_run()` takes an independent snapshot of the
   source's latest state per key. A change of environment revision starts
   with empty memory. A policy change drops validator records, history and
   handoff. A change of namespace, parent, thread or effective execution
   scope prevents inheritance. Use an explicit policy version and supply
   `RunContext.application_context["environment_revision"]` when inputs change.
4. Replay includes at most the immediate source objective and instruction,
   complete recent tool batches and the usable final answer. The history
   selection uses `memory_max_turn_input_chars`. Older runs remain accessible
   through `continued_from_run_id`. Rejected, partial and inconclusive answers
   give a warning. Failed repair drafts and feedback stay in the source.
   Historical observations cannot satisfy a new run's evidence requirements.
   Provide task context needed again in the new specification or as records.

Inspect `service.get(namespace_id=..., run_id=...).checkpoint.payload["task_memory"]`
for the reduced snapshot and current changes. The raw run remains the audit
source. Schema 8 stores task memory. Schemas 6 and 7 remain resumable.
On continuation, the service can recover a bound schema 7 candidate and
its verified updates. Unlabelled legacy history is omitted.

The incremental JSON store writes complete pages of 16 facts once per
namespace in `facts/`. Each run holds an ordered manifest and the remaining
records. Loading validates the page hashes, count and digest of the complete
map. A child can outlive its parent. Keep the whole namespace together for
backup, including pending and terminal states. Shared pages have no automatic
garbage collection. A reader from before this change cannot reconstruct a
paged state. Use `incremental=False` for new self-contained writes. This flag
does not convert existing files. The current reader also handles inline maps
and legacy history prefixes.

Each running task caches its selected records for the current objective,
instruction, target, constraints, context and retrieval limits. A commit
invalidates the cache. Recovery and continuation build a fresh projection.

### Synthesis and recovery

`memory_action="local"` is the task default. `"auto"` follows
`CoreSettings.memory_synthesis`, and `"synthesize"` requests a model
handoff even for simple updates. Withheld results stay local. The optional
`memory_provider` defaults to the actor provider. The `task_memory` call
uses the [shared input, output and deadline limits](#choosing-a-synthesis-mode).
It receives the current objective and instruction, previous handoff,
validation, one copy of the outcome and bounded tool status and reference
data. The checkpoint already contains a local fallback before dispatch.
Interrupted synthesis leaves that fallback in place on recovery.

With `CoreSettings.memory_async=True`, the service schedules refinement
after saving the terminal result and releasing the run lock. Only the
original job and checkpoint generation can publish. An existing child
keeps its own snapshot. A restart can lose queued work. The original
result and its synchronous call totals stay unchanged. Use
`service.wait_for_memory(timeout=60)` for reports and child costs, and
`service.close()` at shutdown. A standalone runner without a run store
performs requested synthesis synchronously.

## Incremental conversation memory

### Stored layers

Conversation memory combines three persisted layers.

1. `ExchangeMemory` is an append-only event for an atomic tool exchange,
   investigation reflection, final response or provider failure. A runtime
   exchange and its raw `ContextBlock` are saved in one session transaction.
2. `TurnMemory` is committed after a completed turn. It contains an immutable
   `turn_summary` plus `handoff_after_turn`, the complete bounded working note
   for the next turn.
3. `SessionView` is derived from the latest valid `TurnMemory`. It is not an
   independent semantic merge and can be rebuilt deterministically from the
   turn journal.

The raw context blocks remain the audit and recovery source. Later prompts
include the latest applicable view, selected structured records and a suffix
of recent history.

### Validation and durable records

The conversation block and final exchange carry the outcome, candidate,
policy, evidence references, available revisions, run ID and timestamp.
Rejected, failed and inconclusive answers are replaced by a warning during
replay, archival and recovery. Their raw text remains in the session.
The normal synthesis input includes validation and just one copy of the
final answer. Unverified prose carries no authority to write a verified record.

Use `MemoryUpdate` from `agent_core.conversation` with
`RunOptions.direct(memory_updates=(update,))` or the investigation options.
An application declares explicit user input. An independent validator can
return `AcceptanceResult("accepted", memory_updates=(update,))`. The latter
updates are recorded only for verified success. The types `fact`,
`constraint`, `decision` and `task` share a key space within a thread.

| Action | Effect |
|---|---|
| `set` | Declare a value. A different value on an active key causes a conflict and withholds both values. |
| `correct` | Replace a value or resolve a conflict. |
| `revoke` | Retire the value. Omit the value argument. |

The ordered blocks retain prior values for audit. Revocation changes active
state and does not erase historical messages. Use a separate namespace for
each project. The reader filters by namespace, thread, effective permissions
and `application_context["environment_revision"]`. Verified records also
require the same policy fingerprint. Change the policy version when its
semantics change. Legacy messages without scope metadata remain readable.

Corrections, conflicts and revocations invalidate older summaries and can
exclude the earlier raw history from the next model context. Store unrelated
facts and decisions that must survive this boundary explicitly. Dropping
validator records also drops superseded values for those keys.

Active constraints always come first, even with `pinned=False`. If they
cannot all fit, projection raises `ValueError` before model dispatch. Both
run APIs return a failed result with the explanation in `result.error.detail`. Allow
space for the header and serialized records within `memory_retrieval_limit`
(default 12) and `memory_retrieval_chars` (default 4,000 characters).
The other records compete for the remaining space. Exact keys and word
matches rank first among them. Ties favor conflicts and revocations,
corrections, tasks and decisions, pinned records, then recency. Records
are pinned by default. Set `pinned=False` for on-demand facts. Store at
most 32 updates per source per turn with distinct keys and values up to 1,024
characters. Supply these explicitly from the application or its validator.
Free text alone does not populate this ledger.

### Choosing a synthesis mode

`CoreSettings.memory_synthesis` defaults to `adaptive`. Simple acknowledgements
and explicit changes without conflicts, tools or investigation state use a
local turn. Use `always` or `local` for a fixed choice. The per-run
`memory_action` accepts `auto`, `local` and `synthesize`. Withheld answers
always stay local. Inspect `result.metadata["memory"]` for mode, reason and
degradation. Local decisions are distinct from fallback after failure.

`memory_max_input_tokens` (24,000 estimated), `memory_max_output_tokens`
(1,024 requested) and `memory_timeout_seconds` (30) bound synthesis within
the run allowance. Configure `memory_reasoning_effort`, `memory_model` and
the orchestrator's `memory_provider` independently of the actor. Providers
must support the requested output cap and cooperative deadlines. A late
answer is discarded even if a custom provider ignores the deadline.

Set `memory_async=True` to commit a local turn and schedule a refinement.
One worker per orchestrator handles at most eight outstanding jobs. The
provider must support concurrent use or have its own instance. A job may
publish only against its original session revision and latest turn ID.
After a restart the local turn survives and queued jobs are lost. A stale
job, failure or saturated queue leaves the durable local state in effect.

The returned result contains only synchronous calls. Use
`orchestrator.wait_for_memory(timeout=60)` to drain up to 64 recent reports,
or inspect the execution journal under the returned memory job ID. Each
report has a status, the child's `llm_calls` and `combined_budget_usage`
including the parent. Add only the child calls when aggregating costs.
Call `orchestrator.close()` on shutdown, outside any session scope.

### Segmented JSON sessions

`JsonFileSessionStore` reads single-file sessions and writes full batches of
16 records as immutable, SHA-256-addressed segments for context, tool history,
exchanges and turns. The atomic session head stores the manifest, short tails,
current view and remaining state. Writers check the revision before publishing.
A missing or invalid segment fails the load. A crash before publication can
leave an unreferenced segment. A later identical batch can reuse it.

Back up the **whole session directory** including `segments/` while writes
are quiescent. Older clients cannot reconstruct a segmented session. For
single-file compatibility, open the store with `incremental=False`, load,
then save with that store before downgrading. Custom stores still receive
the full state. The runtime still reads and reconstructs the complete thread.

### One bounded synthesis call

At most one turn synthesis is requested after a completed turn. Its input includes the following.

- the previous bounded handoff;
- the current user request and assistant outcome;
- ordered `ExchangeMemory` events for the current turn;
- bounded runtime and investigation-controller state;
- optional domain payload and guidance.

It never receives the complete conversation or the raw historical overflow.
`CoreSettings` applies the following character bounds:

- `memory_max_turn_input_chars` to the complete synthesis payload;
- `memory_max_turn_summary_chars` to `turn_summary`;
- `memory_max_handoff_chars` to both the previous and replacement handoff.

The committer first projects cumulative controller state and optional
runtime/domain JSON into bounded representations. It then measures the
serialized fixed payload and assigns the exact remaining input budget to
current-turn exchanges. Exchange projection favors grounded facts, evidence
and artifact references, completed tests, active or rejected hypotheses, risk
notes and next actions. Long investigation turns therefore remain eligible for
model synthesis instead of falling back merely because independently estimated
sub-budgets add up beyond `memory_max_turn_input_chars`.

`turn_memory_synthesis_prompt` can replace the built-in instructions. An empty
value uses the built-in prompt.

The built-in prompt treats the current turn as a delta over the previous
handoff. A prior fact is not dropped merely because the current turn does not
repeat it. Facts, failed approaches, constraints and unresolved contradictions
are retained while they affect the current objective. Conflicting evidence is
kept with its provenance until it is resolved. An item is removed only when the
objective makes it obsolete or current evidence explicitly resolves,
supersedes or invalidates it.

### Domain extensions

`DomainHooks.extend_turn_memory_payload()` may add serializable bounded context,
and `DomainHooks.turn_memory_guidance()` may add prose instructions. Both hooks
receive a detached `TurnMemoryContextView` containing only the thread id, turn
index, metadata, previous handoff and current-turn exchange memories.

Extensions do not create a second memory schema. If an extension hook or the
model synthesis fails, the runtime uses the same deterministic fallback as any
other synthesis failure.

### Failure and interruption recovery

Invalid model output, a provider error, a budget failure, an oversized result or
any other synthesis exception produces a deterministic degraded `TurnMemory`.
Memory failure does not replace or block the user-visible answer.

If persistence fails after the raw context block is saved, the next prompt build
calls `SessionManager.reconcile_memory()`. It reconstructs missing exchange
events and a deterministic turn fallback from the raw blocks without an LLM
call. Appends and turn commits are idempotent by stable memory id.

Memory journal schema version `"2"` is intentionally incompatible with schema
1. A schema-1 or otherwise unsupported memory payload loads as an empty journal;
there is no compatibility parser or automatic migration.

### Raw-history compaction

`max_active_context_tokens` is a soft budget for replayed raw history after the
fixed prompts, current user message and `SessionView` have reserved their
estimated space. `HistoryCompactor`:

- groups conversation and tool blocks by complete turn;
- scans backward from the newest turn;
- keeps one contiguous chronological suffix;
- stops at the first older group that would exceed the remaining budget;
- always keeps the newest group, even if that group alone exceeds the budget;
- does not retain isolated older groups because they are marked `pinned`.

The overflow prefix remains stored. With a matching artifact runtime, context
assembly exposes a reference to the omitted transcript. The file store uses a
stable thread owner within the run namespace and reuses identical archive parts
as the prefix grows. The actor receives the reader when its schema fits the
request and can inspect the archive under the existing read limits. A finalizer
without retrieval reports the uncertainty from omitted evidence.

An enforced `LLMContextPolicy` measures the complete request and rejects an
irreducible overflow before provider invocation. Explicit objective and
instruction roles stay mandatory through projection. Model-written handoffs
and investigation notes enter as lower-priority, derived context. Reflection
claims remain provisional and retain artifact and exchange references where
available.

## Lossless tool-result artifacts

### Always-on externalization

Every application-tool result is written to an `ArtifactStore`, including
pending, failed, denied and synthetic budget-exhausted results. The default
`CoreSettings.tool_artifact_policy` is `ToolArtifactPolicy()` and cannot be
disabled with `None`. `RunOptions.tool_artifact_policy` and
`StructuredTaskSpec.tool_artifact_policy` optionally replace that default for
one run.

The built-in `JsonFileArtifactStore` writes UTF-8 content plus JSON metadata
under a directory derived from the namespace. Artifact ids are opaque
`art_<32 lowercase hex characters>` values; model-facing reads never accept a
filesystem path.

### Result envelope

An application-tool message always uses an `artifact_result` envelope:

```json
{
  "schema_version": "1",
  "kind": "artifact_result",
  "status": "ok",
  "artifact": {
    "artifact_id": "art_0123456789abcdef0123456789abcdef",
    "tool_name": "example_tool",
    "size_bytes": 12000,
    "sha256": "<content digest>",
    "content_type": "text/plain; charset=utf-8"
  },
  "materialization": "preview",
  "content": "<bounded UTF-8 prefix>",
  "returned_bytes": 4096,
  "complete": false,
  "next_offset": 4096,
  "read_tool": "agent_core_read_artifact"
}
```

Materialization has three states:

- `complete`: the full result fits `max_complete_result_bytes`; `content`
  contains it, `complete` is true and `next_offset` is null.
- `preview`: the result is larger; `content` contains up to `preview_bytes`,
  `complete` is false and `next_offset` continues after the returned UTF-8
  bytes.
- `reference`: no content is projected; `returned_bytes` is zero and reading
  starts at offset 0.

Before each model request, projection scans stored artifact messages from newest
to oldest. It rehydrates a full small result or a large-result preview while
`hot_context_bytes` remains. Older results become references. If stored content
cannot be read or verified, projection safely leaves a reference. When an
enforced `LLMContextPolicy` is active, a hot materialization is also kept only
if the complete planned request still fits; otherwise the lossless reference
is sent and the content remains available through bounded reads.

Persisted messages always use the reference form, even when the live provider
projection was complete or a preview. Raw content therefore exists once in the
artifact store instead of being copied into session state or structured
checkpoints.

### Bounded reads

The reserved `agent_core_read_artifact` tool is exposed only after the run has a
readable artifact. Applications cannot register a tool with that name. Its
arguments are:

- `artifact_id`: required opaque id;
- `offset`: non-negative byte offset, default 0;
- `limit`: requested positive byte limit.

The initial effective limit is the minimum of the requested value,
`max_read_bytes`, and the run's remaining `max_total_read_bytes`. In structured
tasks with an enforced `LLMContextPolicy`, agent-core then reduces that limit
when necessary so the complete next tool-loop request and an immediate final
response still fit. The calculation includes messages, tool schemas, the final
response schema, output reservation and safety margin. The response is an
`artifact_chunk`:

```json
{
  "schema_version": "1",
  "kind": "artifact_chunk",
  "artifact_id": "art_0123456789abcdef0123456789abcdef",
  "offset": 4096,
  "next_offset": 8192,
  "returned_bytes": 4096,
  "size_bytes": 12000,
  "eof": false,
  "content": "<next UTF-8 chunk>"
}
```

Continue with each `next_offset` until `eof` is true. Reads have independent
`max_reads_per_run` and `max_total_read_bytes` accounting. They do not consume
the application tool-call budget and do not pass through application
`PolicyEngine` rules.

If even the smallest UTF-8 chunk cannot fit, the read returns an explicit
context-capacity error, increments `reads_rejected`, and the conversation or
structured task moves directly to its no-tool finalization call. `eof` is never forged and
unread artifact content is never represented as reviewed evidence. Runs without
an `LLMContextPolicy`, and policies in `observe` mode, retain the fixed-limit
behavior for compatibility.

Reads are namespace-scoped: the runtime supplies the current namespace and the
model supplies only the artifact id. The default store does not add a second
run-level authorization check, so applications that require finer isolation
must enforce it in a custom store.

### Store extension and security

`ArtifactStore` is a public protocol with three operations:

- `put_text(namespace_id, run_id, tool_name, content, metadata)`;
- `read_text(namespace_id, artifact_id, offset, limit)`;
- `read_all_text(namespace_id, artifact_id)`.

Inject a custom implementation through `AgentRunService`,
`StructuredTaskRunner` or `AgentOrchestrator`. The returned descriptors must
remain compatible with `ToolArtifactDescriptor`.

`JsonFileArtifactStore` uses atomic replacement and verifies size and SHA-256
when reading full content. It stores plaintext and provides no retention,
encryption or cross-machine transaction policy. Production deployments handling
credentials, cookies or browser-session data should provide those controls in a
custom store.

### Persistence and memory interaction

Pending conversation state schema version `"2"` and structured checkpoint
schema versions `6` through `8` persist reference envelopes, the effective
`ToolArtifactPolicy`, and `ToolArtifactUsage`. Resume restores the same read
budgets instead of starting fresh.

Conversation `ExchangeMemory` and `TurnMemory` retain relevant artifact ids, not
raw artifact content. This preserves provenance without injecting large tool
results into the long-term handoff. A later model must use the bounded read tool
when details are no longer materialized in its prompt.
