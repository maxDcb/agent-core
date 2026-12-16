# Changelog

## Unreleased

## 0.10.1

- Azure OpenAI Responses function tools explicitly use non-strict schemas so
  optional arguments remain optional. This prevents empty placeholder values
  from breaking artifact and application tool reads.

## 0.10.0

- Azure OpenAI adapters share a process-local pause after a 429 for each
  endpoint and deployment. The retry policy respects `retry-after-ms` and
  server delays beyond the backoff cap. Debug logs include Azure quota fields.

## 0.9.0

- Added Microsoft Entra authentication for native Azure OpenAI Chat Completions
  and Responses through the Azure Identity credential chain. Entra requires HTTPS.
- Added stateless Azure Responses with structured output, usage reporting and
  encrypted reasoning replay for tool calls on the v1 endpoint.
- Raised the minimum OpenAI SDK version to 3.4.0 so explicit Entra credentials
  take precedence over static Azure credentials inherited from the environment.
- Added independent authentication and API style settings for the memory provider.
  Existing configurations default to API keys and Chat Completions.

## 0.8.0

- Shared validated memory across conversations and autonomous structured tasks.
  Use `MemoryUpdate` to record facts, constraints, decisions and open tasks.
  Corrections and withdrawals invalidate obsolete summaries.
- Added adaptive investigation reflection, bounded final reviews and independent
  validation of complete drafts when a final rendering call cannot fit.
- Improved provider usage accounting, prepared independent reads and checkpoint
  recovery. Added paired Azure benchmarks and local regression probes.
- Added incremental session storage and shared immutable fact pages for structured
  runs. Back up the entire namespace, including `facts/`. Use `incremental=False`
  for new self-contained snapshots intended for older readers.
- Active constraints must fit within both retrieval limits. Both run APIs now
  fail before model dispatch if the constraint set exceeds either limit.

## 0.7.0

- Added checkpointed structured investigation with optional planning, progress
  supervision, and bounded candidate repair under the shared execution budget.
- Shared tool argument validation, policy enforcement, deadline admission, and
  execution accounting across conversation and structured runs.
- Separated lifecycle status from task outcome and bound verified success to an
  independent acceptance verdict for the exact submitted candidate.
- Added namespace-scoped execution journals, evidence retrieval, replay tapes,
  and a public journal namespace purge API.
- Preserved canonical objectives during context projection and strengthened
  namespace isolation, stale-write detection, and pending execution recovery.
- Normalized provider capabilities, stop reasons, physical request accounting,
  and structured JSON contracts, with native Azure DeepSeek and GPT-5.5 profiles.
- Added paired benchmark tooling, deterministic regression coverage, and a
  migration guide in `docs/model-led-runtime-refactoring.md`.

## 0.6.0

- Unified provider-facing context admission for conversation, investigation,
  structured tasks, and synthesis. The full transcript and runtime payloads
  remain persisted while a bounded provider view can reference archived data.
- Archived older tool exchanges and large marked runtime payloads through the
  existing artifact store, with explicit incomplete views and on-demand reads.
- Applied the same context projection when checking whether artifact reads and
  finalization requests can fit, without charging read budgets for probes.
- Preserved an atomic latest exchange during tool-using turns and allowed
  no-tool finalization to archive it when required by the context window.
- Added Juice Shop checkpoint validation of the context projection. Fixed
  instructions, schemas, or memory synthesis inputs can still exceed a small
  configured window; deterministic memory fallback remains available.

## 0.5.0

- Added `AgentRunService.continue_run()` to continue a completed structured run
  with a new instruction, preserving its task history while starting a linked
  run with fresh budgets and tool counters.
- Made structured artifact reads context-aware: oversized chunks are reduced
  to the largest provider-safe UTF-8 prefix, hot previews fall back to lossless
  references when needed, and exhausted reads force an explicit no-tool
  finalization while preserving room for output and response schemas.

- Added opt-in LangGraph kernels for direct, investigate, and deep-investigate
  conversation turns behind `CoreSettings.agent_kernel_backend`, using typed
  internal state, versioned pending graph cursors, and shared native/LangGraph
  operations while preserving agent-core persistence, budgets, artifacts,
  traces, and memory contracts. Added deterministic contract parity and opt-in
  paired real-model kernel evals for tools, pending resume, structured output,
  investigation synthesis, critique, tokens, latency, persistence, and traces.
- Added an opt-in LangChain model backend for Azure OpenAI behind the existing
  `BaseLLMProvider` contract, with shared request normalization, adaptive retry,
  token usage, tool-call, request-id, and primary/memory provider semantics.
- Fixed the provider compatibility quickstart to consume typed
  `LLMCompletionResult` values for plain-text and JSON Schema checks.
- Added persisted `model_backend` telemetry, explicit opt-in LangSmith tracing,
  broader Azure provider contract coverage, and an opt-in paid `live_llm` test
  matrix for native and LangChain model invocation.

- Replaced overflow-driven conversation summaries and separately synthesized
  task state with append-only `ExchangeMemory` and `TurnMemory` journals plus a
  deterministic, rebuildable `SessionView`.
- Reduced post-turn conversation memory to at most one bounded model call over
  the current turn, with deterministic fallback and interrupted-commit
  recovery that never blocks the user-visible answer.
- Reused investigation step reflections as grounded memory events and removed
  the obsolete summary marker, delta/merge prompts, and legacy memory models.
- Made replacement handoff synthesis conservatively retain still-relevant prior
  facts, constraints, failed approaches and unresolved contradictions.
- Made the complete TurnMemory synthesis request respect its configured
  character bound by projecting cumulative controller/runtime/domain context
  before assigning the exact remaining budget to prioritized current-turn
  exchanges.
- Changed raw-history compaction to keep a contiguous suffix of complete turn
  groups, always retaining the newest group without isolated pinned history.
- Added optional run-level `LLMBudget` enforcement and observation across
  conversation, investigation, structured-task, finalization and memory calls.
- Persisted LLM budget usage in pending conversation state and structured-task
  checkpoint schema version 3 so resumed runs retain prior consumption.
- Added budget metadata with accounted and provider-reported token usage,
  elapsed time, violations and the exhausted dimension.
- Added an optional provider-window context planner covering messages, tools,
  response schemas, output reservation and tokenizer safety margin.
- Preserved system prompts and complete current tool turns while compacting
  only atomic historical groups, with observe/enforce modes and overflow errors.
- Persisted context-planning telemetry in pending turns and structured-task
  checkpoint schema version 4 so resumed runs retain planner state.
- Made lossless tool-result externalization always active with a
  namespace-scoped `ArtifactStore`, stable complete/preview/reference
  `artifact_result` envelopes, hot/cold prompt projection, and the bounded
  internal `agent_core_read_artifact` tool.
- Separated internal artifact-read accounting from application tool budgets and
  persisted artifact references and usage in structured checkpoint schema
  version 6 and pending conversation state schema version 2.

## 0.4.0

- Added exact provider token usage, per-call LLM telemetry, retry counts, cache
  details, checkpoint persistence, run-level summaries, and conversation capture.
- Added lossless structured-run checkpoints, explicit interrupted-run resume,
  run-attempt audit history, local execution locks, and fail-closed ambiguous
  tool reconciliation.
- Split and reduced the supported API into explicit run-engine, extension SPI,
  optional conversation, and observability facades.
- Added centralized local JSON Schema Draft 2020-12 validation for structured
  task and investigation outputs, including format checks and schema validation
  at contract construction.
- Added structured, payload-safe validation diagnostics and explicit failure for
  provider outputs that violate their declared contract.
- Added separate provider configuration for the main agent and memory synthesis.
- Made investigation answers conversational by default, with explicit strict or
  recoverable handling for malformed internal synthesis.
- Hardened multi-tool execution and pending-result resume behavior.

## 0.3.0

- Added provider-enforced JSON Schema contracts for structured task final outputs.
- Made structured output schema requests fail instead of silently downgrading to JSON-object mode when a provider cannot enforce the schema.
- Added Azure Anthropic provider support for Claude deployments on Azure Foundry.
- Expanded provider compatibility checks in the quickstart example.
- Added provider configuration examples for OpenAI, Azure OpenAI and Azure Anthropic.

## 0.2.0

- Added bounded investigation modes with auditable state and optional final critique.
- Added run trace persistence, prompt snapshots and trace summaries.
- Replaced specialist profiles with generic structured task execution.
- Added OpenAI/Azure request normalization and adaptive retry handling.
- Added quickstart and pending tool resume examples.
- Kept core prompts and extension points domain-agnostic.

## 0.1.0

- Initial standalone extraction of `agent_core`.
- Packaging metadata for the `agent-core` Python distribution.
- Basic tests for public API, tool registry and pending tool result resume flow.
