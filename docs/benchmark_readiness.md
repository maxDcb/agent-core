# Benchmark readiness

The harness runs matched strategy arms against fresh fixtures and an independent scorer. A synthetic two-task smoke test completed twelve scripted executions across the minimal, unified and supervised arms. This verifies fixture reset, tool execution, acceptance, report generation and pairing. An additional run against an isolated checkout of the pinned predecessor completed 20 of 20 scripted trials across five arms, including legacy plain and legacy supervised. All 20 passed the fixture's oracle. Real-model task success, cost, and robustness still require controlled evaluation.

## Run the offline smoke test

From the repository root with the development dependencies installed, run the following command in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m examples.benchmark_smoke --seed 31 --repetitions 2 --json artifacts/benchmark-smoke.json
```

The command prints a comparative Markdown report and writes a versioned JSON manifest, per-trial scores and measurements, grouped summaries and paired comparisons. The fixture uses a scripted provider and a read-only synthetic measurement tool. The expected answer is scored outside the actor. The smoke command fails if any synthetic trial fails its oracle. `--revision` can supply a specific source identity for the report. An uncommitted checkout is labeled with `+working-tree` and should be replaced by a recorded commit for a confirmatory experiment.

## Compare the pinned predecessor

The historical reference is commit `637b92b69b58ce625eb17b1a85da29206e5ab4b6`. Use an unchanged checkout and a dedicated Python environment. The following commands describe one setup for a future comparison. They leave the current checkout in place.

```powershell
$legacy = 'E:\Dev\agent-core-benchmark-pre-refactor'
git worktree add --detach $legacy 637b92b69b58ce625eb17b1a85da29206e5ab4b6
py -3.12 -m venv "$legacy\.venv"
& "$legacy\.venv\Scripts\python.exe" -m pip install --editable $legacy
.\.venv\Scripts\python.exe -m examples.benchmark_smoke --seed 31 --repetitions 2 `
  --legacy-checkout $legacy --legacy-python "$legacy\.venv\Scripts\python.exe" `
  --json artifacts/benchmark-with-predecessor.json
```

The bridge checks the exact Git revision and rejects tracked changes. It starts a child Python process with the historical checkout first on its import path. `examples/benchmark_fixture.py` serves as a reference JSON-in/JSON-out worker. It takes the objective, fixture configuration, model configuration, budget, repetition, and seed from standard input. It writes one historical `AgentRunResult.to_dict()` object to standard output. Evaluation of the returned candidate happens in the current harness. The worker and the current fixture share the synthetic tool definition. No paid calls are involved in either form of the smoke example.

The CLI pairs all arms against its first arm. For a direct historical-to-current contrast, pass the returned trials to `compare_paired` with `baseline="legacy-plain"`, `alternative="unified"`, and the model ID. Keep the historical checkout, worker code, dependency versions, model revision, and fixture/environment identities with the experiment manifest. Legacy runs lack some current telemetry. The report preserves missing measurements as JSON `null`.

## Configure a held-out evaluation

1. Supply one `BenchmarkTask` per independent task identity. Provide the exact objective, difficulty, fixture/environment version, tool-set version, oracle version, and any expected-outcome classification useful for analysis. Its factory receives the paired trial seed and returns a freshly initialized environment. Place the hidden scorer and expected answer outside model inputs. Use a deterministic oracle that returns `BenchmarkAssessment` with success, partial, failed or inconclusive and optional criterion coverage.
2. Supply a `BenchmarkModel` per pinned deployment. Record the provider, version, model options, and optional dated pricing. Pass data that can be stored in the manifest. Provide credentials to the integration separately. Give each arm the same model, effective reasoning options, tools and output contract on comparable tasks.
3. Register arms with `structured_benchmark_strategy` or a custom `BenchmarkStrategy`. The minimal adapter uses the base model-led runner with the same registered tools, scope and optional acceptance policy. Use `unified` for the persisted model-led service and `investigation` for the supervised variant. The historical bridge supports both plain structured and investigation at the pinned revision. Register an optional strategy with its actual setup and configuration. The base-runner minimal arm has no persisted service checkpoint orchestration. For a recovery comparison that requires a durable baseline, register a minimal-control arm with the same persistence and reconciliation requirements.
4. Run a panel with `budget_panel="equal"` and one shared budget mapping, then a separate `budget_panel="natural"` with strategy-specific budget mappings. The fixture driver is responsible for applying the supplied budget and environment safeguards. Confirm effective budget, tool and model equality from actual traces before interpreting a matched contrast. Unsupported enforcement should appear in the experiment record. For paid runs, explicitly choose `execution="real_model"` and supply actual provider drivers.
5. Select a primary outcome and contrast before seeing results. Increase the number of independently varied tasks before increasing repetitions. Each repetition shares a derived seed across strategies and the harness deterministically interleaves the arm order. The confidence interval resamples task identities and averages within-task differences across paired repetitions. A single task identity has no interval. Additional stochastic repetitions on the same task do not create more independent tasks.

## Interpret report fields

Validated success is the independent experiment oracle's success rate. The report counts partial results separately. False success means the arm declared success while the oracle found a failed or partial result. It also reports inconclusive declarations and the false rate among all declarations. The historical mapping uses its completed lifecycle as the declared success signal. Current structured results use the explicit verified outcome.

The harness derives model, tool, validation, evidence, and recovery counts from the recorded journal where available. It preserves unknown physical requests, token details, costs, and other signals when instrumentation is absent. Recorded recovery states identify the denominator for recovery rate. The time-to-validated field includes the independent oracle and remains null for unsuccessful trials. Dated pricing is an estimate from provider token counts. A provider or integration can supply actual reported costs. Configure the fixture to supply required-fact retention, exact redundancy when the resource revision is unknown, and intervention signals too fine-grained for the default event vocabulary through `BenchmarkObservation.telemetry`.

Use identical oracles and paired fixtures to estimate performance differences. Scripted and fault-injection runs provide evidence of specific execution guarantees. They establish neither an expected real-model success rate nor architecture superiority.
