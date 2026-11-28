# Model-led runtime refactoring

## Baseline

The refactoring starts from `637b92b69b58ce625eb17b1a85da29206e5ab4b6` on `refactor/model-led-agent-runtime`. The previous branch had no commits after the audited revision. The existing untracked [scientific audit](agent-core-scientific-audit.md) was retained in the checkout.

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
