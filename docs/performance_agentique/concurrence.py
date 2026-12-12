"""Local multi-project throughput probe. Every job reads one synthetic number."""

import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from agent_core import AcceptancePolicy, AcceptanceResult
from examples.benchmark_fixture import setup_measurement


def project(path, index):
    value = 100 + index

    def validate(candidate):
        ok = candidate.content == str(value) and candidate.has_observation("measure", arguments={}, content=str(value))
        return AcceptanceResult("accepted" if ok else "rejected")

    service, spec, ctx = setup_measurement(
        directory=path, objective="Report the measured value.", value=value, model="scripted",
        budget={"iterations": 6, "tools": 4},
        acceptance=AcceptancePolicy(validate, max_repairs=0, required_tools=("measure",), version="measure-v1"),
    )
    return service, spec, replace(ctx, namespace_id=f"project-{index}")


def block(path, workers, separate):
    projects = [project(path / str(i) if separate else path, i) for i in range(workers)]

    def run(i):
        service, spec, ctx = projects[i % workers]
        start = perf_counter()
        result = service.execute(spec=spec, context=ctx, run_id=f"run-{i}")
        latency = perf_counter() - start
        if not result.verified or result.tool_calls_used != 1 or len(result.llm_calls) != 2:
            raise RuntimeError(f"Trial {i}: {result.outcome} {result.error}")
        return round(latency * 1000, 3)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        start = perf_counter()
        latencies = list(pool.map(run, range(8)))
        elapsed = perf_counter() - start
    return {
        "workers": workers, "separate": separate, "ms": latencies,
        "seconds": round(elapsed, 6), "runs_per_second": round(len(latencies) / elapsed, 4),
    }


def main():
    rng = random.Random(31)
    cases = [(1, False), (2, False), (4, False), (8, False), (4, True)]
    rows = []
    with TemporaryDirectory() as work:
        for _ in range(3):
            for workers, separate in rng.sample(cases, len(cases)):
                rows.append(block(Path(work) / str(len(rows)), workers, separate))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
