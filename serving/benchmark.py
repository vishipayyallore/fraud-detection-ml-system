"""Empirical profiling: request latency percentiles over repeated HTTP calls, and batch throughput in records/second.

Start the service first (`uv run uvicorn serving.app:app`), then run
`uv run python -m serving.benchmark --url http://127.0.0.1:8000`. Numbers depend on the machine and are reported with it.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from serving.scoring import SCORING_COLUMNS, Scorer
from src.data_pipeline import TARGET, chronological_split, load_raw


def percentiles(values_ms: list[float]) -> dict[str, float]:
    """p50, p95, p99 (linear interpolation, numpy's default), plus mean, min and max."""
    if len(values_ms) == 0:
        raise ValueError("cannot compute percentiles of an empty list")
    values = np.asarray(values_ms, dtype=float)
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def load_payloads(data_path: str | Path, count: int = 200) -> list[dict[str, float]]:
    """Request bodies taken from the validation partition (never the test partition), without the label."""
    _, validation, _, _ = chronological_split(load_raw(data_path))
    rows = validation.drop(columns=[TARGET])[SCORING_COLUMNS].head(count)
    return [{name: float(value) for name, value in row.items()} for _, row in rows.iterrows()]


def benchmark_online(client: Any, payloads: list[dict], requests: int = 1000, warmup: int = 50) -> dict[str, Any]:
    """Send `requests` sequential POSTs to /predict (cycling through the payloads) and time each round trip.

    `client` is any httpx-style client. Latency covers every response, including failures, which are counted in `errors`.
    """
    for number in range(warmup):  # first calls load the model and warm caches; they are not measured
        client.post("/predict", json=payloads[number % len(payloads)])
    latencies, errors = [], 0
    started = time.perf_counter()
    for number in range(requests):
        before = time.perf_counter()
        response = client.post("/predict", json=payloads[number % len(payloads)])
        latencies.append((time.perf_counter() - before) * 1000)
        errors += int(response.status_code != 200)
    elapsed = time.perf_counter() - started
    return {
        "requests": requests,
        "warmup": warmup,
        "errors": errors,
        "latency_ms": percentiles(latencies),
        "throughput_rps": requests / elapsed,
    }


def benchmark_batch(scorer: Scorer, frame: pd.DataFrame, repeats: int = 5) -> dict[str, Any]:
    """Records per second for vectorised scoring of `frame`, over `repeats` passes after one warm-up pass."""
    scorer.score_frame(frame)
    started = time.perf_counter()
    for _ in range(repeats):
        scorer.score_frame(frame)
    elapsed = time.perf_counter() - started
    return {
        "records": len(frame),
        "repeats": repeats,
        "seconds": elapsed,
        "records_per_second": len(frame) * repeats / elapsed,
    }


def _environment() -> dict[str, Any]:
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count()}


def main(argv: list[str] | None = None) -> int:
    import httpx

    parser = argparse.ArgumentParser(description="Profile the running service and the batch scorer.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--output", default="reports/benchmark.json")
    args = parser.parse_args(argv)

    payloads = load_payloads(args.data)
    with httpx.Client(base_url=args.url, timeout=10.0) as client:
        online = benchmark_online(client, payloads, requests=args.requests, warmup=args.warmup)
    _, validation, _, _ = chronological_split(load_raw(args.data))
    batch = benchmark_batch(Scorer(args.artifacts), validation.drop(columns=[TARGET]))
    result = {"date": date.today().isoformat(), "environment": _environment(), "online": online, "batch": batch}

    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
