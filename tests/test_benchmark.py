"""Tests for the profiling helpers: percentiles, repeated HTTP requests and batch throughput."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from serving.benchmark import benchmark_batch, benchmark_online, load_payloads, percentiles
from serving.scoring import Scorer
from src.data_pipeline import TARGET
from tests.helpers import raw_payload


def test_percentiles_use_linear_interpolation_on_known_values():
    result = percentiles(list(range(1, 101)))
    assert result["p50"] == pytest.approx(50.5)
    assert result["p95"] == pytest.approx(95.05)
    assert result["p99"] == pytest.approx(99.01)
    assert result["max"] == 100 and result["min"] == 1


def test_percentiles_reject_an_empty_list():
    with pytest.raises(ValueError, match="empty"):
        percentiles([])


def test_online_benchmark_counts_every_request_and_orders_the_percentiles(artifact_dir, learnable_frame):
    client = TestClient(create_app(Scorer(artifact_dir)))
    payloads = [raw_payload(learnable_frame, i) for i in range(5)]

    result = benchmark_online(client, payloads, requests=60, warmup=5)

    assert result["requests"] == 60 and result["errors"] == 0
    assert 0 < result["latency_ms"]["p50"] <= result["latency_ms"]["p95"] <= result["latency_ms"]["p99"]
    assert result["throughput_rps"] > 0


def test_online_benchmark_counts_failed_responses(artifact_dir, learnable_frame):
    client = TestClient(create_app(Scorer(artifact_dir)))
    bad = raw_payload(learnable_frame, 0)
    bad["Amount"] = -1  # the API answers 422
    result = benchmark_online(client, [bad], requests=10, warmup=0)
    assert result["errors"] == 10


def test_batch_benchmark_reports_records_per_second(artifact_dir, learnable_frame):
    frame = learnable_frame.drop(columns=[TARGET])
    result = benchmark_batch(Scorer(artifact_dir), frame, repeats=3)
    assert result["records"] == len(frame) and result["repeats"] == 3
    assert result["records_per_second"] > 0


def test_load_payloads_come_from_the_validation_partition_without_the_label(tmp_path: Path, learnable_frame):
    path = tmp_path / "creditcard.csv"
    learnable_frame.to_csv(path, index=False)
    payloads = load_payloads(path, count=25)
    assert len(payloads) == 25
    assert TARGET not in payloads[0]
    assert np.isfinite(list(payloads[0].values())).all()
