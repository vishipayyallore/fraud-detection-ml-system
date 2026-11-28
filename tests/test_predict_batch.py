"""Tests for the batch scoring CLI: unseen input, record ids, logging, and clean failure on bad input."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from serving.predict_batch import main
from src.data_pipeline import TARGET


@pytest.fixture
def unseen(tmp_path: Path, learnable_frame) -> Path:
    frame = learnable_frame.drop(columns=[TARGET]).head(20).copy()
    frame.insert(0, "transaction_id", [f"tx-{i}" for i in range(len(frame))])
    path = tmp_path / "unseen.csv"
    frame.to_csv(path, index=False)
    return path


def run(unseen: Path, artifact_dir: Path, out: Path) -> int:
    return main(["--input", str(unseen), "--artifacts", str(artifact_dir), "--output", str(out)])


def test_batch_scores_every_record_and_keeps_the_ids(unseen, artifact_dir, tmp_path):
    out = tmp_path / "out" / "predictions.csv"
    assert run(unseen, artifact_dir, out) == 0

    result = pd.read_csv(out)
    assert result["transaction_id"].tolist() == [f"tx-{i}" for i in range(20)]
    assert {"fraud_probability", "is_fraud", "threshold", "model"} <= set(result.columns)
    assert result["fraud_probability"].between(0, 1).all()


def test_batch_generates_ids_when_the_input_has_none(tmp_path, artifact_dir, learnable_frame):
    path = tmp_path / "no_ids.csv"
    learnable_frame.drop(columns=[TARGET]).head(3).to_csv(path, index=False)
    out = tmp_path / "p.csv"
    assert run(path, artifact_dir, out) == 0
    assert pd.read_csv(out)["transaction_id"].tolist() == ["row-0", "row-1", "row-2"]


def test_batch_ignores_a_label_column_in_the_input(tmp_path, artifact_dir, learnable_frame):
    path = tmp_path / "with_label.csv"
    learnable_frame.head(5).to_csv(path, index=False)
    out = tmp_path / "p.csv"
    assert run(path, artifact_dir, out) == 0
    assert TARGET not in pd.read_csv(out).columns


def test_batch_handles_missing_values_in_the_input(tmp_path, artifact_dir, learnable_frame):
    frame = learnable_frame.drop(columns=[TARGET]).head(10).copy()
    frame.loc[frame.index[2], "V4"] = np.nan
    path = tmp_path / "nan.csv"
    frame.to_csv(path, index=False)
    out = tmp_path / "p.csv"
    assert run(path, artifact_dir, out) == 0
    assert np.isfinite(pd.read_csv(out)["fraud_probability"]).all()


def test_batch_logs_its_status_and_throughput(unseen, artifact_dir, tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="predict_batch"):
        run(unseen, artifact_dir, tmp_path / "p.csv")
    text = caplog.text
    assert "Scored 20 records" in text and "records/s" in text


def test_batch_fails_cleanly_on_a_missing_column(tmp_path, artifact_dir, learnable_frame, caplog):
    path = tmp_path / "bad.csv"
    learnable_frame.drop(columns=[TARGET, "V9"]).head(5).to_csv(path, index=False)
    out = tmp_path / "p.csv"
    with caplog.at_level(logging.ERROR, logger="predict_batch"):
        assert run(path, artifact_dir, out) == 1
    assert "V9" in caplog.text
    assert not out.exists()


def test_batch_fails_cleanly_when_the_input_file_is_missing(tmp_path, artifact_dir):
    assert run(tmp_path / "nope.csv", artifact_dir, tmp_path / "p.csv") == 1


def test_batch_fails_cleanly_when_the_artifacts_are_missing(unseen, tmp_path):
    assert run(unseen, tmp_path / "no-artifacts", tmp_path / "p.csv") == 1


def test_batch_survives_an_extreme_amount_in_the_input_file(tmp_path, artifact_dir, learnable_frame):
    # Characterization test added after review: the report's robustness table claims this behaviour.
    frame = learnable_frame.drop(columns=[TARGET]).head(5).copy()
    frame.loc[frame.index[0], "Amount"] = 1e9
    path = tmp_path / "extreme.csv"
    frame.to_csv(path, index=False)
    out = tmp_path / "p.csv"
    assert run(path, artifact_dir, out) == 0
    assert pd.read_csv(out)["fraud_probability"].between(0, 1).all()
