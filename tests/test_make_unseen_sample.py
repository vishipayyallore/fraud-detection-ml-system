"""Tests for the tool that cuts a label-free sample of unseen transactions from the validation partition."""

from pathlib import Path

import pandas as pd

from src.data_pipeline import TARGET, chronological_split
from tests.helpers import build_learnable_frame
from tools.pyscripts.make_unseen_sample import main


def test_the_sample_comes_from_validation_without_the_label_and_with_ids(tmp_path: Path):
    frame = build_learnable_frame()
    data_path = tmp_path / "creditcard.csv"
    frame.to_csv(data_path, index=False)
    out = tmp_path / "unseen_sample.csv"

    assert main(["--data", str(data_path), "--output", str(out), "--rows", "40"]) == 0

    sample = pd.read_csv(out)
    assert len(sample) == 40
    assert TARGET not in sample.columns
    assert sample["transaction_id"].is_unique
    _, validation, _, _ = chronological_split(frame)
    assert sample["Time"].between(validation["Time"].min(), validation["Time"].max()).all()


def test_the_sample_never_reaches_into_the_test_partition(tmp_path: Path):
    frame = build_learnable_frame()
    data_path = tmp_path / "creditcard.csv"
    frame.to_csv(data_path, index=False)
    out = tmp_path / "sample.csv"
    main(["--data", str(data_path), "--output", str(out), "--rows", "10000"])  # more than validation holds

    _, validation, test, _ = chronological_split(frame)
    sample = pd.read_csv(out)
    assert len(sample) == len(validation)
    assert sample["Time"].max() < test["Time"].min()
