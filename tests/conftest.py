"""Shared fixtures: a small synthetic frame shaped like creditcard.csv whose fraud rows carry a learnable signal."""

import pandas as pd
import pytest

from src.data_pipeline import chronological_split
from tests.helpers import build_learnable_frame


@pytest.fixture(scope="session")
def learnable_frame() -> pd.DataFrame:
    return build_learnable_frame()


@pytest.fixture(scope="session")
def learnable_split(learnable_frame):
    train, validation, test, _ = chronological_split(learnable_frame)
    return train, validation, test


@pytest.fixture(scope="session")
def artifact_dir(tmp_path_factory, learnable_frame):
    """Real artifacts from a quick training run on the synthetic frame, for the serving tests."""
    from src.train import run_training

    root = tmp_path_factory.mktemp("trained")
    data_path = root / "creditcard.csv"
    learnable_frame.to_csv(data_path, index=False)
    run_training(data_path, root / "artifacts", seed=42, grid=[{"n_estimators": 30, "learning_rate": 0.1, "num_leaves": 7}])
    return root / "artifacts"
