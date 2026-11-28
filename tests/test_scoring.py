"""Tests for the scorer: vectorised and single scoring, robustness to bad values, and the fallback when scoring fails."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from serving.scoring import Scorer
from src.data_pipeline import TARGET, prepare_features
from src.train import load_artifacts
from tests.helpers import raw_payload


class BrokenModel:
    def predict_proba(self, features):
        raise RuntimeError("model exploded")


@pytest.fixture(scope="module")
def scorer(artifact_dir):
    return Scorer(artifact_dir)


def test_score_frame_matches_the_model_and_the_saved_threshold(scorer, artifact_dir, learnable_frame):
    model, card = load_artifacts(artifact_dir)
    frame = learnable_frame.drop(columns=[TARGET]).head(200)

    scored = scorer.score_frame(frame)

    expected = model.predict_proba(prepare_features(frame))[:, 1]
    assert np.allclose(scored["fraud_probability"], expected)
    assert (scored["is_fraud"] == (expected >= card["threshold"])).all()
    assert scored.index.equals(frame.index)


def test_score_frame_imputes_missing_values_instead_of_failing(scorer, learnable_frame):
    frame = learnable_frame.drop(columns=[TARGET]).head(20).copy()
    frame.loc[frame.index[3], ["V1", "V7", "Amount"]] = np.nan
    scored = scorer.score_frame(frame)
    assert np.isfinite(scored["fraud_probability"]).all()


def test_score_frame_survives_an_extreme_amount(scorer, learnable_frame):
    frame = learnable_frame.drop(columns=[TARGET]).head(5).copy()
    frame.loc[frame.index[0], "Amount"] = 1e9
    scored = scorer.score_frame(frame)
    assert scored["fraud_probability"].between(0, 1).all()


def test_score_frame_names_the_missing_columns(scorer, learnable_frame):
    frame = learnable_frame.drop(columns=[TARGET, "V9", "Amount"]).head(5)
    with pytest.raises(ValueError, match="V9"):
        scorer.score_frame(frame)


def test_score_one_returns_the_response_fields(scorer, learnable_frame):
    result = scorer.score_one({**raw_payload(learnable_frame, 10), "transaction_id": "tx-9"})
    assert result["transaction_id"] == "tx-9"
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert isinstance(result["is_fraud"], bool)
    assert result["fallback_used"] is False and result["warning"] is None
    assert result["threshold"] == scorer.threshold


def test_a_failing_model_triggers_the_prior_fallback(artifact_dir, learnable_frame):
    _, card = load_artifacts(artifact_dir)
    broken = Scorer(artifact_dir)
    broken.load()
    broken._model = BrokenModel()  # the scorer must still answer, with the training fraud rate

    result = broken.score_one(raw_payload(learnable_frame, 0))

    prior = card["split"]["train_fraud"] / card["split"]["train_rows"]
    assert result["fallback_used"] is True
    assert result["fraud_probability"] == pytest.approx(prior)
    assert result["is_fraud"] is False
    assert "fallback" in result["warning"].lower()


def test_missing_artifacts_raise_a_clear_error(tmp_path: Path, learnable_frame):
    empty = Scorer(tmp_path)
    assert empty.available() is False
    with pytest.raises(FileNotFoundError, match="model.joblib"):
        empty.score_one(raw_payload(learnable_frame, 0))


def test_score_frame_accepts_a_frame_with_the_label_column_present(scorer, learnable_frame):
    scored = scorer.score_frame(learnable_frame.head(10))
    assert len(scored) == 10 and isinstance(scored, pd.DataFrame)
