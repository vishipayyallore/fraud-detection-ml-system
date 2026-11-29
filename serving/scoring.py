"""Load the saved pipeline once and score transactions, one at a time or as a vectorised frame.

Both the API and the batch CLI use this, so they cannot drift apart. If the model fails on a request, `score_one`
returns the training fraud rate as a clearly marked fallback instead of an error (handout, phase 4).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_pipeline import VALUE_COLUMNS, prepare_features
from src.train import load_artifacts

LOGGER = logging.getLogger("scoring")
SCORING_COLUMNS = ["Time", *VALUE_COLUMNS, "Amount"]
FALLBACK_WARNING = (
    "Model scoring failed; fallback prior probability returned (not a model score). Route this transaction to manual review."
)


class Scorer:
    """Holds the fitted pipeline and model card; artifacts load lazily so importing the service never needs them."""

    def __init__(self, artifact_dir: str | Path = "artifacts") -> None:
        self.artifact_dir = Path(artifact_dir)
        self._model: Any = None
        self._card: dict[str, Any] | None = None

    def load(self) -> None:
        if self._model is None:
            self._model, self._card = load_artifacts(self.artifact_dir)

    def available(self) -> bool:
        """True when the artifacts load and the card holds what scoring needs; used by /health and /predict.

        Any failure (missing, corrupt or incomplete files) counts as unavailable, so the service degrades to 503
        instead of a bare 500.
        """
        try:
            self.load()
            _ = (self.threshold, self.model_name, self.prior)
        except Exception:
            LOGGER.exception("model artifacts could not be loaded from %s", self.artifact_dir)
            self._model, self._card = None, None
            return False
        return True

    @property
    def threshold(self) -> float:
        self.load()
        return float(self._card["threshold"])

    @property
    def model_name(self) -> str:
        self.load()
        return str(self._card["model"])

    @property
    def prior(self) -> float:
        """Fraud rate in the training partition: the fallback probability."""
        self.load()
        split = self._card["split"]
        return float(split["train_fraud"] / split["train_rows"])

    def score_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Probability and decision for every row of raw transactions (extra columns, such as the label, are ignored).

        Missing values are imputed by the fitted preprocessing; a missing column is an error.
        """
        self.load()
        missing = [column for column in SCORING_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"missing columns: {', '.join(missing)}")
        probabilities = self._model.predict_proba(prepare_features(frame))[:, 1]
        return pd.DataFrame(
            {"fraud_probability": probabilities, "is_fraud": probabilities >= self.threshold}, index=frame.index
        )

    def score_one(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Score one validated transaction; on any model failure return the marked prior fallback."""
        self.load()  # missing artifacts raise FileNotFoundError: there is no prior to fall back on
        base = {"transaction_id": payload.get("transaction_id"), "threshold": self.threshold, "model": self.model_name}
        try:
            row = pd.DataFrame([{column: payload[column] for column in SCORING_COLUMNS}])
            scored = self.score_frame(row).iloc[0]
        except KeyError as error:
            raise ValueError(f"missing field: {error.args[0]}") from error
        except Exception:
            LOGGER.exception("model scoring failed; returning the prior fallback")
            return {
                **base,
                "fraud_probability": self.prior,
                "is_fraud": False,
                "fallback_used": True,
                "warning": FALLBACK_WARNING,
            }
        return {
            **base,
            "fraud_probability": float(scored["fraud_probability"]),
            "is_fraud": bool(scored["is_fraud"]),
            "fallback_used": False,
            "warning": None,
        }
