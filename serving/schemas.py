"""Request and response schemas for the online service. Malformed payloads are rejected before any scoring."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.data_pipeline import VALUE_COLUMNS

# Bounds are sanity limits, not business rules: they reject obviously corrupt values (negative or absurd amounts,
# non-finite numbers) while accepting everything the training data contains (Amount tops out near 25,700).
MAX_AMOUNT = 1_000_000.0
MAX_TIME_SECONDS = 1_000_000_000.0

_fields: dict = {
    "transaction_id": (str | None, Field(default=None, max_length=64)),
    "Time": (float, Field(ge=0, le=MAX_TIME_SECONDS, allow_inf_nan=False)),
    **{name: (float, Field(allow_inf_nan=False)) for name in VALUE_COLUMNS},
    "Amount": (float, Field(ge=0, le=MAX_AMOUNT, allow_inf_nan=False)),
}

# `extra="forbid"` turns a misspelt or unexpected field into a 422 instead of silently ignoring it.
TransactionRequest = create_model("TransactionRequest", __config__=ConfigDict(extra="forbid"), **_fields)


class PredictionResponse(BaseModel):
    """The answer for one transaction. `fallback_used` is true when the model could not score and a prior was returned."""

    transaction_id: str | None
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model: str
    fallback_used: bool
    warning: str | None = None
