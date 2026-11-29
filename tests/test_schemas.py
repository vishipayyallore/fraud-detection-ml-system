"""Tests for the request and response schemas: valid payloads pass, malformed payloads are rejected."""

import pytest
from pydantic import ValidationError

from serving.schemas import PredictionResponse, TransactionRequest
from tests.helpers import raw_payload


@pytest.fixture
def payload(learnable_frame):
    return raw_payload(learnable_frame, 5)


def test_a_valid_payload_is_accepted(payload):
    request = TransactionRequest(**payload)
    assert request.Amount == payload["Amount"]
    assert request.transaction_id is None


def test_an_optional_transaction_id_is_kept(payload):
    assert TransactionRequest(**payload, transaction_id="tx-1").transaction_id == "tx-1"


def test_a_missing_feature_is_rejected(payload):
    del payload["V12"]
    with pytest.raises(ValidationError, match="V12"):
        TransactionRequest(**payload)


def test_an_unknown_field_is_rejected(payload):
    with pytest.raises(ValidationError, match="surprise"):
        TransactionRequest(**payload, surprise=1)


def test_a_negative_amount_is_rejected(payload):
    payload["Amount"] = -5.0
    with pytest.raises(ValidationError, match="Amount"):
        TransactionRequest(**payload)


def test_an_absurdly_large_amount_is_rejected(payload):
    payload["Amount"] = 1e12
    with pytest.raises(ValidationError, match="Amount"):
        TransactionRequest(**payload)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected(payload, bad):
    payload["V3"] = bad
    with pytest.raises(ValidationError, match="V3"):
        TransactionRequest(**payload)


def test_a_non_numeric_feature_is_rejected(payload):
    payload["V1"] = "high"
    with pytest.raises(ValidationError, match="V1"):
        TransactionRequest(**payload)


def test_a_negative_time_is_rejected(payload):
    payload["Time"] = -1.0
    with pytest.raises(ValidationError, match="Time"):
        TransactionRequest(**payload)


def test_the_response_schema_requires_its_fields():
    response = PredictionResponse(
        transaction_id=None, fraud_probability=0.25, is_fraud=False, threshold=0.5, model="m", fallback_used=False
    )
    assert response.warning is None
    with pytest.raises(ValidationError):
        PredictionResponse(fraud_probability=0.25)
