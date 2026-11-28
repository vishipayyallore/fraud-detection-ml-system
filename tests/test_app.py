"""Tests for the FastAPI service: /health, /predict, 422 on malformed payloads and graceful degradation."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from serving.scoring import Scorer
from tests.helpers import raw_payload


class BrokenModel:
    def predict_proba(self, features):
        raise RuntimeError("model exploded")


@pytest.fixture(scope="module")
def client(artifact_dir):
    return TestClient(create_app(Scorer(artifact_dir)))


@pytest.fixture
def payload(learnable_frame):
    return raw_payload(learnable_frame, 12)


def test_health_reports_the_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and "model" in body and "threshold" in body


def test_health_is_degraded_when_the_artifacts_are_missing(tmp_path: Path):
    response = TestClient(create_app(Scorer(tmp_path))).get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_predict_returns_a_probability_and_a_decision(client, payload):
    response = client.post("/predict", json={**payload, "transaction_id": "abc"})
    assert response.status_code == 200
    body = response.json()
    assert body["transaction_id"] == "abc"
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)
    assert body["fallback_used"] is False


def test_predict_adds_a_processing_time_header(client, payload):
    assert float(client.post("/predict", json=payload).headers["x-process-time-ms"]) >= 0


def test_predict_rejects_a_missing_field_with_422(client, payload):
    del payload["V5"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "V5" in response.text


def test_predict_rejects_a_negative_amount_with_422(client, payload):
    payload["Amount"] = -1
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_a_wrong_type_with_422(client, payload):
    payload["V2"] = "not a number"
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_an_unknown_field_with_422(client, payload):
    assert client.post("/predict", json={**payload, "extra": 1}).status_code == 422


def test_predict_rejects_a_body_that_is_not_json_with_422(client):
    response = client.post("/predict", content="not json", headers={"content-type": "application/json"})
    assert response.status_code == 422


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_predict_rejects_a_non_finite_json_literal_with_422(client, payload, literal):
    # Python's JSON parser accepts these non-standard literals; the 422 body must still serialise (found in review).
    body = json.dumps({**payload, "V1": 0.0}).replace('"V1": 0.0', f'"V1": {literal}')
    response = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert ["body", "V1"] in [error["loc"] for error in response.json()["detail"]]


def test_predict_falls_back_to_the_prior_when_scoring_fails(artifact_dir, payload):
    scorer = Scorer(artifact_dir)
    scorer.load()
    scorer._model = BrokenModel()
    response = TestClient(create_app(scorer)).post("/predict", json=payload)
    assert response.status_code == 200  # a valid request is answered, never a bare 500
    assert response.json()["fallback_used"] is True


def test_predict_answers_503_when_there_are_no_artifacts_at_all(tmp_path: Path, payload):
    response = TestClient(create_app(Scorer(tmp_path))).post("/predict", json=payload)
    assert response.status_code == 503
    assert "model" in response.json()["detail"].lower()
    assert str(tmp_path) not in response.json()["detail"]  # no local file paths in a response


def test_corrupt_artifacts_degrade_to_503_instead_of_500(tmp_path: Path, payload):
    (tmp_path / "model.joblib").write_bytes(b"not a joblib file")
    (tmp_path / "model_card.json").write_text("{}", encoding="utf-8")
    client = TestClient(create_app(Scorer(tmp_path)))
    assert client.get("/health").status_code == 503
    response = client.post("/predict", json=payload)
    assert response.status_code == 503
    assert str(tmp_path) not in response.json()["detail"]


def test_predict_accepts_an_extreme_but_valid_feature_value(client, payload):
    # Characterization test added after review: the report's robustness table claims this behaviour.
    payload["V1"] = 1_000_000.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert 0.0 <= response.json()["fraud_probability"] <= 1.0
