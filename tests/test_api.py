"""Testes de integração dos endpoints FastAPI."""

import pytest


def test_health_returns_200(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert "status" in body
    assert "model_loaded" in body
    assert "model_version" in body


def test_info_returns_200_when_model_loaded(client):
    r = client.get("/info")
    assert r.status_code == 200
    data = r.json()
    assert data["algorithm"]
    assert isinstance(data["feature_names"], list)
    assert len(data["feature_names"]) > 0
    assert "metrics" in data


def test_predict_returns_valid_prediction(client, valid_predict_payload):
    r = client.post("/predict", json=valid_predict_payload)
    assert r.status_code == 200
    data = r.json()
    assert "subscribed" in data
    assert "probability_subscribed" in data
    assert 0.0 <= data["probability_subscribed"] <= 1.0
    assert isinstance(data["subscribed"], bool)


def test_predict_invalid_payload_returns_422(client, valid_predict_payload):
    bad = {**valid_predict_payload, "age": 200}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_extra_field_returns_422(client, valid_predict_payload):
    r = client.post(
        "/predict",
        json={**valid_predict_payload, "campo_extra": 1},
    )
    assert r.status_code == 422


def test_info_returns_503_when_model_unavailable(monkeypatch, client):
    monkeypatch.setattr("app.model.is_loaded", lambda: False)
    r = client.get("/info")
    assert r.status_code == 503


def test_predict_returns_503_when_model_unavailable(monkeypatch, client, valid_predict_payload):
    monkeypatch.setattr("app.model.is_loaded", lambda: False)
    r = client.post("/predict", json=valid_predict_payload)
    assert r.status_code == 503
