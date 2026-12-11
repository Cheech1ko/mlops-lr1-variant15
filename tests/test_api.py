"""Проверки HTTP-интерфейса. TestClient вызывает приложение без сервера."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.predict import MODEL_FILE

client = TestClient(app)


def test_health() -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_invalid_value_is_rejected_before_model(record) -> None:
    bad = {**record, "time_in_hospital": 99}
    response = client.post("/predict", json={"records": [bad]})
    assert response.status_code == 422
    assert "time_in_hospital" in response.text


def test_unknown_age_bin_is_rejected(record) -> None:
    response = client.post("/predict", json={"records": [{**record, "age": "old"}]})
    assert response.status_code == 422


def test_empty_request_is_rejected() -> None:
    assert client.post("/predict", json={"records": []}).status_code == 422


def test_missing_model_gives_503(monkeypatch, record) -> None:
    def no_model():
        raise FileNotFoundError("models/model.joblib")

    monkeypatch.setattr("src.api.get_artifacts", no_model)
    response = client.post("/predict", json={"records": [record]})
    assert response.status_code == 503


def test_predict_returns_one_label_per_record(monkeypatch, fitted, record) -> None:
    monkeypatch.setattr("src.api.get_artifacts", lambda: fitted)
    other = {**record, "age": "[30-40)", "time_in_hospital": 2}
    response = client.post("/predict", json={"records": [record, other]})
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 2
    assert set(body["predictions"]) <= {"<30", ">30", "NO"}


@pytest.mark.skipif(not MODEL_FILE.exists(), reason="обученной модели нет")
def test_real_model_predicts(record) -> None:
    response = client.post("/predict", json={"records": [record]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1
