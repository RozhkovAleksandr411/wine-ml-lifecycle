import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.prepare import load_eval


@pytest.fixture
def client(tmp_path, monkeypatch):
    model = Mock()
    model.predict.return_value = [1]

    selection = {
        "model_name": "wine-classifier",
        "model_version": 2,
        "selected_variant": "candidate",
        "selected_run_id": "test_run"
    }

    (tmp_path / "selection.json").write_text(
        json.dumps(selection), encoding="utf-8"
    )

    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setattr("src.app.sio.load", lambda path: model)

    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_version(client):
    response = client.get("/version")

    assert response.status_code == 200
    assert response.json() == {
        "model_name": "wine-classifier",
        "model_version": 2,
        "variant": "candidate",
        "run_id": "test_run"
    }


def test_predict(client):
    case = next(case for case in load_eval() if case["id"] == 43)

    response = client.post("/predict", json=case["input"])
    result = response.json()

    assert response.status_code == 200
    assert result["prediction"] == case["expected"]
    assert result["model_version"] == 2
    assert result["request_id"] == response.headers["X-Request-ID"]
    app.state.model.predict.assert_called_once()


@pytest.mark.parametrize("case_id", [179, 180])
def test_invalid_input(client, case_id):
    case = next(case for case in load_eval() if case["id"] == case_id)

    response = client.post("/predict", json=case["input"])

    assert response.status_code == case["expected"]
    app.state.model.predict.assert_not_called()


def test_empty_body(client):
    response = client.post("/predict")

    assert response.status_code == 422
    app.state.model.predict.assert_not_called()


def test_extra_field(client, caplog):
    case = next(case for case in load_eval() if case["id"] == 43)
    payload = {**case["input"], "extra": "private_test_marker"}

    with caplog.at_level("INFO", logger="wine_service"):
        response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "private_test_marker" not in response.text
    assert "private_test_marker" not in caplog.text
    assert response.headers["X-Request-ID"] in caplog.text
    app.state.model.predict.assert_not_called()