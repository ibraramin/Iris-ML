import os
import pytest
from fastapi.testclient import TestClient
from src.app import app
from src.train import train_model

client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def setup_model():
    train_model()
    yield


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_endpoint():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "species_id" in data
    assert "species_name" in data
    assert isinstance(data["species_id"], int)
