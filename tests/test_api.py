from __future__ import annotations

import io

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import PredictionResponse


class DummyClassifier:
    def __init__(self) -> None:
        self._catalog = [
            {
                "label": "tipo_a",
                "display_name": "Surtidor Tipo A",
                "description": "Modelo de prueba",
            }
        ]

    def predict_image(self, data: bytes) -> PredictionResponse:
        return PredictionResponse(
            label="tipo_a",
            confidence=0.87,
            display_name="Surtidor Tipo A",
            description="Modelo de prueba",
            similar_labels=["tipo_b"],
        )

    def get_catalog(self) -> list[dict[str, str]]:
        return self._catalog


client = TestClient(app)


def setup_module() -> None:
    from app.api.dependencies import get_classifier_service

    app.dependency_overrides[get_classifier_service] = lambda: DummyClassifier()


def teardown_module() -> None:
    app.dependency_overrides.clear()


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_endpoint() -> None:
    fake_image = io.BytesIO(b"fake-bytes")
    response = client.post(
        "/predict",
        files={"file": ("surtidor.jpg", fake_image.getvalue(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "tipo_a"
    assert body["confidence"] == 0.87
    assert body["similar_labels"] == ["tipo_b"]


def test_catalog_endpoint() -> None:
    response = client.get("/catalog")
    assert response.status_code == 200
    body = response.json()
    assert body["items"][0]["label"] == "tipo_a"
