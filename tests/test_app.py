import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import api, nlp
from app.schemas import HouseFeatures


def faux_llm(_description: str, temperature: float = 0) -> str:
    return json.dumps({
        "area_m2": 90,
        "bedrooms": 3,
        "bathrooms": 2,
        "age_years": 5,
        "distance_center_km": 4,
        "neighborhood": "Maarif",
    })


def test_extract_features_with_mock(monkeypatch):
    monkeypatch.setattr(nlp, "extract_raw_features", faux_llm)
    features = nlp.extract_features("Appartement de 90 m², 3 chambres à Maarif.")
    assert features.area_m2 == 90.0
    assert features.bedrooms == 3
    assert features.neighborhood == "Maarif"


def test_reject_negative_area():
    with pytest.raises(ValidationError):
        HouseFeatures(area_m2=-50)


def test_reject_negative_distance():
    with pytest.raises(ValidationError):
        HouseFeatures(distance_center_km=-3.5)


def test_reject_unknown_neighborhood():
    with pytest.raises(ValidationError):
        HouseFeatures(
            area_m2=90,
            bedrooms=3,
            bathrooms=2,
            age_years=5,
            distance_center_km=4,
            neighborhood="Casablanca",
        )


def test_api_health():
    client = TestClient(api.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_api_estimate_with_mock(monkeypatch):
    monkeypatch.setattr(nlp, "extract_raw_features", faux_llm)
    if not Path(api.MODEL_PATH).exists():
        class DummyModel:
            def predict(self, _x):
                return [1500000.0]

        monkeypatch.setattr(api, "get_model", lambda: DummyModel())

    client = TestClient(api.app)
    resp = client.post("/estimate", json={"message": "Appartement 90 m2 à Maarif"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["features"]["neighborhood"] == "Maarif"
    assert body["estimated_price_mad"] > 0
