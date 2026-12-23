import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import app.api as api
from app.rules import REQUIRED_FIELDS

RAW_COMPLET = (
    '{"area_m2": 120, "bedrooms": 3, "bathrooms": 2, "age_years": 10, '
    '"distance_center_km": 5.5, "neighborhood": "Maarif"}'
)


@pytest.fixture(scope="session")
def fake_model():
    """Un tout petit modèle entraîné sur 8 lignes : suffisant pour tester le service."""
    rows = pd.DataFrame(
        {
            "area_m2": [50, 70, 90, 110, 130, 150, 170, 190],
            "bedrooms": [1, 2, 2, 3, 3, 4, 4, 5],
            "bathrooms": [1, 1, 2, 2, 2, 3, 3, 3],
            "age_years": [30, 25, 20, 15, 10, 8, 5, 2],
            "distance_center_km": [15, 12, 10, 8, 6, 5, 3, 2],
            "neighborhood": ["Centre", "Maarif"] * 4,
        }
    )[REQUIRED_FIELDS]
    prices = rows["area_m2"] * 12000
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["neighborhood"])],
        remainder="passthrough",
    )
    return Pipeline([("prep", prep), ("reg", LinearRegression())]).fit(rows, prices)


@pytest.fixture()
def client(monkeypatch, fake_model):
    monkeypatch.setattr(api, "model", fake_model)
    return TestClient(api.app)
