import joblib
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ValidationError

from app import nlp

MODEL_PATH = "models/model.joblib"
REQUIRED_FIELDS = [
    "area_m2",
    "bedrooms",
    "bathrooms",
    "age_years",
    "distance_center_km",
    "neighborhood",
]

app = FastAPI(title="HousePrice_AI API", version="1.0")
_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


class EstimateRequest(BaseModel):
    message: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/estimate")
def estimate(payload: EstimateRequest) -> dict:
    try:
        features = nlp.extract_features(payload.message)
    except requests.exceptions.RequestException as err:
        raise HTTPException(status_code=503, detail=f"Ollama indisponible : {err}") from err
    except ValidationError as err:
        raise HTTPException(status_code=422, detail=err.errors()) from err

    values = features.model_dump()
    missing = [name for name in REQUIRED_FIELDS if values.get(name) is None]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={"missing_fields": missing, "extracted": values},
        )

    X = pd.DataFrame([values], columns=REQUIRED_FIELDS)
    prediction = float(get_model().predict(X)[0])
    return {
        "features": values,
        "estimated_price_mad": round(prediction, 2),
    }
