"""Service HousePrice AI : une description libre en entrée, un prix estimé en sortie."""

import logging
import os
import time
from pathlib import Path

import joblib
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError

from app.nlp import extract_features
from app.rules import REQUIRED_FIELDS, missing_fields

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("housepriceai")

app = FastAPI(title="HousePrice AI")


class Description(BaseModel):
    message: str = Field(min_length=10, max_length=500)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency = (time.perf_counter() - start) * 1000
    # Le texte des messages n'est jamais journalisé : il peut contenir des données personnelles.
    logger.info(
        '{"path": "%s", "status": %d, "latency_ms": %.1f}',
        request.url.path,
        response.status_code,
        latency,
    )
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/estimate")
def estimate(body: Description):
    try:
        features = extract_features(body.message)
    except ValidationError as error:
        raise HTTPException(status_code=422, detail="Données extraites invalides") from error
    except requests.RequestException as error:
        raise HTTPException(status_code=503, detail="LLM indisponible") from error
    values = features.model_dump()
    missing = missing_fields(values)
    if missing:
        return {"status": "incomplete", "missing": missing, "features": values}
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    price = float(model.predict(pd.DataFrame([values], columns=REQUIRED_FIELDS))[0])
    return {"status": "ok", "features": values, "price_mad": round(price, 2)}
