import pytest
import requests

import app.api as api
from tests.conftest import RAW_COMPLET

MESSAGE = "Je cherche une maison à Maarif de 120 m2, 3 chambres, 2 salles de bain."


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_estimation_complete(client, monkeypatch):
    monkeypatch.setattr("app.nlp.extract_raw_features", lambda message: RAW_COMPLET)
    body = client.post("/estimate", json={"message": MESSAGE}).json()
    assert body["status"] == "ok" and body["price_mad"] > 0


def test_estimation_incomplete(client, monkeypatch):
    monkeypatch.setattr("app.nlp.extract_raw_features", lambda message: '{"area_m2": 90}')
    body = client.post("/estimate", json={"message": MESSAGE}).json()
    assert body["status"] == "incomplete" and "neighborhood" in body["missing"]


def test_llm_indisponible_renvoie_503(client, monkeypatch):
    def llm_arrete(message):
        raise requests.ConnectionError("Ollama est arrêté")

    monkeypatch.setattr("app.nlp.extract_raw_features", llm_arrete)
    assert client.post("/estimate", json={"message": MESSAGE}).status_code == 503


@pytest.mark.parametrize("message", ["court", "x" * 501], ids=["trop court", "trop long"])
def test_message_hors_limites_refuse(client, message):
    assert client.post("/estimate", json={"message": message}).status_code == 422


def test_sans_modele_le_service_repond_503(client, monkeypatch):
    monkeypatch.setattr(api, "model", None)
    monkeypatch.setattr("app.nlp.extract_raw_features", lambda message: RAW_COMPLET)
    assert client.post("/estimate", json={"message": MESSAGE}).status_code == 503


def test_reponse_invalide_llm_renvoie_422(client, monkeypatch):
    monkeypatch.setattr("app.nlp.extract_raw_features", lambda message: '{"area_m2": -50}')
    assert client.post("/estimate", json={"message": MESSAGE}).status_code == 422
