"""Tests de l'extraction avec un FAUX LLM : aucun appel à Ollama, résultat instantané."""
import pytest
from pydantic import ValidationError

from app.nlp import extract_features
from app.rules import missing_fields
from tests.conftest import RAW_COMPLET


def faux_llm(monkeypatch, reponse: str):
    """Remplace l'appel réel à Ollama par une réponse écrite à l'avance."""
    monkeypatch.setattr("app.nlp.extract_raw_features", lambda message: reponse)


def test_description_complete_est_extraite(monkeypatch):
    faux_llm(monkeypatch, RAW_COMPLET)
    features = extract_features("peu importe : le LLM est simulé")
    assert features.area_m2 == 120 and features.neighborhood == "Maarif"


def test_information_manquante_est_detectee(monkeypatch):
    faux_llm(monkeypatch, '{"area_m2": 90, "bedrooms": 2}')
    values = extract_features("message incomplet").model_dump()
    assert "neighborhood" in missing_fields(values)


@pytest.mark.parametrize(
    "reponse",
    [
        '{"area_m2": -50}',
        '{"area_m2": 100, "couleur": "bleu"}',
        "Voici le JSON demandé : {...}",
    ],
    ids=["surface négative", "champ inconnu", "texte au lieu de JSON"],
)
def test_reponse_invalide_refusee(monkeypatch, reponse):
    faux_llm(monkeypatch, reponse)
    with pytest.raises(ValidationError):
        extract_features("message")


def test_quartier_inconnu_refuse(monkeypatch):
    """Spécification : un quartier hors de la liste connue du modèle doit être refusé."""
    faux_llm(monkeypatch, '{"area_m2": 100, "neighborhood": "Casablanca"}')
    with pytest.raises(ValidationError):
        extract_features("message")


def test_distance_negative_refusee(monkeypatch):
    faux_llm(monkeypatch, '{"area_m2": 100, "distance_center_km": -3}')
    with pytest.raises(ValidationError):
        extract_features("message")
