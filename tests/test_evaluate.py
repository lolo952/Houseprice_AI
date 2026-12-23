import json
from pathlib import Path

from app.evaluate import evaluate, same
from app.schemas import HouseFeatures

DATASET = Path("eval/messages.jsonl")


def test_comparaison_des_valeurs():
    assert same(5.5, 5.5) and same(None, None) and same("Maarif", "maarif")
    assert not same(None, 3) and not same(3, None) and not same(120, 12)


def test_un_llm_parfait_obtient_100_pour_cent():
    """Le LLM est un paramètre : ici, un faux qui rend toujours la bonne réponse."""
    attendus = {
        json.loads(line)["message"]: json.loads(line)["expected"]
        for line in DATASET.read_text(encoding="utf-8").splitlines()
    }

    def llm_parfait(message):
        return HouseFeatures(**attendus[message])

    metrics = evaluate(DATASET, extractor=llm_parfait)
    assert metrics["valid_rate"] == 1.0 and metrics["field_accuracy"] == 1.0
