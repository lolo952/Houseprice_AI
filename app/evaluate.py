"""Mesure la qualité de l'extraction sur eval/messages.jsonl.

Sans option, le vrai LLM est appelé : Ollama doit tourner (comptez 5 à 20 s par message).
"""

import json
import math
import time
from pathlib import Path

from pydantic import ValidationError

from app.nlp import extract_features
from app.rules import REQUIRED_FIELDS

DATASET = Path("eval/messages.jsonl")


def same(expected, got) -> bool:
    """Compare une valeur attendue à une valeur extraite (None = information absente)."""
    if expected is None or got is None:
        return expected is None and got is None
    if isinstance(expected, str):
        return str(got).casefold() == expected.casefold()
    return math.isclose(float(got), float(expected), rel_tol=0.01, abs_tol=0.01)


def evaluate(path: Path = DATASET, extractor=extract_features) -> dict:
    """Évalue `extractor` (le LLM est un paramètre, comme dans les tests)."""
    items = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    valid = fields_ok = 0
    seconds = []
    for item in items:
        start = time.perf_counter()
        try:
            values = extractor(item["message"]).model_dump()
        except (ValidationError, ValueError):
            values = None
        seconds.append(time.perf_counter() - start)
        if values is None:
            print(f"INVALIDE  {item['message'][:60]}")
            continue
        valid += 1
        correct = sum(same(item["expected"][name], values[name]) for name in REQUIRED_FIELDS)
        fields_ok += correct
        print(f"{correct}/{len(REQUIRED_FIELDS)} champs  {item['message'][:60]}")
    return {
        "messages": len(items),
        "valid_rate": round(valid / len(items), 3),
        "field_accuracy": round(fields_ok / (len(items) * len(REQUIRED_FIELDS)), 3),
        "avg_seconds": round(sum(seconds) / len(seconds), 2),
    }


if __name__ == "__main__":
    metrics = evaluate()
    print(json.dumps(metrics, indent=2))
    Path("metrics").mkdir(exist_ok=True)
    Path("metrics/eval.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
