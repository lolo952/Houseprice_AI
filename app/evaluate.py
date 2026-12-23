import time

from pydantic import ValidationError

from app.nlp import extract_raw_features
from app.schemas import HouseFeatures

EVAL_DATASET = [
    {
        "text": "Appartement de 90 m², 3 chambres, 2 salles de bain, âgé de 5 ans, à 4 km du centre, quartier Maarif.",
        "expected": {
            "area_m2": 90.0,
            "bedrooms": 3,
            "bathrooms": 2,
            "age_years": 5.0,
            "distance_center_km": 4.0,
            "neighborhood": "Maarif",
        },
    },
    {
        "text": "Villa à Ain Sebaa de 220 m², 5 chambres, 3 salles de bain, construite il y a 12 ans, à 9.5 km du centre.",
        "expected": {
            "area_m2": 220.0,
            "bedrooms": 5,
            "bathrooms": 3,
            "age_years": 12.0,
            "distance_center_km": 9.5,
            "neighborhood": "Ain Sebaa",
        },
    },
    {
        "text": "Studio neuf au Centre de 45 m2 avec 1 chambre, 1 salle de bain, 0 an, à 0.5 km du centre-ville.",
        "expected": {
            "area_m2": 45.0,
            "bedrooms": 1,
            "bathrooms": 1,
            "age_years": 0.0,
            "distance_center_km": 0.5,
            "neighborhood": "Centre",
        },
    },
    {
        "text": "Maison à Sidi Maarouf de 160 m², 4 chambres, 2 salles de bain, 15 ans, à 8 km du centre.",
        "expected": {
            "area_m2": 160.0,
            "bedrooms": 4,
            "bathrooms": 2,
            "age_years": 15.0,
            "distance_center_km": 8.0,
            "neighborhood": "Sidi Maarouf",
        },
    },
    {
        "text": "Je souhaite acheter à Maarif une maison de 120 mètres carrés, comprenant trois chambres et deux salles de bain. Elle a dix ans et se situe à cinq kilomètres et demi du centre.",
        "expected": {
            "area_m2": 120.0,
            "bedrooms": 3,
            "bathrooms": 2,
            "age_years": 10.0,
            "distance_center_km": 5.5,
            "neighborhood": "Maarif",
        },
    },
]


def evaluate() -> dict[str, float]:
    valid_count = 0
    correct_fields = 0
    total_fields = 0
    total_seconds = 0.0

    for idx, sample in enumerate(EVAL_DATASET, start=1):
        t0 = time.perf_counter()
        raw = extract_raw_features(sample["text"])
        elapsed = time.perf_counter() - t0
        total_seconds += elapsed

        expected = sample["expected"]
        total_fields += len(expected)

        try:
            parsed = HouseFeatures.model_validate_json(raw)
            valid_count += 1
            actual = parsed.model_dump()
            matches = sum(1 for k, v in expected.items() if actual.get(k) == v)
            correct_fields += matches
            print(f"[{idx}] VALID ({elapsed:.2f}s) {matches}/{len(expected)} champs OK -> {actual}")
        except ValidationError as err:
            print(f"[{idx}] INVALID ({elapsed:.2f}s) -> {err.errors()[0]['msg']} | raw={raw}")

    n = len(EVAL_DATASET)
    metrics = {
        "valid_rate": valid_count / n,
        "field_accuracy": correct_fields / total_fields,
        "avg_seconds": total_seconds / n,
    }
    print("\n--- RÉSULTATS ÉVALUATION ---")
    print(f"valid_rate     : {metrics['valid_rate']:.2%}")
    print(f"field_accuracy : {metrics['field_accuracy']:.2%}")
    print(f"avg_seconds    : {metrics['avg_seconds']:.2f} s")
    return metrics


if __name__ == "__main__":
    evaluate()
