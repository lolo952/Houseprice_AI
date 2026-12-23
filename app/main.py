import joblib
import pandas as pd
import requests
from pydantic import ValidationError

from app.nlp import extract_features

MODEL_PATH = "models/model.joblib"
model = joblib.load(MODEL_PATH)

REQUIRED_FIELDS = [
    "area_m2",
    "bedrooms",
    "bathrooms",
    "age_years",
    "distance_center_km",
    "neighborhood",
]


def main():
    message = input("Décrivez le logement : ")
    try:
        features = extract_features(message)
        values = features.model_dump()

        print("\nCaractéristiques extraites et validées :")
        print(values)

        missing = [name for name in REQUIRED_FIELDS if values.get(name) is None]
        if missing:
            print("\nInformations manquantes :", ", ".join(missing))
            print("Complétez la description avant la prédiction.")
            return

        X = pd.DataFrame([values], columns=REQUIRED_FIELDS)
        prediction = model.predict(X)[0]
        print(f"\nPrix estimé : {prediction:,.2f} MAD")
    except requests.exceptions.ConnectionError:
        print(
            "\nErreur de connexion : impossible de joindre Ollama sur "
            "http://localhost:11434. Vérifiez qu'Ollama est démarré."
        )
    except ValidationError as error:
        print("\nDonnées invalides (rejetées par Pydantic) :")
        print(error)
    except (requests.exceptions.RequestException, ValueError, KeyError) as error:
        print("\nImpossible de traiter la demande :", error)


if __name__ == "__main__":
    main()
