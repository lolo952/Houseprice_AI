# Compte Rendu — Atelier 8 : Intégrer un LLM local dans HousePrice_AI

**Module :** Développement et déploiement d'applications intelligentes  
**Encadrante :** Pr. Soukaina Gouraguine  
**Année Universitaire :** 2026 - 2027  
**Modèle Ollama utilisé :** `qwen2.5:1.5b` (`65ec06548149`, 986 MB)  
**Modèle ML utilisé :** `models/model.joblib` (pipeline scikit-learn entraîné dans l'atelier 7)

---

## 1. Vérification de l'environnement et d'Ollama

- `ollama --version` : `ollama version is 0.40.16`
- `ollama list` : `qwen2.5:1.5b` présent (`65ec06548149`, 986 MB)
- `python -c "import requests, pydantic, pandas, joblib; print('Dépendances OK')"` : `Dépendances OK`
- `requirements.txt` mis à jour avec `requests` et `pydantic`.
- `models/model.joblib` présent.

---

## 2. Étape 1 — Découvrir Ollama et appeler le LLM (`app/llm_test.py`)

Exécution de `python -m app.llm_test` :
> « Un logement immobilier est un immeuble ou un appartement résidentiel utilisé exclusivement pour le logement, ne faisant pas partie d'une activité économique. »

### Réponses aux questions (1 à 3)
1. **Quel est le rôle d'Ollama ?**  
   Ollama permet de télécharger, gérer et exécuter localement des modèles de langage (LLM) et d'exposer une API HTTP locale pour les interroger depuis une application.
2. **À quoi sert l'adresse `http://localhost:11434` ?**  
   C'est l'adresse du serveur HTTP local d'Ollama sur laquelle l'application Python envoie ses requêtes (`POST /api/chat`).
3. **Quelle différence entre le message envoyé et la réponse reçue ?**  
   Le message envoyé est une requête JSON structurée contenant le nom du modèle, l'historique des messages (`role`, `content`) et les options (`stream: False`). La réponse reçue est un JSON renvoyé par Ollama contenant notamment `message.content` (le texte généré par le modèle) et des métadonnées d'exécution.

---

## 3. Étape 2 — Extraire les caractéristiques d'un logement (`app/nlp.py`)

Exécution de `python -m app.nlp` sur `"Maison à Maarif de 120 m2, 3 chambres, 2 salles de bain, 10 ans, à 5.5 km du centre."` :

```json
{
  "area_m2": 120,
  "bedrooms": 3,
  "bathrooms": 2,
  "age_years": 10,
  "distance_center_km": 5.5,
  "neighborhood": "Maarif"
}
```

### Réponses aux questions (4 à 6)
4. **Pourquoi demander un JSON plutôt qu'une phrase ?**  
   Le format JSON est structuré (paires clé-valeur) et directement exploitable par un programme Python (parsing, validation Pydantic, passage au DataFrame), contrairement à une phrase libre.
5. **Pourquoi demander au modèle de ne pas inventer les informations absentes ?**  
   Parce qu'un LLM peut « halluciner » des valeurs plausibles si on ne l'en empêche pas, ce qui fausserait ensuite la prédiction immobilière. Une donnée absente doit rester `null`.
6. **Que doit faire l'application si la surface ou le quartier manque ?**  
   Elle doit bloquer l'appel au modèle ML, signaler les champs manquants à l'utilisateur et lui demander de compléter sa description.

---

## 4. Étape 3 — Valider les données avec Pydantic (`app/schemas.py`)

### Exemple de validation réussie
```python
HouseFeatures.model_validate({
    "area_m2": 120, "bedrooms": 3, "bathrooms": 2,
    "age_years": 10, "distance_center_km": 5.5, "neighborhood": "Maarif"
})
# -> area_m2=120.0 bedrooms=3 bathrooms=2 age_years=10.0 distance_center_km=5.5 neighborhood='Maarif'
```

### Exemple de validation rejetée (`area_m2 = -50`)
```text
1 validation error for HouseFeatures
area_m2
  Input should be greater than 0 [type=greater_than, input_value=-50, input_type=int]
```

### Réponses aux questions (7 à 9)
7. **Une réponse JSON syntaxiquement correcte est-elle forcément correcte ?**  
   Non : un JSON valide peut contenir des types erronés, des champs inattendus, des valeurs impossibles (surface négative) ou des valeurs mal extraites par le LLM.
8. **Que vérifie Pydantic ? Que ne peut-il pas vérifier ?**  
   Pydantic vérifie la structure (aucun champ supplémentaire grâce à `extra="forbid"`), les types (`float`, `int`, `str`, `None`) et les contraintes (`gt=0`, `ge=0`, `le=200`). Il ne peut pas vérifier la véracité métier dans le monde réel (ex. si le quartier `"un quartier calme"` est un vrai quartier ou si le LLM a confondu `5,5 km` avec `0.5 km`).
9. **Pourquoi traiter les informations manquantes avant la prédiction ?**  
   Pour éviter d'envoyer des `None`/`NaN` non maîtrisés au modèle ML qui pourraient provoquer une erreur ou une estimation biaisée par l'imputation.

---

## 5. Étape 4 — Connecter le LLM au modèle HousePrice_AI (`app/main.py`)

Exécution de `python -m app.main` avec :
> `"Je cherche une maison à Maarif de 120 m², avec 3 chambres et 2 salles de bain. Elle a 10 ans et se trouve à 5,5 km du centre-ville."`

Sortie observée :
```text
Caractéristiques extraites et validées :
{'area_m2': 120.0, 'bedrooms': 3, 'bathrooms': 2, 'age_years': 10.0, 'distance_center_km': 5.5, 'neighborhood': 'Maarif'}

Prix estimé : 1,678,769.43 MAD
```

### Réponses aux questions (10 à 12)
10. **Quel composant comprend la phrase ?**  
    Le LLM local (`qwen2.5:1.5b` via Ollama).
11. **Quel composant estime le prix ?**  
    Le modèle de Machine Learning entraîné dans l'atelier 7 (`models/model.joblib`).
12. **Pourquoi transmettre au modèle les mêmes variables que pendant l'entraînement ?**  
    Parce que le `ColumnTransformer` et l'estimateur scikit-learn attendent exactement les mêmes noms et types de colonnes (`area_m2`, `bedrooms`, `bathrooms`, `age_years`, `distance_center_km`, `neighborhood`).

---

## 6. Étape 5 — Expérimentations et analyse des limites

### Exercice 1 — Même logement, formulations différentes
- **Formulation A** (6,42 s) : `{'area_m2': 120.0, 'bedrooms': 3, 'bathrooms': 2, 'age_years': 10.0, 'distance_center_km': 5.5, 'neighborhood': 'Maarif'}`
- **Formulation B** (6,38 s) : `{'area_m2': 120.0, 'bedrooms': 3, 'bathrooms': 2, 'age_years': 10.0, 'distance_center_km': 0.5, 'neighborhood': None}`
- **Analyse :** Les deux formulations ne produisent pas exactement les mêmes valeurs. Avec un petit modèle (`1.5B`), l'écriture en toutes lettres (« cinq kilomètres et demi ») et une phrase plus longue ont conduit à une erreur sur `distance_center_km` (`0.5` au lieu de `5.5`) et à l'oubli du quartier (`None`).

### Exercice 2 — Informations manquantes
- **Message 1** (`"Je cherche un appartement de 90 m² avec deux chambres à Casablanca."`, 5,23 s) :  
  Extrait `area_m2=90.0`, `bedrooms=2` ; manquants : `bathrooms`, `age_years`, `distance_center_km`, `neighborhood`. `app.main` bloque la prédiction et demande de compléter.
- **Message 2** (`"Je cherche une grande maison familiale dans un quartier calme."`, 5,01 s) :  
  Extrait `neighborhood='un quartier calme'` et `None` pour les 5 variables numériques. L'application ne doit **pas** lancer la prédiction car les caractéristiques quantitatives essentielles sont absentes.

### Exercice 3 — Données incohérentes
- `area_m2 = -50` → rejeté (`Input should be greater than 0`)
- `bedrooms = -2` → rejeté (`Input should be greater than or equal to 0`)
- `distance_center_km = -3.0` → rejeté (`Input should be greater than or equal to 0`)
- **Étape du rejet :** Lors de la validation **Pydantic** (`HouseFeatures.model_validate` / `model_validate_json`), avant tout appel au modèle ML.

### Exercice 4 — Température = 1 (5 essais sur le message A)

| Essai | Température | Extraction identique ? | Temps (s) | Observation |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 1 | Référence (`neighborhood: null`) | 5,70 | Toutes valeurs numériques OK, `neighborhood` omis (`null`) |
| 2 | 1 | Oui (identique à 1) | 5,10 | Toutes valeurs numériques OK, `neighborhood: null` |
| 3 | 1 | Oui (identique à 1) | 5,62 | Toutes valeurs numériques OK, `neighborhood: null` |
| 4 | 1 | Oui (identique à 1) | 7,06 | Toutes valeurs numériques OK, `neighborhood: null` |
| 5 | 1 | Non (différente) | 5,35 | `neighborhood: "Maarif"` correctement extrait cette fois |

On observe qu'avec `temperature=1`, les réponses deviennent non déterministes (4 essais sur 5 ont omis `"Maarif"` alors que le 5e l'a extrait), d'où l'intérêt de garder `temperature=0` pour une tâche d'extraction structurée.

---

## 7. Questions de synthèse (13 à 20)

13. **Différence entre un LLM et un modèle ML spécialisé dans la prédiction numérique :**  
    Le LLM traite et comprend le langage naturel (texte libre) pour extraire ou générer de l'information ; le modèle ML tabulaire (ici régression / Random Forest) apprend des relations mathématiques sur des variables numériques/catégorielles pour prédire une quantité précise (le prix en MAD).
14. **Pourquoi utiliser un format JSON pour la réponse du LLM ?**  
    Pour obtenir une interface structurée et standardisée entre le LLM et le code Python, facile à parser et à valider automatiquement.
15. **Pourquoi valider les données extraites avec Pydantic ?**  
    Pour garantir que les champs, leurs types et leurs bornes métier (`gt=0`, `ge=0`, `le=200`, pas de champs inconnus) sont respectés avant d'alimenter le modèle ML.
16. **Une donnée acceptée par Pydantic est-elle forcément correcte ? Justifier.**  
    Non. Pydantic vérifie la conformité au schéma (format, type, bornes), pas la fidélité au message initial (ex. `distance_center_km = 0.5` au lieu de `5.5`, ou `neighborhood = "un quartier calme"` sont valides pour Pydantic mais inexacts).
17. **Quel est le rôle d'Ollama dans l'architecture ?**  
    Exécuter le LLM localement et fournir une API HTTP (`http://localhost:11434/api/chat`) permettant à Python d'interroger le modèle sans service cloud externe.
18. **Pourquoi le modèle HousePrice_AI doit-il recevoir les mêmes variables que pendant son entraînement ?**  
    Parce que le pipeline de prétraitement (`StandardScaler`, `OneHotEncoder`, `SimpleImputer`) et le régresseur sont figés sur ce schéma exact de 6 colonnes.
19. **Quels sont les risques si le LLM invente une caractéristique absente ?**  
    Le modèle ML produirait une estimation de prix basée sur des données fictives (hallucinées), induisant l'utilisateur en erreur sans qu'il sache quelles valeurs ont été inventées.
20. **Quel est l'intérêt d'exécuter le LLM localement ? Quelles sont ses limites ?**  
    *Intérêts :* confidentialité des données (aucun envoi vers Internet), coût nul à l'usage (pas de clé API ni de facturation), autonomie hors-ligne.  
    *Limites :* consommation de RAM/disque, latence plus élevée sur CPU (~5–7 s par requête), et précision d'extraction plus limitée sur de petits modèles (`1.5B`) comparés aux grands modèles cloud.
