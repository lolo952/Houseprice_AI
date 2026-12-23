# Compte Rendu — Atelier 9 : CI/CD, Fiabilisation et Préparation au Déploiement de HousePrice_AI

**Module :** Développement et déploiement d'applications intelligentes  
**Encadrante :** Pr. Soukaina Gouraguine  
**Année Universitaire :** 2026 - 2027

---

## 1. Étape 1 — Tester sans appeler le vrai LLM (`tests/test_app.py`)

Exécution de `python -m pytest -v` (avec `monkeypatch` sur `app.nlp.extract_raw_features` et `pyproject.toml` configuré sur `testpaths = ["tests"]`) :
- `test_extract_features_with_mock` : **PASSED**
- `test_reject_negative_area` : **PASSED**
- `test_reject_negative_distance` : **PASSED**
- `test_reject_unknown_neighborhood` : **PASSED** (après correction à l'étape 3)
- `test_api_health` : **PASSED**
- `test_api_estimate_with_mock` : **PASSED**

**Résultat final :** `6 passed in 5.54s`

### Réponses aux questions (Étape 1)
1. **Pourquoi les tests utilisent-ils un faux LLM plutôt que Qwen ?**  
   Pour que les tests soient rapides (quelques millisecondes au lieu de plusieurs secondes par appel), déterministes et indépendants d'Ollama (notamment en CI sur GitHub Actions).
2. **Que ne peut-on pas mesurer avec un faux LLM ?**  
   On ne peut pas mesurer la compréhension réelle du langage naturel par Qwen ni la précision de ses extractions.
3. **Quelle différence entre `PASSED` et `SKIPPED` ?**  
   `PASSED` signifie que le test a été exécuté et que toutes ses assertions ont réussi ; `SKIPPED` signifie que le test n'a pas été exécuté (ignoré volontairement).

---

## 2. Étape 2 — Mesurer la qualité du vrai LLM (`app/evaluate.py`)

Exécution de `python -m app.evaluate` sur 5 descriptions couvrant les 4 quartiers du dataset :

| Indicateur | Valeur mesurée |
| :--- | :--- |
| `valid_rate` | **100.00 %** (5/5 réponses acceptées par Pydantic) |
| `field_accuracy` | **86.67 %** (26/30 champs exacts) |
| `avg_seconds` | **7.40 s** par description |

**Exemples d'erreurs observées :**
- Phrase `[3]` (*« Studio neuf au Centre de 45 m2 avec 1 chambre, 1 salle de bain, 0 an, à 0.5 km du centre-ville. »*) : `age_years` (`0 an`) et `neighborhood` (`Centre`) ont été extraits comme `None` (4/6 champs).
- Phrase `[5]` (*« Je souhaite acheter à Maarif une maison de 120 mètres carrés... cinq kilomètres et demi du centre. »*) : `distance_center_km` a été extrait à `0.5` au lieu de `5.5` (mauvaise lecture du nombre en toutes lettres) et `neighborhood` comme `None` (4/6 champs).

### Réponses aux questions (Étape 2)
1. **Quelle phrase a obtenu le moins bon résultat ?**  
   Les phrases `[3]` et `[5]` ont obtenu `4/6` champs corrects (omission du quartier et erreur sur `age_years=0` ou `distance_center_km=5.5`).
2. **Pourquoi cette mesure doit-elle être séparée des tests unitaires ?**  
   Parce qu'elle dépend d'Ollama et du modèle Qwen (lente, probabiliste, nécessite le modèle téléchargé), alors que les tests unitaires doivent être rapides, isolés et reproductibles en CI.
3. **Que risque-t-il de se passer si le LLM invente un quartier ?**  
   Si le quartier est inconnu du modèle ML, `OneHotEncoder(handle_unknown="ignore")` l'ignorera silencieusement (vecteur de zéros) et faussera l'estimation ; s'il invente un autre quartier connu, la prédiction correspondra au mauvais secteur.

---

## 3. Étape 3 — Corriger une règle métier (`app/schemas.py`)

Vérification des catégories réelles dans `data/raw/house_prices.csv` :
`['Ain Sebaa', 'Centre', 'Maarif', 'Sidi Maarouf']`.

- **ROUGE** : `test_reject_unknown_neighborhood` (`neighborhood="Casablanca"`) a échoué (`1 failed, 3 passed`) car `neighborhood` acceptait n'importe quel `str`.
- **CORRECTION** : restriction dans `app/schemas.py` via `ALLOWED_NEIGHBORHOODS = Literal["Ain Sebaa", "Centre", "Maarif", "Sidi Maarouf"]`.
- **VERT** : `python -m pytest -v` passe à `4 passed` (puis `6 passed` avec les tests API).

### Réponses aux questions (Étape 3)
1. **Pourquoi écrire un test pour décrire le comportement attendu ?**  
   Pour formaliser la règle métier, prouver d'abord que le bug existe (ROUGE), puis garantir automatiquement qu'il reste corrigé à l'avenir (non-régression).
2. **Pourquoi une chaîne valide peut-elle être refusée par une règle métier ?**  
   Parce qu'une valeur peut être du bon type (`str`, ex. `"Casablanca"`) tout en ne faisant pas partie des catégories connues par le modèle ML entraîné.

---

## 4. Étape 4 — API FastAPI (`app/api.py`) et Docker (`Dockerfile`)

- Routes exposées dans `app/api.py` :
  - `GET /health` → `{"status": "ok"}`
  - `POST /estimate` → extraction LLM + validation Pydantic + prédiction ML en MAD.
- `Dockerfile` et `.dockerignore` créés pour empaqueter l'application (`uvicorn app.api:app --host 0.0.0.0 --port 8000`).
- `OLLAMA_URL` rendu configurable par variable d'environnement dans `app/nlp.py` (`http://host.docker.internal:11434/api/chat` depuis Docker).

### Réponses aux questions (Étape 4)
1. **À quoi sert `/health` ?**  
   C'est une route de *smoke test* / supervision qui permet de vérifier rapidement que l'API a démarré et répond (`HTTP 200`).
2. **Quelle différence entre une image Docker et un conteneur ?**  
   Une **image** est un modèle figé contenant l'application et ses dépendances ; un **conteneur** est une instance en cours d'exécution créée à partir de cette image.
3. **Pourquoi l'adresse d'Ollama peut-elle changer avec Docker ?**  
   À l'intérieur d'un conteneur, `localhost` désigne le conteneur lui-même et non le PC hôte ; il faut donc utiliser `host.docker.internal` (ou le nom du service Docker) via la variable `OLLAMA_URL`.

---

## 5. Étape 5 — Intégration continue avec GitHub Actions (`.github/workflows/ci.yml`)

Workflow configuré sur `push` et `pull_request` (`master` / `main`) :
1. Checkout du dépôt et installation de Python 3.12 + `requirements.txt`.
2. `ruff check app tests` (`All checks passed!`).
3. `python -m pytest -v` (`6 passed`).

### Réponses aux questions (Étape 5)
1. **Qu'est-ce qui déclenche le workflow ?**  
   Un `push` ou une `pull_request` sur les branches `master` ou `main`.
2. **Pourquoi automatiser les tests après chaque modification ?**  
   Pour détecter immédiatement toute régression ou erreur de qualité sans compter sur une vérification manuelle du développeur.
3. **La CI garantit-elle que Qwen donnera toujours une bonne réponse ?**  
   Non : la CI teste notre code Python avec un mock (faux LLM) ; elle ne teste pas les réponses réelles de Qwen ni la qualité d'extraction sur de nouvelles formulations.
