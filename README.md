# ML + FastAPI — Prédiction du prix des maisons

> **PySpark · Random Forest · FastAPI · Swagger**
> Du dataset brut à l'API documentée — tout expliqué.

---

## Table des matières

- [Aperçu](#aperçu)
- [Prérequis](#prérequis)
- [Démarrage rapide](#démarrage-rapide)
- [Structure du projet](#structure-du-projet)
- [Architecture](#architecture)
- [Pipeline ML](#pipeline-ml)
- [Routes de l'API](#routes-de-lapi)
- [Schéma d'entrée Pydantic](#schéma-dentrée-pydantic)
- [Métriques du modèle](#métriques-du-modèle)
- [Dépendances](#dépendances)
- [Résolution de problèmes](#résolution-de-problèmes)
- [Récap concepts ML](#récap-concepts-ml)

---

## Aperçu

Ce projet implémente un système ML complet de prédiction de prix immobiliers :

| Fichier | Rôle | Ordre |
|---|---|---|
| `generate_dataset.py` | Génère 500 maisons avec prix réalistes | 1 — en premier |
| `train_model.py` | Entraîne le modèle ML et le sauvegarde | 2 — une seule fois |
| `api.py` | FastAPI : serveur avec Swagger auto | 3 — laisser tourner |
| `test_api.py` | Teste toutes les routes de l'API | 4 — après api.py |
| `requirements.txt` | Dépendances pip | `pip install -r` |

Ces deux phases sont complètement indépendantes :

```
PHASE 1 — Entraînement (une seule fois)
maisons.csv  →  train_model.py  →  modele_maisons/  +  metriques.json

PHASE 2 — API (tourne en continu)
api.py  →  uvicorn  →  http://localhost:8000
```

---

## Prérequis

- Python 3.8+
- Java 8 ou 11 (requis par PySpark)

```bash
# Vérifier Java
java -version

# Ubuntu/Debian — installer Java si absent
sudo apt install openjdk-11-jdk
export JAVA_HOME=$(dirname $(dirname $(readlink -f $(which java))))
```

---

## Démarrage rapide

```bash
# 1. Installer les dépendances
pip install -r requirements.txt

# 2. Générer le dataset (500 maisons)
python generate_dataset.py

# 3. Entraîner le modèle Random Forest (2-3 min)
python train_model.py

# 4. Lancer l'API FastAPI — Terminal 1, laisser ouvert
uvicorn api:app --reload --port 8000

# 5. Tester — Terminal 2
python test_api.py
```

Une fois l'API lancée, la documentation Swagger est disponible sur :
**http://localhost:8000/docs**

---

## Structure du projet

```
ml-fastapi-maisons/
├── generate_dataset.py    # Génère maisons.csv
├── train_model.py         # Entraîne et sauvegarde le modèle
├── api.py                 # Serveur FastAPI
├── test_api.py            # Tests automatisés
├── requirements.txt       # Dépendances
├── maisons.csv            # Généré par generate_dataset.py
├── metriques.json         # Généré par train_model.py
└── modele_maisons/        # Généré par train_model.py
    ├── stages/            # Étapes du pipeline Spark
    └── metadata/          # Métadonnées du modèle
```

---

## Architecture

### Phase 1 — Entraînement

S'exécute une seule fois. Lit le CSV, entraîne le pipeline et sauvegarde sur disque.

```
maisons.csv
    │
    ▼
train_model.py
    │  fit(train)  →  apprend les transformations
    │
    ├──► modele_maisons/   (pipeline complet sauvegardé)
    └──► metriques.json    (R², RMSE, infos)
```

### Phase 2 — API

Tourne en continu. Charge le modèle au démarrage, répond à chaque requête.

```
Client (curl / navigateur / test_api.py)
    │
    ▼  POST /predict
FastAPI Router
    │
    ▼
Pydantic Validation  ──► 422 si input invalide
    │
    ▼
Spark Pipeline .transform()
    │
    ▼
JSON { prix, fourchette, prix_m2, temps_ms }
```

---

## Pipeline ML

Les algorithmes ML ne comprennent que des nombres. Chaque étape résout un problème précis.

| Étape | Composant | Rôle |
|---|---|---|
| 1 & 2 | `StringIndexer` | Texte → indice numérique (`"Paris"` → `0.0`) |
| 3 & 4 | `OneHotEncoder` | Supprime l'ordinalité fausse (`0.0` → `[1,0,0,0,0]`) |
| 5 | `VectorAssembler` | Fusionne toutes les features en 1 vecteur |
| 6 | `StandardScaler` | Normalise (surface vs parking → même échelle) |
| 7 | `RandomForestRegressor` | 100 arbres, prédit `log(prix)` |

```
Donnée brute        StringIndexer   OneHotEncoder   VectorAssembler   Scaler      RandomForest
ville="Paris"   →   "Paris"→0.0  →  [1,0,0,0,0]  →  [80, 3, 29,   →  [0.23,  →  286 000 €
type="Appart"       "Appart"→0.0    [1,0]              1, 0, ...]      -0.5, ...]
surface=80
```

> `.fit(train)` apprend les transformations · `.transform(data)` les applique · **l'ordre est critique**

### Pourquoi `log(prix)` ?

Les prix varient de 50 000 € à 3 000 000 €. Prédire directement cette plage crée un déséquilibre.
On prédit `log(prix)` pendant l'entraînement, puis `exp(prediction)` dans l'API pour retrouver le prix réel.

### Hyperparamètres Random Forest

| Paramètre | Valeur | Rôle |
|---|---|---|
| `numTrees` | 100 | 100 arbres votent ensemble |
| `maxDepth` | 8 | Profondeur max par arbre |
| `minInstancesPerNode` | 2 | Évite l'overfitting |
| `labelCol` | `log_prix` | Cible = log du prix |

---

## Routes de l'API

| Route | Méthode | Description | Réponse clé |
|---|---|---|---|
| `/predict` | `POST` | Prédire le prix d'une maison | `prix`, `prix_formate`, `fourchette_basse/haute`, `prix_m2` |
| `/metriques` | `GET` | R², RMSE, infos modèle | `r2_test`, `rmse_euros` |
| `/health` | `GET` | État de l'API et du modèle | `status`, `modele_charge` |
| `/exemples` | `GET` | Exemples JSON prêts à copier | `maisons[]`, `curl` |
| `/docs` | `GET` | Swagger UI — documentation interactive | Interface HTML |

### Exemple de requête

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "surface": 80,
    "nb_pieces": 3,
    "ville": "Paris",
    "type_bien": "Appartement",
    "annee_construction": 2005,
    "parking": 1,
    "etage": 3
  }'
```

### Exemple de réponse

```json
{
  "maison": { "surface": 80, "ville": "Paris", "..." : "..." },
  "estimation": {
    "prix": 620000,
    "prix_formate": "620 000 euros",
    "fourchette_basse": 570400,
    "fourchette_haute": 669600,
    "prix_m2": 7750.0
  },
  "temps_ms": 312.4
}
```

### Test d'erreur — validation Pydantic

```bash
# Ville inconnue → 422 automatique
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"surface": 80, "nb_pieces": 3, "ville": "Tokyo", ...}'

# Réponse :
# 422 Unprocessable Entity
# {"detail":[{"msg":"Ville inconnue : 'Tokyo'. Villes acceptées : Bordeaux, Lille, Lyon, Paris, Toulouse"}]}
```

---

## Schéma d'entrée Pydantic

| Champ | Type | Contrainte | Obligatoire | Exemple |
|---|---|---|---|---|
| `surface` | `float` | `0 < x ≤ 1000` | Oui | `80.0` |
| `nb_pieces` | `int` | `1 ≤ x ≤ 20` | Oui | `3` |
| `ville` | `str` | Paris / Lyon / Bordeaux / Lille / Toulouse | Oui | `"Paris"` |
| `type_bien` | `str` | Appartement / Maison / Studio | Oui | `"Appartement"` |
| `annee_construction` | `int` | `1800 ≤ x ≤ 2024` | Oui | `1990` |
| `parking` | `int` | `0` ou `1` | Oui | `1` |
| `etage` | `int` | `0 ≤ x ≤ 50` | Non (défaut `0`) | `3` |

> Si un champ est invalide, FastAPI renvoie automatiquement un **422** avec le détail de l'erreur — aucun code ML ne s'exécute.

---

## Métriques du modèle

| Métrique | Valeur idéale | Description | Résultat attendu |
|---|---|---|---|
| R² | `1.0` | % variance expliquée. 0 = nul, 1 = parfait | ~0.93 sur le test ✅ |
| RMSE | Le plus bas | Erreur absolue moyenne en euros | ~25 000 € |
| R² train vs test | Proches | Écart important = overfitting | 0.97 train / 0.93 test ✅ |

Un R² de 0.93 signifie que le modèle explique **93% des variations de prix**. L'écart faible entre train et test confirme l'absence d'overfitting.

---

## Dépendances

```
fastapi==0.111.0          # Framework API — routing, validation, Swagger auto
uvicorn[standard]==0.29.0 # Serveur ASGI production-ready
pydantic==2.7.1           # Validation des données entrée/sortie
pyspark==3.5.1            # ML pipeline, Random Forest, DataFrame API
requests==2.31.0          # Tests HTTP dans test_api.py
```

---

## Résolution de problèmes

### `JAVA_HOME is not set` ou Java introuvable

```bash
# Ubuntu/Debian
sudo apt install openjdk-11-jdk
export JAVA_HOME=$(dirname $(dirname $(readlink -f $(which java))))

# macOS (avec Homebrew)
brew install openjdk@11
export JAVA_HOME=/opt/homebrew/opt/openjdk@11
```

### Erreur 503 — Modèle non chargé

```
{"detail": "Modèle non chargé. Lance d'abord : python train_model.py"}
```

```bash
python train_model.py
```

### Port 8000 déjà utilisé

```bash
uvicorn api:app --reload --port 8001
```

### `OutOfMemoryError` Spark

Augmenter la mémoire du driver dans `train_model.py` :

```python
.config("spark.driver.memory", "4g")
```

### Le modèle ne se charge pas au démarrage

Vérifier que le dossier `modele_maisons/` existe bien :

```bash
ls -la modele_maisons/
# Si absent : python train_model.py
```

### Ville inconnue — erreur 422

Villes acceptées : `Paris`, `Lyon`, `Bordeaux`, `Lille`, `Toulouse`

---

## Récap concepts ML

| Concept | En une phrase |
|---|---|
| **Régression** | Prédire un nombre continu (prix). Inverse : classification = catégorie. |
| **Random Forest** | 100 arbres de décision qui votent ensemble. Robuste et rapide sur les tableaux. |
| **Arbre de décision** | Suite de questions oui/non. La machine apprend quelles questions poser. |
| **Overfitting** | Modèle trop spécialisé sur le train, échoue sur de nouvelles données. |
| **R²** | Note de 0 à 1. 0.93 = le modèle explique 93% de la variance des prix. |
| **RMSE** | Erreur absolue moyenne. 25 000 € = on se trompe en moyenne de 25k. |
| **log(prix)** | On prédit log(prix) car les prix varient de 50k à 3M. `exp()` donne le prix réel. |
| **Pipeline** | Chaîne d'étapes. `fit(train)` apprend. `transform(data)` applique. L'ordre est critique. |
| **StringIndexer** | `"Paris"` → `0.0`. Étape obligatoire avant OneHotEncoder. |
| **OneHotEncoder** | `0.0` → `[1,0,0]`. Supprime l'ordinalité fausse (Paris n'est pas < Lyon). |
| **VectorAssembler** | Fusionne N colonnes en 1 vecteur `features`. Obligatoire avant tout algo ML. |
| **StandardScaler** | Met toutes les features à la même échelle. Évite que `surface` écrase `parking`. |
| **model.save()** | Sauvegarde le pipeline entier : encodages + scaler + 100 arbres. |
| **FastAPI** | Framework API Python moderne. Routes, Pydantic, Swagger auto-généré. |
| **Pydantic** | Validation des types. Input invalide → 422 avec message clair. |
| **`@field_validator`** | Validation personnalisée. Ex : vérifier que la ville est dans une liste. |
| **Swagger `/docs`** | Documentation interactive auto-générée. Tester l'API dans le navigateur. |
| **uvicorn** | Serveur ASGI. `--reload` = redémarrage auto. |
| **lifespan** | Lifecycle FastAPI. Charge Spark + modèle au démarrage, les arrête proprement. |
| **`exp(prediction)`** | Inverse le log appris pendant l'entraînement. `exp(log(x)) = x`. |

---

> Tu as maintenant un système ML complet en production : **dataset → pipeline → entraînement → sauvegarde → FastAPI avec Swagger**.
> La même architecture tourne dans des startups et grandes entreprises — la seule différence c'est la taille du cluster Spark (`yarn` au lieu de `local[*]`).