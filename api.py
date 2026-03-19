"""
api.py
FastAPI — Prediction du prix des maisons
Swagger UI disponible sur http://localhost:8000/docs
Usage : uvicorn api:app --reload --port 8000
"""

import json
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
import pyspark.sql.functions as F
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession

MODEL_DIR    = './modele_maisons'
METRICS_FILE = 'metriques.json'

VILLES_OK = {'Paris', 'Lyon', 'Bordeaux', 'Lille', 'Toulouse'}
TYPES_OK  = {'Appartement', 'Maison', 'Studio'}

_spark = None
_model = None


# ─── Lifecycle : charge Spark + modele au demarrage ──────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _spark, _model

    print(">>> Demarrage Spark...")
    _spark = (
        SparkSession.builder
        .appName("ApiMaisons")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )
    _spark.sparkContext.setLogLevel("WARN")
    print(f"    Spark {_spark.version} pret")

    if os.path.exists(MODEL_DIR):
        print(f">>> Chargement du modele depuis '{MODEL_DIR}'...")
        _model = PipelineModel.load(MODEL_DIR)
        print("    Modele charge")
    else:
        print(f"AVERTISSEMENT : modele introuvable dans '{MODEL_DIR}'")
        print("Lance d'abord : python train_model.py")

    yield  # l'API tourne ici

    print(">>> Arret Spark...")
    _spark.stop()


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="API Prediction Prix Maisons",
    description=(
        "Predit le prix d'une maison avec un modele **Random Forest** "
        "entraine sur PySpark.\n\n"
        "**Workflow** : `generate_dataset.py` → `train_model.py` → cette API"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Schemas Pydantic ─────────────────────────────────────────────────────────

class MaisonInput(BaseModel):
    """Caracteristiques de la maison a evaluer."""

    surface: float = Field(
        ..., gt=0, le=1000,
        description="Surface en m²",
        examples=[80.0]
    )
    nb_pieces: int = Field(
        ..., ge=1, le=20,
        description="Nombre de pieces",
        examples=[3]
    )
    ville: str = Field(
        ...,
        description="Ville : Paris, Lyon, Bordeaux, Lille, Toulouse",
        examples=["Paris"]
    )
    type_bien: str = Field(
        ...,
        description="Type : Appartement, Maison, Studio",
        examples=["Appartement"]
    )
    annee_construction: int = Field(
        ..., ge=1800, le=2024,
        description="Annee de construction",
        examples=[1990]
    )
    parking: int = Field(
        ..., ge=0, le=1,
        description="Parking : 0 = non, 1 = oui",
        examples=[1]
    )
    etage: Optional[int] = Field(
        default=0, ge=0, le=50,
        description="Etage (0 pour maison)",
        examples=[3]
    )

    @field_validator('ville')
    @classmethod
    def valider_ville(cls, v: str) -> str:
        if v not in VILLES_OK:
            villes_str = ', '.join(sorted(VILLES_OK))
            raise ValueError(
                f"Ville inconnue : '{v}'. Villes acceptees : {villes_str}"
            )
        return v

    @field_validator('type_bien')
    @classmethod
    def valider_type(cls, v: str) -> str:
        if v not in TYPES_OK:
            types_str = ', '.join(sorted(TYPES_OK))
            raise ValueError(
                f"Type inconnu : '{v}'. Types acceptes : {types_str}"
            )
        return v


class Estimation(BaseModel):
    prix:            int
    prix_formate:    str
    fourchette_basse: int
    fourchette_haute: int
    prix_m2:         float


class PredictionResponse(BaseModel):
    maison:     MaisonInput
    estimation: Estimation
    temps_ms:   float


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.post(
    '/predict',
    response_model=PredictionResponse,
    summary="Predire le prix d'une maison",
    description=(
        "Envoie les caracteristiques d'une maison "
        "et recois une estimation de prix en euros."
    ),
    tags=["Prediction"],
)
def predict(maison: MaisonInput):
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Modele non charge. Lance d'abord : python train_model.py"
        )

    t0 = time.time()

    age = 2024 - maison.annee_construction

    # DataFrame Spark d'1 ligne — meme structure que le dataset
    df_input = _spark.createDataFrame([{
        'surface':            float(maison.surface),
        'nb_pieces':          int(maison.nb_pieces),
        'ville':              maison.ville,
        'type_bien':          maison.type_bien,
        'annee_construction': int(maison.annee_construction),
        'parking':            int(maison.parking),
        'etage':              int(maison.etage),
        'age':                int(age),
        'log_prix':           0.0,   # placeholder — pas connu
        'prix':               0,     # placeholder
    }])

    resultat = _model.transform(df_input)

    # exp() inverse le log() appris pendant l'entrainement
    prix = int(
        resultat.select(
            F.round(F.exp(F.col('prediction')), 0)
        ).first()[0]
    )

    fourchette_basse = int(prix * 0.92)
    fourchette_haute = int(prix * 1.08)
    prix_m2          = round(prix / maison.surface, 0)

    estimation = Estimation(
        prix=prix,
        prix_formate=f"{prix:,} euros".replace(',', ' '),
        fourchette_basse=fourchette_basse,
        fourchette_haute=fourchette_haute,
        prix_m2=prix_m2,
    )

    return PredictionResponse(
        maison=maison,
        estimation=estimation,
        temps_ms=round((time.time() - t0) * 1000, 1),
    )


@app.get(
    '/metriques',
    summary="Performances du modele",
    description="Retourne R², RMSE et infos sur le modele entraine.",
    tags=["Modele"],
)
def metriques():
    if not os.path.exists(METRICS_FILE):
        raise HTTPException(
            status_code=404,
            detail=f"'{METRICS_FILE}' introuvable. Lance train_model.py d'abord."
        )
    with open(METRICS_FILE) as f:
        return json.load(f)


@app.get(
    '/health',
    summary="Etat de l'API",
    description="Verifie que l'API tourne et que le modele est charge.",
    tags=["Sante"],
)
def health():
    return {
        'status':        'ok',
        'modele_charge': _model is not None,
        'spark_version': _spark.version if _spark else None,
    }


@app.get(
    '/exemples',
    summary="Exemples de requetes",
    description="Retourne des exemples JSON prets a copier-coller.",
    tags=["Aide"],
)
def exemples():
    return {
        'maisons': [
            {
                'surface': 28, 'nb_pieces': 1, 'ville': 'Paris',
                'type_bien': 'Studio', 'annee_construction': 1975,
                'parking': 0, 'etage': 2
            },
            {
                'surface': 75, 'nb_pieces': 3, 'ville': 'Lyon',
                'type_bien': 'Appartement', 'annee_construction': 2008,
                'parking': 1, 'etage': 4
            },
            {
                'surface': 145, 'nb_pieces': 6, 'ville': 'Bordeaux',
                'type_bien': 'Maison', 'annee_construction': 1995,
                'parking': 1, 'etage': 0
            },
        ],
        'curl': (
            'curl -X POST http://localhost:8000/predict '
            '-H "Content-Type: application/json" '
            '-d \'{"surface":80,"nb_pieces":3,"ville":"Paris",'
            '"type_bien":"Appartement","annee_construction":2005,'
            '"parking":1,"etage":3}\''
        )
    }