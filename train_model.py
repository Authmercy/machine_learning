"""
train_model.py
Entraine un modele Random Forest avec PySpark sur maisons.csv
et sauvegarde le pipeline complet + les metriques.
Usage : python train_model.py
"""

import json
import math
import os

from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler,
)
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

DATASET     = 'maisons.csv'
MODEL_DIR   = './modele_maisons'
METRICS_FILE = 'metriques.json'


def main():
    print("=" * 55)
    print(" Entrainement Random Forest — Prediction prix maisons")
    print("=" * 55)

    # --- Spark Session ---
    spark = (
        SparkSession.builder
        .appName("TrainMaisons")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    print(f"\nSpark version : {spark.version}")

    # --- Chargement du dataset ---
    print(f"\n>>> Chargement de '{DATASET}'...")
    if not os.path.exists(DATASET):
        raise FileNotFoundError(
            f"'{DATASET}' introuvable. Lance d'abord : python generate_dataset.py"
        )

    df = spark.read.csv(DATASET, header=True, inferSchema=True)
    print(f"    {df.count()} lignes chargees")
    df.printSchema()

    # --- Feature engineering ---
    # On predit log(prix) pour reduire l'ecart entre 50k et 3M
    df = df.withColumn('age', F.lit(2024) - F.col('annee_construction'))
    df = df.withColumn('log_prix', F.log(F.col('prix')))

    # --- Pipeline ---
    # Etape 1 & 2 : encoder les colonnes texte
    ville_idx = StringIndexer(
        inputCol='ville',
        outputCol='ville_idx',
        handleInvalid='keep'
    )
    type_idx = StringIndexer(
        inputCol='type_bien',
        outputCol='type_idx',
        handleInvalid='keep'
    )

    # Etape 3 & 4 : supprimer l'ordinalite fausse
    ville_ohe = OneHotEncoder(inputCol='ville_idx', outputCol='ville_ohe')
    type_ohe  = OneHotEncoder(inputCol='type_idx',  outputCol='type_ohe')

    # Etape 5 : assembler toutes les features en 1 vecteur
    assembler = VectorAssembler(
        inputCols=[
            'surface', 'nb_pieces', 'age',
            'parking', 'etage',
            'ville_ohe', 'type_ohe'
        ],
        outputCol='features_raw',
        handleInvalid='skip'
    )

    # Etape 6 : normaliser (surface=80 vs parking=1 → desequilibre)
    scaler = StandardScaler(
        inputCol='features_raw',
        outputCol='features',
        withMean=True,
        withStd=True
    )

    # Etape 7 : Random Forest Regression
    rf = RandomForestRegressor(
        featuresCol='features',
        labelCol='log_prix',      # on predit log(prix)
        numTrees=100,
        maxDepth=8,
        minInstancesPerNode=2,
        seed=42
    )

    # Assembler dans l'ordre — l'ordre est critique
    pipeline = Pipeline(stages=[
        ville_idx, type_idx,
        ville_ohe, type_ohe,
        assembler, scaler, rf
    ])

    # --- Split train / test ---
    train, test = df.randomSplit([0.8, 0.2], seed=42)
    print(f"\n>>> Split : {train.count()} train / {test.count()} test")

    # --- Entrainement ---
    print("\n>>> Entrainement en cours (2-3 min)...")
    model = pipeline.fit(train)
    print("    Entrainement termine")

    # --- Evaluation ---
    evaluator_r2   = RegressionEvaluator(
        labelCol='log_prix', predictionCol='prediction', metricName='r2'
    )
    evaluator_rmse = RegressionEvaluator(
        labelCol='log_prix', predictionCol='prediction', metricName='rmse'
    )

    pred_train = model.transform(train)
    pred_test  = model.transform(test)

    r2_train   = evaluator_r2.evaluate(pred_train)
    r2_test    = evaluator_r2.evaluate(pred_test)
    rmse_log   = evaluator_rmse.evaluate(pred_test)

    # RMSE en euros (exp(log_prix) = prix)
    pred_test_prix = pred_test.withColumn(
        'prix_predit', F.exp(F.col('prediction'))
    )
    diff = pred_test_prix.withColumn(
        'erreur', F.abs(F.col('prix') - F.col('prix_predit'))
    )
    rmse_euros = int(
        diff.select(
            F.sqrt(F.avg(F.col('erreur') ** 2))
        ).first()[0]
    )

    print("\n" + "=" * 55)
    print(" Metriques")
    print("=" * 55)
    print(f"  R² train  : {r2_train:.4f}")
    print(f"  R² test   : {r2_test:.4f}   (cible > 0.90)")
    print(f"  RMSE log  : {rmse_log:.4f}")
    print(f"  RMSE euros: {rmse_euros:,} euros")
    if r2_train - r2_test > 0.05:
        print("  ATTENTION : ecart train/test important → possible overfitting")
    else:
        print("  OK : pas d'overfitting detecte")

    # Importance des features
    rf_model = model.stages[-1]
    importances = rf_model.featureImportances
    print(f"\n  Importance features (top 5) :")
    features_noms = [
        'surface', 'nb_pieces', 'age', 'parking', 'etage',
        'ville_ohe', 'type_ohe'
    ]
    imp_list = [(features_noms[i] if i < len(features_noms) else f'f{i}', v)
                for i, v in enumerate(importances.toArray())]
    imp_list.sort(key=lambda x: x[1], reverse=True)
    for nom, val in imp_list[:5]:
        bar = '█' * int(val * 50)
        print(f"    {nom:<12} {val:.3f} {bar}")

    # --- Sauvegarde du modele ---
    print(f"\n>>> Sauvegarde dans '{MODEL_DIR}'...")
    model.write().overwrite().save(MODEL_DIR)
    print(f"    Modele sauvegarde")

    # --- Sauvegarde des metriques ---
    metriques = {
        'r2_train':    round(r2_train, 4),
        'r2_test':     round(r2_test, 4),
        'rmse_log':    round(rmse_log, 4),
        'rmse_euros':  rmse_euros,
        'nb_arbres':   100,
        'max_depth':   8,
        'nb_train':    train.count(),
        'nb_test':     test.count(),
        'spark_version': spark.version,
    }
    with open(METRICS_FILE, 'w') as f:
        json.dump(metriques, f, indent=2)
    print(f"    Metriques sauvegardees dans '{METRICS_FILE}'")

    print("\n=== Termine ===")
    print("Lance maintenant : uvicorn api:app --reload --port 8000")

    spark.stop()


if __name__ == '__main__':
    main()