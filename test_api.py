"""
test_api.py
Teste toutes les routes de l'API FastAPI.
Usage : python test_api.py   (apres avoir lance uvicorn)
"""

import json
import sys
import time

try:
    import requests
except ImportError:
    print("ERREUR : installe requests d'abord : pip install requests")
    sys.exit(1)

BASE_URL = "http://localhost:8000"

MAISONS_TEST = [
    {
        'label':  'Studio Paris 28m² 1975',
        'data':   {
            'surface': 28, 'nb_pieces': 1, 'ville': 'Paris',
            'type_bien': 'Studio', 'annee_construction': 1975,
            'parking': 0, 'etage': 2
        }
    },
    {
        'label':  'Appart Lyon 75m² 2008',
        'data':   {
            'surface': 75, 'nb_pieces': 3, 'ville': 'Lyon',
            'type_bien': 'Appartement', 'annee_construction': 2008,
            'parking': 1, 'etage': 4
        }
    },
    {
        'label':  'Maison Bordeaux 145m²',
        'data':   {
            'surface': 145, 'nb_pieces': 6, 'ville': 'Bordeaux',
            'type_bien': 'Maison', 'annee_construction': 1995,
            'parking': 1, 'etage': 0
        }
    },
    {
        'label':  'Appart Paris neuf 60m²',
        'data':   {
            'surface': 60, 'nb_pieces': 2, 'ville': 'Paris',
            'type_bien': 'Appartement', 'annee_construction': 2020,
            'parking': 0, 'etage': 8
        }
    },
    {
        'label':  'Maison Toulouse 100m²',
        'data':   {
            'surface': 100, 'nb_pieces': 4, 'ville': 'Toulouse',
            'type_bien': 'Maison', 'annee_construction': 2000,
            'parking': 1, 'etage': 0
        }
    },
]

ERREURS_TEST = [
    {
        'label': 'Ville inconnue (Tokyo)',
        'data': {
            'surface': 80, 'nb_pieces': 3, 'ville': 'Tokyo',
            'type_bien': 'Appartement', 'annee_construction': 2005,
            'parking': 1, 'etage': 0
        },
        'code_attendu': 422
    },
    {
        'label': 'Surface negative',
        'data': {
            'surface': -10, 'nb_pieces': 3, 'ville': 'Paris',
            'type_bien': 'Appartement', 'annee_construction': 2005,
            'parking': 1, 'etage': 0
        },
        'code_attendu': 422
    },
]

SEP = "=" * 62


def ok(msg):  print(f"  \033[92m✓\033[0m {msg}")
def ko(msg):  print(f"  \033[91m✗\033[0m {msg}")
def titre(t): print(f"\n{t}")


def main():
    print(SEP)
    print(" TEST API FastAPI — Prediction prix maisons")
    print(SEP)

    # --- /health ---
    titre(">>> /health")
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        if r.status_code == 200:
            d = r.json()
            ok(f"/health : {d['status']} | modele={d['modele_charge']} | Spark {d['spark_version']}")
        else:
            ko(f"Code inattendu : {r.status_code}")
    except requests.exceptions.ConnectionError:
        ko("Impossible de joindre l'API. Lance d'abord :")
        print("     uvicorn api:app --reload --port 8000")
        sys.exit(1)

    # --- /metriques ---
    titre(">>> /metriques")
    r = requests.get(f"{BASE_URL}/metriques", timeout=5)
    if r.status_code == 200:
        m = r.json()
        ok(f"R²    = {m.get('r2_test', '?'):.4f}  (1.0 = parfait)")
        ok(f"RMSE  = {m.get('rmse_euros', '?'):,} euros")
    else:
        ko(f"Code {r.status_code} : {r.text[:80]}")

    # --- /predict ---
    titre(">>> /predict — 5 maisons")
    print()
    print(f"  {'Maison':<28} {'Prix estime':>14}  {'€/m²':>7}  {'Temps':>6}")
    print("  " + "-" * 58)

    for test in MAISONS_TEST:
        r = requests.post(
            f"{BASE_URL}/predict",
            json=test['data'],
            timeout=30
        )
        if r.status_code == 200:
            d  = r.json()
            p  = d['estimation']['prix']
            m2 = int(d['estimation']['prix_m2'])
            ms = d['temps_ms']
            print(f"  {test['label']:<28} {p:>14,} euros  {m2:>5}€/m²  {ms:>5}ms")
        else:
            ko(f"{test['label']} — erreur {r.status_code}: {r.text[:60]}")

    # --- Tests erreurs ---
    titre(">>> Tests de validation (erreurs attendues)")
    for test in ERREURS_TEST:
        r = requests.post(
            f"{BASE_URL}/predict",
            json=test['data'],
            timeout=10
        )
        if r.status_code == test['code_attendu']:
            ok(f"{test['label']} → {r.status_code} (correct)")
        else:
            ko(f"{test['label']} → {r.status_code} (attendu {test['code_attendu']})")

    # --- /exemples ---
    titre(">>> /exemples")
    r = requests.get(f"{BASE_URL}/exemples", timeout=5)
    if r.status_code == 200:
        ok(f"{len(r.json()['maisons'])} exemples disponibles")
    else:
        ko(f"Code {r.status_code}")

    print()
    print(SEP)
    print(f"  Swagger UI : {BASE_URL}/docs")
    print(SEP)


if __name__ == '__main__':
    main()