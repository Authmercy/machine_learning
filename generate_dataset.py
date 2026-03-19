"""
generate_dataset.py
Genere un dataset de 500 maisons fictives avec prix realistes.
Usage : python generate_dataset.py
"""

import random
import csv
import os

random.seed(42)

VILLES = {
    'Paris':     {'base': 9000, 'variation': 3000},
    'Lyon':      {'base': 4500, 'variation': 1500},
    'Bordeaux':  {'base': 4000, 'variation': 1200},
    'Lille':     {'base': 3200, 'variation': 1000},
    'Toulouse':  {'base': 3500, 'variation': 1100},
}

TYPES = ['Appartement', 'Maison', 'Studio']

TYPE_MULTIPLICATEUR = {
    'Appartement': 1.0,
    'Maison':      1.15,
    'Studio':      0.85,
}

OUTPUT = 'maisons.csv'
NB_LIGNES = 500


def generer_maison():
    ville = random.choice(list(VILLES.keys()))
    type_bien = random.choice(TYPES)

    if type_bien == 'Studio':
        surface = round(random.uniform(15, 45), 1)
        nb_pieces = 1
        etage = random.randint(0, 10)
    elif type_bien == 'Appartement':
        surface = round(random.uniform(30, 150), 1)
        nb_pieces = random.randint(2, 5)
        etage = random.randint(0, 15)
    else:  # Maison
        surface = round(random.uniform(60, 300), 1)
        nb_pieces = random.randint(3, 8)
        etage = 0

    annee_construction = random.randint(1920, 2023)
    parking = random.randint(0, 1)

    # Calcul du prix
    prix_m2_base = VILLES[ville]['base']
    variation = random.uniform(
        -VILLES[ville]['variation'],
         VILLES[ville]['variation']
    )
    prix_m2 = prix_m2_base + variation
    prix_m2 *= TYPE_MULTIPLICATEUR[type_bien]

    # Bonus/malus selon caracteristiques
    age = 2024 - annee_construction
    if age < 10:
        prix_m2 *= 1.10   # neuf = +10%
    elif age > 50:
        prix_m2 *= 0.92   # ancien = -8%

    if parking:
        prix_m2 *= 1.03   # parking = +3%

    if etage > 5:
        prix_m2 *= 1.05   # etage eleve = +5%

    prix = int(surface * prix_m2)
    # Bruit aleatoire ±5%
    prix = int(prix * random.uniform(0.95, 1.05))

    return {
        'surface':            surface,
        'nb_pieces':          nb_pieces,
        'ville':              ville,
        'type_bien':          type_bien,
        'annee_construction': annee_construction,
        'parking':            parking,
        'etage':              etage,
        'prix':               prix,
    }


def main():
    maisons = [generer_maison() for _ in range(NB_LIGNES)]

    fieldnames = [
        'surface', 'nb_pieces', 'ville', 'type_bien',
        'annee_construction', 'parking', 'etage', 'prix'
    ]

    with open(OUTPUT, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(maisons)

    print(f"Dataset genere : {OUTPUT} ({NB_LIGNES} lignes)")
    print(f"Colonnes       : {', '.join(fieldnames)}")

    prix_liste = [m['prix'] for m in maisons]
    print(f"Prix min       : {min(prix_liste):>10,} euros")
    print(f"Prix max       : {max(prix_liste):>10,} euros")
    print(f"Prix moyen     : {int(sum(prix_liste)/len(prix_liste)):>10,} euros")

    villes_count = {}
    for m in maisons:
        villes_count[m['ville']] = villes_count.get(m['ville'], 0) + 1
    print("\nRepartition par ville :")
    for v, n in sorted(villes_count.items()):
        print(f"  {v:<12} : {n} maisons")


if __name__ == '__main__':
    main()