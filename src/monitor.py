"""Détection de dérive des données (data drift).

    python -m src.monitor data/new/production_batch.csv
    python -m src.monitor logs/predictions.csv

Compare la moyenne de chaque variable entre les données d'entraînement
(référence) et les données de production. L'écart est exprimé en nombre
d'écarts-types (σ) de la référence : au-delà du seuil, on signale une dérive.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import DATA_PATH, FEATURES, chemin_relatif

SEUIL_DERIVE = 0.5  # en écarts-types


def calculer_derive(reference, production, seuil=SEUIL_DERIVE):
    """Renvoie un DataFrame : une ligne par variable avec l'écart et le statut."""
    lignes = []
    for col in FEATURES:
        moy_ref = reference[col].mean()
        moy_prod = production[col].mean()
        ecart_type = reference[col].std()
        ecart = abs(moy_prod - moy_ref) / ecart_type if ecart_type > 0 else 0.0
        lignes.append(
            {
                "variable": col,
                "moy_ref": moy_ref,
                "moy_prod": moy_prod,
                "ecart": ecart,
                "derive": ecart > seuil,
            }
        )
    return pd.DataFrame(lignes)


def main():
    parser = argparse.ArgumentParser(description="Détecte une dérive des données.")
    parser.add_argument("production", help="fichier CSV des données de production")
    parser.add_argument("--seuil", type=float, default=SEUIL_DERIVE)
    args = parser.parse_args()

    chemin_prod = Path(args.production)
    for chemin in (DATA_PATH, chemin_prod):
        if not chemin.exists():
            print(f"Fichier introuvable : {chemin_relatif(chemin)}")
            sys.exit(1)

    reference = pd.read_csv(DATA_PATH)
    production = pd.read_csv(chemin_prod)
    manquantes = [c for c in FEATURES if c not in production.columns]
    if manquantes:
        print(f"Colonnes manquantes dans la production : {', '.join(manquantes)}")
        sys.exit(1)

    print(f"Référence : {len(reference)} lignes | Production : {len(production)} lignes")
    print()
    print(f"{'variable':<24}{'moy. ref':>10}{'moy. prod':>11}{'écart (σ)':>11}  statut")
    resultats = calculer_derive(reference, production, args.seuil)
    for r in resultats.itertuples():
        statut = "DÉRIVE" if r.derive else "ok"
        print(
            f"{r.variable:<24}{r.moy_ref:>10.2f}{r.moy_prod:>11.2f}{r.ecart:>11.2f}  {statut}"
        )
    print()

    en_derive = resultats.loc[resultats["derive"], "variable"].tolist()
    if en_derive:
        print(
            f"ALERTE : dérive détectée sur {', '.join(en_derive)} -> réentraîner le modèle."
        )
    else:
        print("Aucune dérive détectée : le modèle reste adapté à ces données.")


if __name__ == "__main__":
    main()
