"""Contrôle qualité des données AVANT l'entraînement.

    python -m src.validate_data            -> contrôle data/raw/lung_nodules.csv
    python -m src.validate_data fichier.csv -> contrôle un autre fichier

Code de sortie 0 si tout va bien, 1 si une règle n'est pas respectée
(dans ce cas, « dvc repro » s'arrête et le modèle n'est pas entraîné).
"""
import json
import sys
from pathlib import Path

import pandas as pd

from src.config import (
    BINAIRES,
    DATA_PATH,
    FEATURES,
    LIMITES,
    TARGET,
    VALIDATION_REPORT_PATH,
    chemin_relatif,
)

MIN_LIGNES = 100  # en dessous, on refuse d'entraîner


def valider(df):
    """Renvoie la liste des problèmes trouvés (liste vide = données valides)."""
    erreurs = []

    # 1. Toutes les colonnes attendues sont présentes
    manquantes = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if manquantes:
        erreurs.append(f"colonnes manquantes : {', '.join(manquantes)}")
        return erreurs  # inutile d'aller plus loin

    # 2. Assez de lignes pour entraîner
    if len(df) < MIN_LIGNES:
        erreurs.append(f"trop peu de lignes : {len(df)} (minimum {MIN_LIGNES})")

    # 3. Aucune valeur manquante
    for col in FEATURES + [TARGET]:
        n_vides = int(df[col].isna().sum())
        if n_vides:
            erreurs.append(f"{col} : {n_vides} valeur(s) manquante(s)")

    # 4. Valeurs numériques et dans les limites autorisées
    for col, (mini, maxi) in LIMITES.items():
        valeurs = pd.to_numeric(df[col], errors="coerce")
        if valeurs.isna().sum() > df[col].isna().sum():
            erreurs.append(f"{col} : valeurs non numériques")
            continue
        hors = int(((valeurs < mini) | (valeurs > maxi)).sum())
        if hors:
            erreurs.append(f"{col} : {hors} valeur(s) hors de [{mini}, {maxi}]")

    # 5. Les variables binaires valent 0 ou 1
    for col in BINAIRES + [TARGET]:
        autres = int((~df[col].isin([0, 1])).sum())
        if autres:
            erreurs.append(f"{col} : {autres} valeur(s) différente(s) de 0 et 1")

    # 6. Les deux classes (bénin et malin) sont présentes
    if df[TARGET].nunique() < 2:
        erreurs.append("une seule classe présente dans le diagnostic")

    return erreurs


def main():
    chemin = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_PATH
    if not chemin.exists():
        print(f"VALIDATION ÉCHOUÉE : fichier introuvable ({chemin_relatif(chemin)}).")
        print("Lancez d'abord : python -m src.generate_data")
        sys.exit(1)

    df = pd.read_csv(chemin)
    print(f"Fichier : {chemin_relatif(chemin)} ({len(df)} lignes, {df.shape[1]} colonnes)")
    erreurs = valider(df)

    rapport = {
        "fichier": chemin_relatif(chemin),
        "n_lignes": int(len(df)),
        "n_colonnes": int(df.shape[1]),
        "valide": not erreurs,
        "erreurs": erreurs,
    }
    if TARGET in df.columns and not erreurs:
        rapport["n_benins"] = int((df[TARGET] == 0).sum())
        rapport["n_malins"] = int((df[TARGET] == 1).sum())
        print(f"Bénins : {rapport['n_benins']} | Malins : {rapport['n_malins']}")

    # Le rapport (suivi par DVC) ne concerne que le fichier d'entraînement.
    if chemin.resolve() == DATA_PATH.resolve():
        VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(VALIDATION_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(rapport, f, indent=2, ensure_ascii=False)

    if erreurs:
        print("VALIDATION ÉCHOUÉE :")
        for e in erreurs:
            print(f"  - {e}")
        sys.exit(1)
    print("VALIDATION OK : les données peuvent être utilisées.")


if __name__ == "__main__":
    main()
