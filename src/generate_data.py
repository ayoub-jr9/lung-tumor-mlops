"""Génère les données synthétiques du projet (patients avec un nodule pulmonaire).

    python -m src.generate_data          -> data/raw/lung_nodules.csv (données d'entraînement)
    python -m src.generate_data --drift  -> data/new/production_batch.csv (lot de production qui a changé)

Les données sont produites avec une graine fixe : tout le monde obtient exactement
le même fichier, ce qui rend le projet reproductible.
"""
import argparse

import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    FEATURES,
    PRODUCTION_PATH,
    TARGET,
    charger_params,
    chemin_relatif,
)

SEED_REFERENCE = 42      # graine des données d'entraînement
SEED_PRODUCTION = 2026   # graine du lot de production
N_PRODUCTION = 300       # nombre de patients dans le lot de production


def _sigmoide(x):
    return 1.0 / (1.0 + np.exp(-x))


def generer(n, seed, derive=False):
    """Renvoie un DataFrame de n patients.

    derive=True simule une population qui a changé : patients plus fumeurs
    et nodules plus gros (nouvel équipement de dépistage).
    """
    rng = np.random.default_rng(seed)

    age = rng.normal(63, 10, n).clip(18, 100).round().astype(int)
    sexe = rng.integers(0, 2, n)

    # Tabagisme : environ la moitié des patients a fumé.
    part_fumeurs = 0.65 if derive else 0.55
    fumeur = rng.random(n) < part_fumeurs
    echelle = 16.0 if derive else 14.5
    paquets_annee = np.where(fumeur, rng.gamma(2.2, echelle, n), 0.0)
    paquets_annee = paquets_annee.clip(0, 150).round(1)

    # Taille du nodule (mm) : distribution log-normale.
    taille_mediane = 14.0 if derive else 9.3
    taille = np.exp(rng.normal(np.log(taille_mediane), 0.55, n))
    taille_nodule_mm = taille.clip(1, 100).round(1)

    # Densité : nodule « solide » (proche de 0 HU) ou en « verre dépoli » (vers -600 HU).
    solide = rng.random(n) < 0.6
    densite_hu = np.where(solide, rng.normal(-20, 60, n), rng.normal(-580, 90, n))
    densite_hu = densite_hu.clip(-1000, 400).round().astype(int)

    lobe_superieur = (rng.random(n) < 0.54).astype(int)
    antecedents_familiaux = (rng.random(n) < 0.15).astype(int)

    # Risque de malignité : calculé à partir des facteurs de risque.
    score = (
        -1.75
        + 0.035 * (age - 63)
        + 0.015 * paquets_annee
        + 2.6 * np.log(taille_nodule_mm / 9.3)
        + 0.5 * solide
        + 0.3 * lobe_superieur
        + 0.6 * antecedents_familiaux
        + 0.15 * sexe
    )
    diagnostic = (rng.random(n) < _sigmoide(score)).astype(int)

    # Signes visibles au scanner : plus fréquents quand la tumeur est maligne.
    spiculation = (rng.random(n) < np.where(diagnostic == 1, 0.52, 0.10)).astype(int)
    contour_irregulier = (rng.random(n) < np.where(diagnostic == 1, 0.58, 0.17)).astype(int)
    croissance = np.where(
        diagnostic == 1, rng.gamma(2.0, 1.3, n), rng.exponential(0.6, n)
    )
    croissance_mm_an = croissance.clip(0, 30).round(2)

    df = pd.DataFrame(
        {
            "age": age,
            "sexe": sexe,
            "paquets_annee": paquets_annee,
            "taille_nodule_mm": taille_nodule_mm,
            "densite_hu": densite_hu,
            "spiculation": spiculation,
            "contour_irregulier": contour_irregulier,
            "lobe_superieur": lobe_superieur,
            "croissance_mm_an": croissance_mm_an,
            "antecedents_familiaux": antecedents_familiaux,
            TARGET: diagnostic,
        }
    )
    return df[FEATURES + [TARGET]]


def generer_lot_production():
    """Le lot de production : 300 patients d'une population qui a changé."""
    return generer(N_PRODUCTION, SEED_PRODUCTION, derive=True)


def ecrire(df, chemin):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(chemin, index=False)
    print(f"{len(df)} lignes écrites dans {chemin_relatif(chemin)}")
    print(f"Part de tumeurs malignes : {df[TARGET].mean() * 100:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Génère les données synthétiques.")
    parser.add_argument(
        "--drift",
        action="store_true",
        help="génère le lot de production (data/new/production_batch.csv)",
    )
    args = parser.parse_args()

    if args.drift:
        ecrire(generer_lot_production(), PRODUCTION_PATH)
        return

    params = charger_params()["data"]
    df = generer(params["n_samples"], SEED_REFERENCE)
    if params.get("include_production", False):
        # Réentraînement : on ajoute le lot de production aux données d'origine.
        df = pd.concat([df, generer_lot_production()], ignore_index=True)
    ecrire(df, DATA_PATH)


if __name__ == "__main__":
    main()
