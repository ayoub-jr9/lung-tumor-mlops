"""Chargement du modèle, validation d'un patient et prédiction."""
import math

import joblib
import pandas as pd

from src.config import BINAIRES, FEATURES, LIMITES, MODEL_PATH

SEUIL = 0.5  # probabilité à partir de laquelle on prédit « malin »


def charger_modele(chemin=MODEL_PATH):
    """Charge le fichier produit par src/train.py (modèle + informations)."""
    return joblib.load(chemin)


def version_modele(bundle):
    """Exemple : « random_forest (2026-12-03 22:37 UTC) »."""
    return f"{bundle['model_type']} ({bundle['trained_at']})"


def valider_patient(patient):
    """Renvoie la liste des erreurs (liste vide = patient valide)."""
    if not isinstance(patient, dict):
        return ["le corps de la requête doit être un objet JSON"]

    erreurs = []
    for champ in FEATURES:
        if champ not in patient or patient[champ] is None:
            erreurs.append(f"champ manquant : {champ}")
            continue
        valeur = patient[champ]
        if isinstance(valeur, bool) or not isinstance(valeur, (int, float)):
            erreurs.append(f"{champ} doit être un nombre")
            continue
        if math.isnan(valeur):
            erreurs.append(f"{champ} doit être un nombre")
            continue
        if champ in BINAIRES:
            if valeur not in (0, 1):
                erreurs.append(f"{champ} doit valoir 0 ou 1")
            continue
        mini, maxi = LIMITES[champ]
        if not mini <= valeur <= maxi:
            erreurs.append(f"{champ} doit être entre {mini} et {maxi}")
    return erreurs


def predire(bundle, patient):
    """Renvoie (prediction, probabilite_malin) pour un patient déjà validé."""
    X = pd.DataFrame([[patient[f] for f in FEATURES]], columns=FEATURES)
    proba = float(bundle["modele"].predict_proba(X)[0, 1])
    prediction = "malin" if proba >= SEUIL else "benin"
    return prediction, round(proba, 3)
