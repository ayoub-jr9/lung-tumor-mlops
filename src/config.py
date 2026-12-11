"""Chemins du projet et description des variables (un seul endroit à modifier)."""
from pathlib import Path

import yaml

# Racine du projet (dossier qui contient src/, data/, params.yaml...)
ROOT = Path(__file__).resolve().parent.parent

PARAMS_PATH = ROOT / "params.yaml"
DATA_PATH = ROOT / "data" / "raw" / "lung_nodules.csv"
PRODUCTION_PATH = ROOT / "data" / "new" / "production_batch.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
VALIDATION_REPORT_PATH = ROOT / "reports" / "data_validation.json"
PREDICTIONS_LOG_PATH = ROOT / "logs" / "predictions.csv"

TARGET = "diagnostic"

# Les 10 variables d'entrée, dans l'ordre utilisé par le modèle.
FEATURES = [
    "age",
    "sexe",
    "paquets_annee",
    "taille_nodule_mm",
    "densite_hu",
    "spiculation",
    "contour_irregulier",
    "lobe_superieur",
    "croissance_mm_an",
    "antecedents_familiaux",
]

# Valeurs autorisées pour chaque variable : (minimum, maximum).
LIMITES = {
    "age": (18, 100),
    "sexe": (0, 1),
    "paquets_annee": (0, 150),
    "taille_nodule_mm": (1, 100),
    "densite_hu": (-1000, 400),
    "spiculation": (0, 1),
    "contour_irregulier": (0, 1),
    "lobe_superieur": (0, 1),
    "croissance_mm_an": (0, 30),
    "antecedents_familiaux": (0, 1),
}

# Variables qui ne peuvent valoir que 0 ou 1.
BINAIRES = [
    "sexe",
    "spiculation",
    "contour_irregulier",
    "lobe_superieur",
    "antecedents_familiaux",
]


def charger_params(chemin=PARAMS_PATH):
    """Lit params.yaml et renvoie un dictionnaire."""
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


def chemin_relatif(chemin):
    """Affiche un chemin par rapport à la racine du projet (plus lisible)."""
    try:
        return Path(chemin).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(chemin)
