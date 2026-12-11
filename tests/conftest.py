"""Préparation commune aux tests (fixtures pytest)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

# Permet « import src... » quand on lance simplement « pytest » à la racine du projet.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PATH, MODEL_PATH, charger_params  # noqa: E402
from src.generate_data import SEED_REFERENCE, generer, generer_lot_production  # noqa: E402


@pytest.fixture(scope="session")
def params():
    return charger_params()


@pytest.fixture(scope="session")
def donnees(params):
    """Les données d'entraînement (générées en mémoire si le fichier n'existe pas)."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    df = generer(params["data"]["n_samples"], SEED_REFERENCE)
    if params["data"].get("include_production", False):
        df = pd.concat([df, generer_lot_production()], ignore_index=True)
    return df


@pytest.fixture(scope="session")
def entrainement(donnees, params):
    """Entraîne le modèle avec params.yaml : renvoie (modele, metriques)."""
    from src.train import entrainer

    return entrainer(donnees, params)


@pytest.fixture
def client(entrainement, tmp_path):
    """Client de test de l'API, avec le modèle de models/model.joblib s'il existe."""
    import src.app as app_module
    from src.predict import charger_modele

    if MODEL_PATH.exists():
        bundle = charger_modele()
    else:
        modele, m = entrainement
        bundle = {
            "modele": modele,
            "model_type": m["model_type"],
            "trained_at": m["trained_at"],
        }
    app_module.definir_modele(bundle)
    # Les tests n'écrivent pas dans le vrai journal logs/predictions.csv
    app_module.app.config["PREDICTIONS_LOG"] = tmp_path / "predictions.csv"
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


@pytest.fixture
def patient_valide():
    return {
        "age": 68,
        "sexe": 1,
        "paquets_annee": 40,
        "taille_nodule_mm": 22,
        "densite_hu": 20,
        "spiculation": 1,
        "contour_irregulier": 1,
        "lobe_superieur": 1,
        "croissance_mm_an": 3.5,
        "antecedents_familiaux": 0,
    }
