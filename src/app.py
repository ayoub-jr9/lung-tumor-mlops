"""API Flask + page web.

    python -m src.app   -> http://localhost:5000

    GET  /          page web avec un formulaire
    GET  /health    l'API et le modèle sont-ils chargés ?
    POST /predict   un patient (JSON) -> bénin / malin + probabilité
    GET  /metrics   compteurs de prédictions (monitoring)
"""
import csv
from datetime import datetime

from flask import Flask, jsonify, render_template, request

from src.config import FEATURES, MODEL_PATH, PREDICTIONS_LOG_PATH, ROOT
from src.predict import charger_modele, predire, valider_patient, version_modele

app = Flask("app", root_path=str(ROOT), template_folder="templates")
app.json.ensure_ascii = False  # afficher « être » et non « être »
app.config["PREDICTIONS_LOG"] = PREDICTIONS_LOG_PATH

_etat = {"bundle": None}
compteurs = {"total": 0, "benin": 0, "malin": 0, "erreurs": 0}

# Patient pré-rempli dans le formulaire de la page web
EXEMPLE = {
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


def definir_modele(bundle):
    """Permet aux tests d'utiliser un modèle déjà chargé."""
    _etat["bundle"] = bundle


def obtenir_modele():
    """Charge le modèle au premier besoin (None s'il n'existe pas encore)."""
    if _etat["bundle"] is None and MODEL_PATH.exists():
        _etat["bundle"] = charger_modele()
    return _etat["bundle"]


def journaliser(patient, prediction, proba):
    """Ajoute la prédiction au journal logs/predictions.csv (monitoring)."""
    chemin = app.config["PREDICTIONS_LOG"]
    chemin.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not chemin.exists()
    with open(chemin, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["horodatage"] + FEATURES + ["prediction", "probabilite_malin"])
        w.writerow(
            [datetime.now().isoformat(timespec="seconds")]
            + [patient[c] for c in FEATURES]
            + [prediction, proba]
        )


@app.get("/")
def accueil():
    return render_template("index.html", exemple=EXEMPLE, champs=FEATURES)


@app.get("/health")
def health():
    bundle = obtenir_modele()
    if bundle is None:
        return jsonify(status="modele absent : lancer dvc repro ou dvc pull"), 503
    return jsonify(status="ok", modele=version_modele(bundle))


@app.post("/predict")
def predict():
    bundle = obtenir_modele()
    if bundle is None:
        return jsonify(erreurs=["modele absent : lancer dvc repro ou dvc pull"]), 503

    patient = request.get_json(silent=True)
    erreurs = valider_patient(patient)
    if erreurs:
        compteurs["erreurs"] += 1
        return jsonify(erreurs=erreurs), 400

    prediction, proba = predire(bundle, patient)
    compteurs["total"] += 1
    compteurs[prediction] += 1
    journaliser(patient, prediction, proba)
    return jsonify(
        prediction=prediction,
        probabilite_malin=proba,
        version_modele=version_modele(bundle),
    )


@app.get("/metrics")
def metrics():
    return jsonify(compteurs)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
