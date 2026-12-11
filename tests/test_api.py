"""Tests de l'API : /health répond, /predict accepte un bon patient et refuse les mauvais."""


def test_health(client):
    rep = client.get("/health")
    assert rep.status_code == 200
    assert rep.get_json()["status"] == "ok"


def test_prediction_valide(client, patient_valide):
    rep = client.post("/predict", json=patient_valide)
    assert rep.status_code == 200
    data = rep.get_json()
    assert data["prediction"] in ("benin", "malin")
    assert 0.0 <= data["probabilite_malin"] <= 1.0


def test_champ_manquant_renvoie_400(client, patient_valide):
    del patient_valide["sexe"]
    rep = client.post("/predict", json=patient_valide)
    assert rep.status_code == 400
    assert "champ manquant : sexe" in rep.get_json()["erreurs"]


def test_valeur_hors_limite_renvoie_400(client, patient_valide):
    patient_valide["taille_nodule_mm"] = 250
    rep = client.post("/predict", json=patient_valide)
    assert rep.status_code == 400
    assert "taille_nodule_mm doit être entre 1 et 100" in rep.get_json()["erreurs"]
