"""Tests du modèle : porte de qualité et métriques cohérentes."""


def test_modele_respecte_la_porte_de_qualite(entrainement, params):
    _, m = entrainement
    seuils = params["quality_gate"]
    assert m["recall"] >= seuils["min_recall"], (
        f"recall {m['recall']} < {seuils['min_recall']}"
    )
    assert m["accuracy"] >= seuils["min_accuracy"], (
        f"accuracy {m['accuracy']} < {seuils['min_accuracy']}"
    )


def test_metriques_entre_0_et_1(entrainement):
    _, m = entrainement
    for nom in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert 0.0 <= m[nom] <= 1.0, f"{nom} = {m[nom]}"
