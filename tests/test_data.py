"""Tests des données : colonnes, validité, et la validation détecte bien une erreur."""
from src.config import FEATURES, TARGET
from src.validate_data import valider


def test_colonnes_presentes(donnees):
    for col in FEATURES + [TARGET]:
        assert col in donnees.columns, f"colonne manquante : {col}"


def test_donnees_valides(donnees):
    assert valider(donnees) == []


def test_validation_detecte_une_erreur(donnees):
    abimees = donnees.copy()
    abimees.loc[0, "age"] = 250  # âge impossible
    erreurs = valider(abimees)
    assert len(erreurs) >= 1
    assert any("age" in e for e in erreurs)
