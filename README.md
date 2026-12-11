# lung-tumor-mlops

Projet MLOps : classification de nodules pulmonaires (bénin / malin) à partir de
10 paramètres. Les données sont **synthétiques** (générées par `src/generate_data.py`).

Chaîne : pipeline DVC (données → validation → entraînement) → API Flask → tests
pytest → Git + DVC → CI GitHub Actions → Docker → CD (ghcr.io) → monitoring.

## Environnement utilisé

Ubuntu (machine virtuelle VMware) ouvert dans VS Code avec l'extension **Remote - SSH**.

```bash
# Reprendre le travail à chaque séance (terminal VS Code connecté en SSH)
cd ~/projets/lung-tumor-mlops
source venv/bin/activate
```

## Démarrage rapide

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt

dvc repro            # génère les données, les valide, entraîne le modèle
pytest -v            # 9 tests
python -m src.app    # API sur http://localhost:5000
```

## Commandes utiles

| Commande | Rôle |
|----------|------|
| `python -m src.generate_data` | données d'entraînement `data/raw/lung_nodules.csv` |
| `python -m src.validate_data` | contrôle qualité des données |
| `python -m src.train` | entraînement + métriques + porte de qualité |
| `python -m src.generate_data --drift` | lot de production `data/new/production_batch.csv` |
| `python -m src.monitor data/new/production_batch.csv` | détection de dérive |
| `docker build -t lung-tumor-api:1.0 .` | image Docker de l'API |

Les réglages (taille des données, type de modèle, seuils de qualité) sont dans
`params.yaml`.
