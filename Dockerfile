# 1. Image de base : Python 3.12 léger
FROM python:3.12-slim

# 2. Dossier de travail dans le conteneur
WORKDIR /app

# 3. Dépendances d'exécution uniquement (pas pytest ni dvc)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Code, interface, et le modèle produit par « dvc repro »
COPY params.yaml .
COPY src/ src/
COPY templates/ templates/
COPY models/model.joblib models/model.joblib
COPY reports/metrics.json reports/metrics.json

# 5. Port de l'API et commande de démarrage
EXPOSE 5000
CMD ["python", "-m", "src.app"]
