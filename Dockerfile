
# Image Python de base
FROM python:3.12-slim

# Répertoire de travail dans le conteneur
WORKDIR /app

# Variables d'environnement
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=model.joblib
ENV DATA_PATH=adult.zip

# Copier le fichier des dépendances
COPY requirements-api.txt .

# Installer les dépendances
RUN pip install --no-cache-dir -r requirements-api.txt

# Copier les fichiers nécessaires au fonctionnement de l'API
COPY app.py .
COPY model_pipeline.py .
COPY monitoring.py .
COPY model.joblib .
COPY model_scaler.joblib .
COPY adult.zip .

# Port utilisé par FastAPI
EXPOSE 8000

# Lancer l'application FastAPI avec Uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
