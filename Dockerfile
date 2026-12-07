# Image de base Python légère
FROM python:3.10-slim

# Désactiver les fichiers .pyc et afficher les logs directement
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Dossier de travail dans le conteneur
WORKDIR /app

# Installer uniquement les dépendances nécessaires à l'API et MLflow
COPY requirements_docker.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements_docker.txt

# Copier le code de l'application et les artefacts MLflow (mlruns, mlflow.db, etc.)
COPY . .

# Exposer le port de l'API FastAPI
EXPOSE 8000

# Lancer l'API FastAPI définie dans app.py
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
