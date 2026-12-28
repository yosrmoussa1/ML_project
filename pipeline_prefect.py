
"""
pipeline_prefect.py
-------------------
Orchestration du pipeline ML avec Prefect (tasks + flows).

Flows :
    all, train, evaluate, predict, code, install, fetch, api

Lancement :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow api

MLflow :
    Enregistrement des paramètres, métriques et modèles.
"""
import os
import argparse
import subprocess
import mlflow
import mlflow.sklearn

from prefect import flow, get_run_logger, task

import main as steps
from monitoring import monitored_run
# --------------------------------------------------------------------------- #
# CONFIGURATION DOCKER
# --------------------------------------------------------------------------- #

DOCKER_IMAGE = "yosrmoussa/yosr_moussa_4das_i7_mlops:latest"
DOCKER_CONTAINER = "adult-income-api"
DOCKER_PORT = "8000"

# --------------------------------------------------------------------------- #
# CONFIGURATION MLFLOW
# --------------------------------------------------------------------------- #

# Dossier local dans lequel MLflow enregistre les expériences
# mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

# Nom de l'expérience
mlflow.set_experiment("Adult Income")


# --------------------------------------------------------------------------- #
# TASKS (chacune appelle une fonction de main.py)
# --------------------------------------------------------------------------- #

@task(name="Récupérer le projet (git)")
def fetch_task(repo_url=None):
    steps.fetch_project(repo_url)


@task(name="Installer les dépendances", retries=2, retry_delay_seconds=10)
def install_task():
    steps.install_dependencies()


@task(name="Formatage du code (black)")
def format_task():
    steps.format_code()


@task(name="Qualité du code (flake8)")
def quality_task():
    steps.check_quality()


@task(name="Sécurité du code (bandit)")
def security_task():
    steps.check_security()


@task(name="Tests unitaires (pytest)")
def tests_task():
    steps.run_unit_tests()


@task(name="Préparation des données")
def prepare_task(data_path):
    return steps.run_prepare(data_path)


@task(name="Entraînement du modèle")
def train_task(X_train, y_train, model_type, k, tune_k):
    return steps.run_train(X_train, y_train, model_type, k, tune_k)


@task(name="Sauvegarder le modèle")
def save_task(model, model_path, scaler):
    steps.run_save(model, model_path, scaler)


@task(name="Charger le modèle")
def load_task(model_path):
    return steps.run_load(model_path)


@task(name="Évaluer le modèle")
def evaluate_task(model, X_test, y_test):
    return steps.run_evaluate(model, X_test, y_test)


@task(name="Prédiction")
def predict_task(model, X_test, y_test):
    return steps.run_predict(model, X_test, y_test)


@task(name="Lancer l'API FastAPI")
def api_task(model_path, host, port):
    steps.run_api(model_path, host, port)

# --------------------------------------------------------------------------- #
# TASKS DOCKER
# --------------------------------------------------------------------------- #

@task(name="Construire l'image Docker")
def docker_build_task():
    """Construire l'image Docker du projet."""
    subprocess.run(
        ["docker", "build", "-t", DOCKER_IMAGE, "."],
        check=True
    )


@task(name="Publier l'image sur Docker Hub")
def docker_push_task():
    """Publier l'image sur Docker Hub."""
    subprocess.run(
        ["docker", "push", DOCKER_IMAGE],
        check=True
    )


@task(name="Lancer le conteneur Docker")
def docker_run_task():
    """Remplacer l'ancien conteneur et lancer le nouveau."""

    # Supprimer l'ancien conteneur s'il existe
    subprocess.run(
        ["docker", "rm", "-f", DOCKER_CONTAINER],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False
    )

    # Lancer le nouveau conteneur
    subprocess.run(
        [
            "docker", "run", "-d",
            "--name", DOCKER_CONTAINER,
            "-p", f"{DOCKER_PORT}:{DOCKER_PORT}",
            DOCKER_IMAGE
        ],
        check=True
    )





# --------------------------------------------------------------------------- #
# FLOWS
# --------------------------------------------------------------------------- #

@flow(name="fetch")
def fetch_flow(repo_url: str | None = None):
    """Récupération du projet depuis le dépôt Git."""
    fetch_task(repo_url)


@flow(name="install")
def install_flow():
    """Installation des dépendances."""
    install_task()


@flow(name="code")
def code_flow(skip_install: bool = False):
    """Dépendances, formatage, qualité, sécurité et tests."""

    if not skip_install:
        install_task()

    format_task()
    quality_task()
    security_task()
    tests_task()


# --------------------------------------------------------------------------- #
# FLOW TRAIN AVEC MLFLOW
# --------------------------------------------------------------------------- #

@flow(name="train")
def train_flow(
    data_path: str = "adult.zip",
    model_path: str = "model.joblib",
    model_type: str = "gb",
    k: int = 12,
    tune_k: bool = False,
):
    """Préparation des données, entraînement et sauvegarde."""

    with monitored_run(run_name="prefect-train"):

        # Enregistrer les paramètres
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("k", k)
        mlflow.log_param("tune_k", tune_k)

        # Préparation des données
        X_train, X_test, y_train, y_test, scaler = prepare_task(data_path)

        # Entraînement
        model = train_task(
            X_train,
            y_train,
            model_type,
            k,
            tune_k,
        )

        # Enregistrer le modèle dans MLflow
        # Enregistrer le modèle dans MLflow
        model_info = mlflow.sklearn.log_model(
        model,
        name="gradient-boosting-model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        
        # Enregistrer le modèle dans le Model Registry
        mlflow.register_model(
        model_uri=model_info.model_uri,
        name="AdultIncomeModel"
        )

        # Sauvegarde locale du modèle
        save_task(model, model_path, scaler)

        # Évaluation du modèle
        metrics = evaluate_task(model, X_test, y_test)

        print("Métriques calculées :", metrics)
        # Enregistrer les métriques
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(name, float(value))

        return model


# --------------------------------------------------------------------------- #
# FLOW EVALUATE AVEC MLFLOW
# --------------------------------------------------------------------------- #

@flow(name="evaluate")
def evaluate_flow(
    data_path: str = "adult.zip",
    model_path: str = "model.joblib",
):
    """Chargement du modèle et évaluation."""

    with monitored_run(run_name="prefect-evaluate"):

        # Préparation des données de test
        _, X_test, _, y_test, _ = prepare_task(data_path)

        # Chargement du modèle
        model = load_task(model_path)

        # Évaluation
        metrics = evaluate_task(model, X_test, y_test)

        # Enregistrement des métriques dans MLflow
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(name, float(value))

        return metrics


# --------------------------------------------------------------------------- #
# FLOW PREDICT
# --------------------------------------------------------------------------- #

@flow(name="predict")
def predict_flow(
    data_path: str = "adult.zip",
    model_path: str = "model.joblib",
):
    """Chargement du modèle et prédiction."""

    _, X_test, _, y_test, _ = prepare_task(data_path)

    model = load_task(model_path)

    return predict_task(model, X_test, y_test)


# --------------------------------------------------------------------------- #
# FLOW API
# --------------------------------------------------------------------------- #

@flow(name="api")
def api_flow(
    model_path: str = "model.joblib",
    host: str = "127.0.0.1",
    port: int = 8000,
):
    """Lancement de l'API FastAPI."""

    api_task(model_path, host, port)


# --------------------------------------------------------------------------- #
# FLOW ALL AVEC MLFLOW
# --------------------------------------------------------------------------- #

@flow(name="all")
def all_flow(
    data_path: str = "adult.zip",
    model_path: str = "model.joblib",
    model_type: str = "gb",
    k: int = 12,
    tune_k: bool = False,
    skip_install: bool = False,
    repo_url: str | None = None,
):
    """
    Pipeline complet :
    git -> dépendances -> formatage -> qualité -> sécurité
    -> tests -> préparation -> entraînement -> sauvegarde
    -> évaluation -> prédiction.
    """

    logger = get_run_logger()

    # Récupération du projet si une URL est fournie
    if repo_url:
        fetch_task(repo_url)

    # Vérification et qualité du code
    code_flow(skip_install=skip_install)

    # Démarrer une exécution MLflow
    with monitored_run(run_name="prefect-all"):

        # Enregistrer les paramètres
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("k", k)
        mlflow.log_param("tune_k", tune_k)

        # Préparation des données
        X_train, X_test, y_train, y_test, scaler = prepare_task(data_path)

        # Entraînement
        model = train_task(
            X_train,
            y_train,
            model_type,
            k,
            tune_k,
        )

        # Enregistrement du modèle dans MLflow
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
        )

        # Sauvegarde locale
        save_task(model, model_path, scaler)

        # Évaluation
        metrics = evaluate_task(model, X_test, y_test)

        # Enregistrement des métriques
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(name, float(value))

        # Prédiction
        predict_task(model, X_test, y_test)

        logger.info(
            "ROC-AUC final : %.3f",
            metrics["roc_auc"],
        )

        return metrics




# --------------------------------------------------------------------------- #
# FLOW CD - CONTINUOUS DEPLOYMENT
# --------------------------------------------------------------------------- #

@flow(name="cd")
def cd_flow():
    """Construire, publier et déployer l'application Docker."""

    # 1. Construction de l'image
    docker_build_task()

    # 2. Publication sur Docker Hub
    docker_push_task()

    # 3. Lancement du conteneur
    docker_run_task()



# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description="Pipeline Prefect - Adult Income"
    )

    p.add_argument(
        "--flow",
        default="all",
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "predict",
            "code",
            "install",
            "fetch",
            "api",
	    "cd",
        ],
        help="Flow à exécuter",
    )

    p.add_argument("--data", default="adult.zip")
    p.add_argument("--model", default="model.joblib")

    p.add_argument(
        "--model-type",
        choices=["gb", "knn"],
        default="gb",
    )

    p.add_argument(
        "--skip-install",
        action="store_true",
    )

    p.add_argument(
        "--repo-url",
        default=None,
        help="URL du dépôt Git distant",
    )

    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="Hôte de l'API (flow api)",
    )

    p.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port de l'API (flow api)",
    )

    return p.parse_args()


def main():
    a = parse_args()

    if a.flow == "all":
        all_flow(
            data_path=a.data,
            model_path=a.model,
            model_type=a.model_type,
            skip_install=a.skip_install,
            repo_url=a.repo_url,
        )

    elif a.flow in ("train", "entrainement"):
        train_flow(
            a.data,
            a.model,
            a.model_type,
        )

    elif a.flow == "evaluate":
        evaluate_flow(a.data, a.model)

    elif a.flow == "predict":
        predict_flow(a.data, a.model)

    elif a.flow == "code":
        code_flow(skip_install=a.skip_install)

    elif a.flow == "install":
        install_flow()

    elif a.flow == "fetch":
        fetch_flow(a.repo_url)

    elif a.flow == "api":
        api_flow(a.model, a.host, a.port)

    elif a.flow == "cd":
        cd_flow()


if __name__ == "__main__":
    main()
