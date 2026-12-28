"""monitoring.py : runs MLflow -> Elasticsearch + journal JSON (atelier 7)."""

import json
import logging
import os
import socket
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import mlflow
from elasticsearch import Elasticsearch
from mlflow.tracking import MlflowClient

logger = logging.getLogger("monitoring")

ES_URL = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
ES_INDEX = os.getenv("ES_RUNS_INDEX", "mlflow-metrics")
LOG_DIR = os.getenv("PIPELINE_LOG_DIR", "logs")


def log_event(event, **fields):
    """Ajoute une ligne JSON dans logs/pipeline.jsonl (lue par Filebeat)."""
    record = {
        "event_time": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "host": socket.gethostname(),
    }
    record.update({k: v for k, v in fields.items() if v is not None})
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        chemin = os.path.join(LOG_DIR, "pipeline.jsonl")
        with open(chemin, "a", encoding="utf-8") as fichier:
            fichier.write(json.dumps(record, default=str) + "\n")
    except OSError as exc:
        logger.warning("Journal JSON impossible : %s", exc)


def build_run_document(run_id, status, duration):
    """Construit le document Elasticsearch d'un run MLflow."""
    client = MlflowClient()
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    doc = {
        "@timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "run_name": run.info.run_name,
        "experiment_id": str(run.info.experiment_id),
        "experiment_name": experiment.name,
        "status": status,
        "duration_seconds": round(duration, 3),
        "host": socket.gethostname(),
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
    }
    for name, value in run.data.params.items():
        doc[f"param_{name}"] = str(value)
    for name, value in run.data.metrics.items():
        doc[f"metric_{name}"] = float(value)
    if "model_type" in run.data.params:
        doc["model_type"] = run.data.params["model_type"]
    return doc


def send_run_to_elasticsearch(run_id, status, duration):
    """Indexe un run MLflow dans Elasticsearch. Retourne le document (ou None)."""
    try:
        doc = build_run_document(run_id, status, duration)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Lecture du run MLflow impossible : %s", exc)
        return None
    try:
        es = Elasticsearch(ES_URL, request_timeout=3, max_retries=0)
        es.index(index=ES_INDEX, id=run_id, document=doc)
    except Exception as exc:  # noqa: BLE001 - ne jamais casser l'entraînement
        logger.warning("Envoi vers Elasticsearch impossible : %s", exc)
    return doc


@contextmanager
def monitored_run(run_name=None, **kwargs):
    """Comme mlflow.start_run : envoi vers Elasticsearch et journal JSON."""
    started = time.monotonic()
    status = "FINISHED"
    erreur = None
    log_event("run_started", run_name=run_name)
    with mlflow.start_run(run_name=run_name, **kwargs) as run:
        try:
            yield run
        except BaseException as exc:
            status = "FAILED"
            erreur = repr(exc)
            raise
        finally:
            duree = time.monotonic() - started
            doc = send_run_to_elasticsearch(run.info.run_id, status, duree) or {}
            log_event(
                "run_finished" if status == "FINISHED" else "run_failed",
                run_id=run.info.run_id,
                run_name=run_name,
                status=status,
                model_type=doc.get("model_type"),
                duration_seconds=round(duree, 3),
                metric_accuracy=doc.get("metric_accuracy"),
                metric_roc_auc=doc.get("metric_roc_auc"),
                error=erreur,
            )
