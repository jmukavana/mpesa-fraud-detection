"""Celery asynchronous background tasks for batch scoring, drift monitoring, and retraining."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from celery import Celery

from mpesa_fraud.config import load_platform_config
from mpesa_fraud.inference.predictor import ProductionFraudPredictor

BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/1")
RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/2")

celery_app = Celery(
    "mpesa_fraud_tasks",
    broker=BROKER_URL,
    backend=RESULT_BACKEND,
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
)


@celery_app.task(name="mpesa_fraud.score_batch_async")
def score_batch_async(transactions: list[dict[str, Any]], bundle_dir: str | None = None) -> list[dict[str, Any]]:
    """Asynchronously score a large batch of transactions using the production bundle."""
    cfg = load_platform_config()
    target_dir = Path(bundle_dir) if bundle_dir else (cfg.project_root / cfg.training.artifacts.models_dir / "production")
    predictor = ProductionFraudPredictor(target_dir)
    return predictor.predict_batch(transactions)
