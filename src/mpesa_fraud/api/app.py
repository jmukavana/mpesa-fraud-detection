"""FastAPI Fraud Detection REST Service (v1)."""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status

from mpesa_fraud import __version__
from mpesa_fraud.api.metrics import FraudMetricsRegistry
from mpesa_fraud.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ExplanationResponse,
    FraudPredictionResponse,
    HealthResponse,
    TransactionRequest,
)
from mpesa_fraud.api.storage import PredictionStore
from mpesa_fraud.config import load_platform_config
from mpesa_fraud.inference.predictor import ProductionFraudPredictor
from mpesa_fraud.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


class ServiceState:
    """Application state holding loaded predictor, persistence store, and Prometheus metrics."""

    def __init__(self) -> None:
        self.predictor: ProductionFraudPredictor | None = None
        self.store: PredictionStore | None = None
        self.metrics: FraudMetricsRegistry = FraudMetricsRegistry()
        self.require_api_key: bool = os.getenv("REQUIRE_API_KEY", "false").lower() == "true"
        self.expected_api_key: str = os.getenv("API_KEY", "change-me-in-production")


def create_app(
    model_bundle_dir: Path | None = None,
    sqlite_path: Path | None = None,
) -> FastAPI:
    """Application factory creating the FastAPI fraud detection service."""
    state = ServiceState()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        cfg = load_platform_config()
        configure_logging(level=cfg.settings.log_level, log_format=cfg.settings.log_format)
        state.expected_api_key = cfg.settings.api_key

        bundle_path = model_bundle_dir or (
            cfg.project_root / cfg.training.artifacts.models_dir / "production"
        )
        db_fallback = sqlite_path or (
            cfg.project_root / cfg.data.paths.predictions_dir / "predictions.db"
        )
        state.store = PredictionStore(
            database_url=cfg.settings.database_url,
            fallback_sqlite_path=db_fallback,
            redis_url=cfg.settings.redis_url,
        )
        try:
            state.predictor = ProductionFraudPredictor(bundle_path)
        except FileNotFoundError as exc:
            logger.warning("model_bundle_missing_at_startup", error=str(exc))
            state.predictor = None

        yield

    app = FastAPI(
        title="M-Pesa Fraud Detection Platform API",
        description=(
            "Real-time and batch fraud risk scoring API with SHAP explainability, "
            "configurable risk tiering, and Prometheus instrumentation."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.service = state

    async def verify_auth(x_api_key: str | None = Header(default=None)) -> None:
        if state.require_api_key and x_api_key != state.expected_api_key:
            state.metrics.errors_total.labels(endpoint="auth", status_code="401").inc()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    @app.middleware("http")
    async def timing_and_logging_middleware(request: Request, call_next: Any) -> Response:
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=round(elapsed_ms, 3),
        )
        return response

    @app.get("/api/v1/fraud/health", response_model=HealthResponse, tags=["System"])
    async def health() -> HealthResponse:
        loaded = state.predictor is not None
        return HealthResponse(
            status="healthy" if loaded else "degraded",
            model_loaded=loaded,
            model_name=state.predictor.model_name if loaded else None,
            model_version=state.predictor.model_version if loaded else None,
            database_backend=state.store.backend_name if state.store else "uninitialized",
            redis_connected=state.store.redis_connected if state.store else False,
        )

    @app.get(
        "/api/v1/fraud/model-info",
        dependencies=[Depends(verify_auth)],
        tags=["Model"],
    )
    async def model_info() -> dict[str, Any]:
        if state.predictor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Production model is not loaded.",
            )
        return state.predictor.get_model_info()

    @app.get("/api/v1/fraud/metrics", tags=["Monitoring"])
    async def metrics() -> Response:
        payload, media_type = state.metrics.render_prometheus()
        return Response(content=payload, media_type=media_type)

    @app.post(
        "/api/v1/fraud/predict",
        response_model=FraudPredictionResponse,
        dependencies=[Depends(verify_auth)],
        tags=["Fraud Scoring"],
    )
    async def predict(txn: TransactionRequest) -> FraudPredictionResponse:
        if state.predictor is None:
            state.metrics.errors_total.labels(endpoint="predict", status_code="503").inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Production model is not loaded.",
            )
        t0 = time.perf_counter()
        payload = txn.model_dump()
        context = payload.pop("velocity_context", None)
        scored = state.predictor.predict_one(payload, context=context, return_features=True)
        feats = scored.pop("_transformed_features")

        if state.store is not None:
            state.store.save_prediction(
                payload=payload,
                prediction=scored,
                transformed_features=feats.tolist(),
            )

        elapsed = time.perf_counter() - t0
        state.metrics.prediction_latency_seconds.labels(endpoint="predict").observe(elapsed)
        state.metrics.observe_prediction(
            risk_level=scored["risk_level"],
            prediction=scored["prediction"],
            prob=float(scored["fraud_probability"]),
            endpoint="predict",
        )
        return FraudPredictionResponse(**scored)

    @app.post(
        "/api/v1/fraud/predict/batch",
        response_model=BatchPredictionResponse,
        dependencies=[Depends(verify_auth)],
        tags=["Fraud Scoring"],
    )
    async def predict_batch(req: BatchPredictionRequest) -> BatchPredictionResponse:
        if state.predictor is None:
            state.metrics.errors_total.labels(endpoint="predict_batch", status_code="503").inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Production model is not loaded.",
            )
        t0 = time.perf_counter()
        payloads: list[dict[str, Any]] = []
        contexts: list[dict[str, Any] | None] = []
        for item in req.transactions:
            d = item.model_dump()
            contexts.append(d.pop("velocity_context", None))
            payloads.append(d)

        results = state.predictor.predict_batch(payloads, contexts=contexts)
        elapsed = time.perf_counter() - t0
        state.metrics.prediction_latency_seconds.labels(endpoint="predict_batch").observe(elapsed)
        for res in results:
            state.metrics.observe_prediction(
                risk_level=res["risk_level"],
                prediction=res["prediction"],
                prob=float(res["fraud_probability"]),
                endpoint="predict_batch",
            )

        return BatchPredictionResponse(
            count=len(results),
            predictions=[FraudPredictionResponse(**r) for r in results],
            processing_time_ms=round(elapsed * 1000.0, 3),
        )

    @app.get(
        "/api/v1/fraud/explain/{transaction_id}",
        response_model=ExplanationResponse,
        dependencies=[Depends(verify_auth)],
        tags=["Explainability"],
    )
    async def explain_transaction(transaction_id: str) -> ExplanationResponse:
        if state.predictor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Production model is not loaded.",
            )
        if state.store is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Prediction store is not initialized.",
            )
        record = state.store.get_prediction(transaction_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Transaction '{transaction_id}' not found in prediction history.",
            )
        feats = np.asarray(record["transformed_features"], dtype=np.float32)
        if feats.size == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Stored feature vector is unavailable for this transaction.",
            )
        explanation = state.predictor.explain_features(
            x_row=feats,
            fraud_probability=float(record["fraud_probability"]),
            prediction=str(record["prediction"]),
        )
        return ExplanationResponse(
            transaction_id=transaction_id,
            model_version=str(record["model_version"]),
            **explanation,
        )

    return app


app = create_app()
