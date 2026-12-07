"""SQLAlchemy prediction record persistence (PostgreSQL with local SQLite fallback) and Redis cache."""

from __future__ import annotations

import contextlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from mpesa_fraud.utils.io import ensure_dir
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    """Persisted fraud prediction record for auditability and drift monitoring."""

    __tablename__ = "fraud_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(64), index=True, unique=True)
    sender_customer_id: Mapped[str] = mapped_column(String(64), index=True)
    transaction_type: Mapped[str] = mapped_column(String(32))
    transaction_amount: Mapped[float] = mapped_column(Float)
    fraud_probability: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(16))
    prediction: Mapped[str] = mapped_column(String(16))
    recommended_action: Mapped[str] = mapped_column(String(32))
    model_version: Mapped[str] = mapped_column(String(32))
    features_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class PredictionStore:
    """Handles durable prediction storage (PostgreSQL or fallback SQLite) and optional Redis caching."""

    def __init__(
        self,
        database_url: str,
        fallback_sqlite_path: Path,
        redis_url: str | None = None,
    ) -> None:
        self.backend_name = "sqlite"
        self.engine = self._init_engine(database_url, fallback_sqlite_path)
        Base.metadata.create_all(self.engine)
        self.redis_client = self._init_redis(redis_url)

    def _init_engine(self, database_url: str, fallback_sqlite_path: Path) -> Any:
        try:
            engine = create_engine(database_url, pool_pre_ping=True, connect_args={"connect_timeout": 2})
            with engine.connect():
                pass
            self.backend_name = "postgresql" if "postgresql" in database_url else "custom_sql"
            return engine
        except Exception:
            ensure_dir(fallback_sqlite_path.parent)
            sqlite_uri = f"sqlite:///{fallback_sqlite_path.as_posix()}"
            self.backend_name = "sqlite_fallback"
            return create_engine(sqlite_uri, connect_args={"check_same_thread": False})

    def _init_redis(self, redis_url: str | None) -> Any | None:
        if not redis_url:
            return None
        try:
            import redis

            client = redis.from_url(redis_url, socket_connect_timeout=1, socket_timeout=1)
            client.ping()
            return client
        except Exception:
            return None

    @property
    def redis_connected(self) -> bool:
        return self.redis_client is not None

    def save_prediction(
        self,
        *,
        payload: dict[str, Any],
        prediction: dict[str, Any],
        transformed_features: list[float] | None = None,
    ) -> None:
        """Persist a scored transaction record for audit and on-demand SHAP explanation."""
        serialized_feats = json.dumps(transformed_features or [])
        with Session(self.engine) as session:
            existing = session.scalar(
                select(PredictionRecord).where(
                    PredictionRecord.transaction_id == prediction["transaction_id"]
                )
            )
            if existing is not None:
                existing.fraud_probability = float(prediction["fraud_probability"])
                existing.risk_level = str(prediction["risk_level"])
                existing.prediction = str(prediction["prediction"])
                existing.recommended_action = str(prediction["recommended_action"])
                existing.model_version = str(prediction["model_version"])
                existing.features_json = serialized_feats
            else:
                session.add(
                    PredictionRecord(
                        transaction_id=str(prediction["transaction_id"]),
                        sender_customer_id=str(payload.get("sender_customer_id", "UNKNOWN")),
                        transaction_type=str(payload.get("transaction_type", "Send Money")),
                        transaction_amount=float(payload.get("transaction_amount", 0.0)),
                        fraud_probability=float(prediction["fraud_probability"]),
                        risk_level=str(prediction["risk_level"]),
                        prediction=str(prediction["prediction"]),
                        recommended_action=str(prediction["recommended_action"]),
                        model_version=str(prediction["model_version"]),
                        features_json=serialized_feats,
                    )
                )
            session.commit()

        if self.redis_client is not None:
            with contextlib.suppress(Exception):
                self.redis_client.setex(
                    f"pred:{prediction['transaction_id']}",
                    3600,
                    json.dumps(prediction),
                )

    def get_prediction(self, transaction_id: str) -> dict[str, Any] | None:
        """Retrieve a previously scored transaction and its transformed feature vector."""
        with Session(self.engine) as session:
            rec = session.scalar(
                select(PredictionRecord).where(PredictionRecord.transaction_id == transaction_id)
            )
            if rec is None:
                return None
            return {
                "transaction_id": rec.transaction_id,
                "fraud_probability": rec.fraud_probability,
                "risk_level": rec.risk_level,
                "prediction": rec.prediction,
                "recommended_action": rec.recommended_action,
                "model_version": rec.model_version,
                "transformed_features": json.loads(rec.features_json),
            }
