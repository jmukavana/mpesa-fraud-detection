"""Prometheus operational and ML prediction metrics for the FastAPI service."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)


class FraudMetricsRegistry:
    """Isolated Prometheus metrics registry (safe across repeated test app instantiations)."""

    def __init__(self, prefix: str = "mpesa_fraud") -> None:
        self.registry = CollectorRegistry()
        self.predictions_total = Counter(
            f"{prefix}_predictions_total",
            "Total fraud predictions served",
            labelnames=["risk_level", "prediction", "endpoint"],
            registry=self.registry,
        )
        self.errors_total = Counter(
            f"{prefix}_api_errors_total",
            "Total API errors encountered",
            labelnames=["endpoint", "status_code"],
            registry=self.registry,
        )
        self.prediction_latency_seconds = Histogram(
            f"{prefix}_prediction_latency_seconds",
            "End-to-end fraud prediction latency in seconds",
            labelnames=["endpoint"],
            buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
            registry=self.registry,
        )
        self.fraud_probability_hist = Histogram(
            f"{prefix}_fraud_probability",
            "Distribution of predicted fraud probabilities",
            buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0),
            registry=self.registry,
        )

    def observe_prediction(self, risk_level: str, prediction: str, prob: float, endpoint: str) -> None:
        self.predictions_total.labels(
            risk_level=risk_level,
            prediction=prediction,
            endpoint=endpoint,
        ).inc()
        self.fraud_probability_hist.observe(prob)

    def render_prometheus(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
