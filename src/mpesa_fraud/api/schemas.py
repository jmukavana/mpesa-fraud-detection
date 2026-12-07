"""Pydantic request and response schemas for the Fraud Detection REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

TransactionTypeLiteral = Literal[
    "Send Money",
    "Buy Goods",
    "PayBill",
    "Withdraw Cash",
    "Deposit",
    "Airtime Purchase",
    "Bank Transfer",
    "Reversal",
]


class TransactionRequest(BaseModel):
    """Input payload for scoring a single M-Pesa transaction."""

    transaction_id: str = Field(..., min_length=1, max_length=64)
    transaction_reference: str = Field(default="UA00000000", max_length=64)
    sender_phone: str = Field(default="+254700000000", max_length=32)
    receiver_phone: str = Field(default="+254700000001", max_length=32)
    sender_customer_id: str = Field(..., min_length=1, max_length=64)
    receiver_customer_id: str = Field(..., min_length=1, max_length=64)
    transaction_type: TransactionTypeLiteral
    transaction_amount: float = Field(..., gt=0.0, le=500_000.0)
    transaction_fee: float = Field(default=0.0, ge=0.0)
    transaction_status: Literal["COMPLETED", "FAILED", "REVERSED"] = "COMPLETED"
    transaction_timestamp: datetime
    sender_account_age_days: int = Field(default=365, ge=0)
    receiver_account_age_days: int = Field(default=365, ge=0)
    sender_transaction_count_24h: int = Field(default=1, ge=0)
    sender_transaction_count_7d: int = Field(default=5, ge=0)
    sender_transaction_count_30d: int = Field(default=15, ge=0)
    sender_average_transaction_amount: float = Field(default=2000.0, gt=0.0)
    sender_device_id: str = Field(default="DEV_UNKNOWN", max_length=64)
    receiver_device_id: str = Field(default="DEV_UNKNOWN", max_length=64)
    device_ip: str = Field(default="0.0.0.0", max_length=64)
    sender_location: str = Field(default="Nairobi", max_length=64)
    receiver_location: str = Field(default="Nairobi", max_length=64)
    sender_kyc_level: Literal["TIER_1", "TIER_2", "TIER_3"] = "TIER_2"
    receiver_kyc_level: Literal["TIER_1", "TIER_2", "TIER_3"] = "TIER_2"
    is_international: int = Field(default=0, ge=0, le=1)
    is_new_device: int = Field(default=0, ge=0, le=1)
    is_new_recipient: int = Field(default=0, ge=0, le=1)
    previous_failed_transactions: int = Field(default=0, ge=0)
    transaction_channel: str = Field(default="MPESA_APP", max_length=32)
    velocity_context: dict[str, float] | None = Field(
        default=None,
        description="Optional real-time historical velocity/graph context from stream state.",
    )


class FraudPredictionResponse(BaseModel):
    """Standard single-transaction fraud prediction response."""

    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    prediction: Literal["LEGITIMATE", "SUSPICIOUS"]
    recommended_action: str
    model_version: str


class BatchPredictionRequest(BaseModel):
    """Batch scoring request payload."""

    transactions: list[TransactionRequest] = Field(..., min_length=1, max_length=5000)


class BatchPredictionResponse(BaseModel):
    """Batch scoring response payload."""

    count: int
    predictions: list[FraudPredictionResponse]
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Service liveness and readiness status."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
    database_backend: str
    redis_connected: bool


class FeatureContribution(BaseModel):
    """Single feature attribution from SHAP."""

    feature: str
    shap_value: float


class ExplanationResponse(BaseModel):
    """Local SHAP explanation for a scored transaction."""

    transaction_id: str
    fraud_probability: float
    classification: str
    explainer_type: str
    top_contributing_features: list[FeatureContribution]
    positive_risk_contributors: list[FeatureContribution]
    risk_reducing_factors: list[FeatureContribution]
    disclaimer: str
    model_version: str
    extra: dict[str, Any] = Field(default_factory=dict)
