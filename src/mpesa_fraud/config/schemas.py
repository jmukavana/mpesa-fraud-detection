"""Pydantic configuration schemas for the M-Pesa Fraud Detection Platform."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class GenerationConfig(BaseModel):
    """Parameters controlling synthetic transaction volume and time bounds."""

    num_transactions: int = Field(default=1_000_000, ge=100)
    chunk_size: int = Field(default=100_000, ge=100)
    num_customers: int = Field(default=50_000, ge=10)
    num_merchants: int = Field(default=5_000, ge=5)
    start_date: datetime
    end_date: datetime
    max_transaction_amount_kes: float = Field(default=250_000.0, gt=0)
    min_transaction_amount_kes: float = Field(default=10.0, gt=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> GenerationConfig:
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be strictly after start_date.")
        if self.min_transaction_amount_kes >= self.max_transaction_amount_kes:
            raise ValueError("min_transaction_amount_kes must be less than max_transaction_amount_kes.")
        return self


class TransactionTypeSpec(BaseModel):
    """Statistical distribution and limits for a single M-Pesa transaction type."""

    weight: float = Field(gt=0.0, le=1.0)
    mean_amount_kes: float = Field(gt=0.0)
    std_log: float = Field(gt=0.0)
    max_amount_kes: float = Field(gt=0.0)


class FraudSimulationConfig(BaseModel):
    """Fraud prevalence and scenario mix configuration."""

    target_fraud_rate: float = Field(default=0.02, gt=0.0, lt=0.5)
    benign_anomaly_rate: float = Field(default=0.015, ge=0.0, lt=0.5)
    scenario_weights: dict[str, float]

    @model_validator(mode="after")
    def validate_weights(self) -> FraudSimulationConfig:
        total = sum(self.scenario_weights.values())
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"fraud_simulation.scenario_weights must sum to 1.0, got {total:.6f}.")
        if any(w <= 0 for w in self.scenario_weights.values()):
            raise ValueError("All scenario weights must be strictly positive.")
        return self


class SplitConfig(BaseModel):
    """Dataset splitting strategy and ratios."""

    strategy: Literal["time_based"] = "time_based"
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_ratios(self) -> SplitConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}.")
        return self


class DataPathsConfig(BaseModel):
    """Layered Parquet storage paths."""

    raw_dir: str = "data/raw"
    validated_dir: str = "data/validated"
    processed_dir: str = "data/processed"
    features_dir: str = "data/features"
    predictions_dir: str = "data/predictions"


class DataConfig(BaseModel):
    """Top-level data generation and pipeline configuration."""

    seed: int = Field(default=42, ge=0)
    currency: str = Field(default="KES")
    generation: GenerationConfig
    transaction_types: dict[str, TransactionTypeSpec]
    fraud_simulation: FraudSimulationConfig
    splits: SplitConfig
    paths: DataPathsConfig

    @model_validator(mode="after")
    def validate_transaction_type_weights(self) -> DataConfig:
        total = sum(spec.weight for spec in self.transaction_types.values())
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"transaction_types weights must sum to 1.0, got {total:.6f}.")
        return self


class HardwareConfig(BaseModel):
    """Hardware detection and GPU routing policy."""

    device: Literal["auto", "cuda", "cpu"] = "auto"
    min_free_vram_mb: int = Field(default=1024, ge=128)
    gpu_enabled_models: list[str] = Field(
        default_factory=lambda: ["pytorch_mlp", "pytorch_autoencoder", "xgboost"]
    )
    allow_cudf_on_linux: bool = True


class RiskScoringConfig(BaseModel):
    """Risk tier thresholds and recommended actions."""

    low_threshold: float = Field(default=0.30, gt=0.0, lt=1.0)
    high_threshold: float = Field(default=0.70, gt=0.0, lt=1.0)
    classification_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    actions: dict[Literal["LOW", "MEDIUM", "HIGH"], str] = Field(
        default_factory=lambda: {"LOW": "ALLOW", "MEDIUM": "STEP_UP_AUTH", "HIGH": "REVIEW"}
    )

    @model_validator(mode="after")
    def validate_thresholds(self) -> RiskScoringConfig:
        if not (self.low_threshold < self.high_threshold):
            raise ValueError("low_threshold must be strictly less than high_threshold.")
        if not (self.low_threshold <= self.classification_threshold <= self.high_threshold):
            raise ValueError(
                "classification_threshold must lie between low_threshold and high_threshold."
            )
        return self


class BusinessImpactConfig(BaseModel):
    """Financial cost parameters for fraud evaluation."""

    false_positive_cost_kes: float = Field(default=150.0, ge=0.0)
    investigation_cost_kes: float = Field(default=250.0, ge=0.0)
    fraud_recovery_rate: float = Field(default=0.15, ge=0.0, le=1.0)


class ModelConfig(BaseModel):
    """Top-level model, hardware, and risk scoring configuration."""

    hardware: HardwareConfig
    risk_scoring: RiskScoringConfig
    business_impact: BusinessImpactConfig
    models: dict[str, dict[str, Any]]


class PyTorchTrainingConfig(BaseModel):
    """PyTorch neural network training hyperparameters."""

    batch_size: int = Field(default=1024, ge=16)
    eval_batch_size: int = Field(default=4096, ge=16)
    epochs: int = Field(default=30, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    early_stopping_patience: int = Field(default=5, ge=1)
    use_amp: bool = True
    grad_clip_norm: float = Field(default=1.0, gt=0.0)
    num_workers: int = Field(default=0, ge=0)
    checkpoint_dir: str = "models/checkpoints"


class OptunaConfig(BaseModel):
    """Hyperparameter optimization settings."""

    enabled: bool = True
    n_trials: int = Field(default=20, ge=1)
    timeout_seconds: int = Field(default=1800, ge=10)
    direction: Literal["maximize", "minimize"] = "maximize"
    metric: str = "pr_auc"
    sampler_seed: int = Field(default=42, ge=0)


class MLflowConfig(BaseModel):
    """MLflow tracking and model registry settings."""

    tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    experiment_name: str = "mpesa-fraud-detection"
    registered_model_name: str = "mpesa-fraud-detector"
    aliases: dict[str, str] = Field(
        default_factory=lambda: {
            "development": "development",
            "staging": "staging",
            "production": "production",
        }
    )


class ArtifactsConfig(BaseModel):
    """Artifact output directories."""

    models_dir: str = "models"
    reports_dir: str = "reports"


class TrainingConfig(BaseModel):
    """Top-level training pipeline configuration."""

    seed: int = Field(default=42, ge=0)
    primary_metric: str = "pr_auc"
    evaluation_k_values: list[int] = Field(default_factory=lambda: [100, 500, 1000, 5000])
    pytorch: PyTorchTrainingConfig
    optuna: OptunaConfig
    mlflow: MLflowConfig
    artifacts: ArtifactsConfig


class DriftConfig(BaseModel):
    """Evidently data and prediction drift thresholds."""

    psi_threshold: float = Field(default=0.20, gt=0.0)
    drifted_feature_share_threshold: float = Field(default=0.30, gt=0.0, le=1.0)
    prediction_drift_threshold: float = Field(default=0.15, gt=0.0, le=1.0)
    reference_window_size: int = Field(default=50_000, ge=100)
    current_window_size: int = Field(default=10_000, ge=100)
    report_output_dir: str = "reports/monitoring"


class PerformanceGatesConfig(BaseModel):
    """Validation gates that a candidate model must pass before promotion."""

    min_pr_auc: float = Field(default=0.70, gt=0.0, le=1.0)
    min_roc_auc: float = Field(default=0.85, gt=0.0, le=1.0)
    min_recall: float = Field(default=0.70, gt=0.0, le=1.0)
    min_f2: float = Field(default=0.65, gt=0.0, le=1.0)
    max_fpr: float = Field(default=0.05, gt=0.0, le=1.0)
    require_improvement_over_production: bool = True
    min_pr_auc_delta: float = Field(default=0.005, ge=0.0)


class RetrainingConfig(BaseModel):
    """Automated retraining triggers and safety constraints."""

    min_new_labeled_samples: int = Field(default=10_000, ge=100)
    max_days_since_last_train: int = Field(default=30, ge=1)
    trigger_on_data_drift: bool = True
    trigger_on_performance_degradation: bool = True
    auto_promote_without_gate: bool = False

    @model_validator(mode="after")
    def enforce_safe_promotion(self) -> RetrainingConfig:
        if self.auto_promote_without_gate:
            raise ValueError(
                "auto_promote_without_gate cannot be enabled; models must pass evaluation gates."
            )
        return self


class PrometheusConfig(BaseModel):
    """Prometheus instrumentation settings."""

    metrics_prefix: str = "mpesa_fraud"
    latency_buckets_seconds: list[float] = Field(
        default_factory=lambda: [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
    )


class MonitoringConfig(BaseModel):
    """Top-level MLOps monitoring and retraining configuration."""

    drift: DriftConfig
    performance_gates: PerformanceGatesConfig
    retraining: RetrainingConfig
    prometheus: PrometheusConfig


class AppSettings(BaseSettings):
    """Runtime environment settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["console", "json"] = "console"

    mpesa_device: Literal["auto", "cuda", "cpu"] = "auto"
    mpesa_random_seed: int = Field(default=42, ge=0)

    mpesa_config_dir: Path = Path("configs")
    mpesa_data_dir: Path = Path("data")
    mpesa_models_dir: Path = Path("models")
    mpesa_reports_dir: Path = Path("reports")

    mlflow_tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    mlflow_experiment_name: str = "mpesa-fraud-detection"

    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_key: str = "change-me-in-production"
    database_url: str = "postgresql+psycopg://mpesa:mpesa_dev_password@localhost:5432/mpesa_fraud"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"


class PlatformConfig(BaseModel):
    """Unified validated platform configuration."""

    project_root: Path
    settings: AppSettings
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    monitoring: MonitoringConfig
