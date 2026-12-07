"""Fraud detection model implementations (baseline, GBDTs, anomaly, and CUDA PyTorch)."""

from mpesa_fraud.models.base import FraudModel, TrainingRunSummary
from mpesa_fraud.models.pytorch_tabular import PyTorchTabularClassifier, TabularFraudNet
from mpesa_fraud.models.tabular_models import (
    IsolationForestFraudModel,
    SklearnCompatibleFraudModel,
    build_tabular_models,
)

__all__ = [
    "FraudModel",
    "IsolationForestFraudModel",
    "PyTorchTabularClassifier",
    "SklearnCompatibleFraudModel",
    "TabularFraudNet",
    "TrainingRunSummary",
    "build_tabular_models",
]
