"""Base model abstractions and unified artifact container for fraud classifiers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class FraudModel(Protocol):
    """Uniform interface implemented by all tabular, boosted, anomaly, and PyTorch models."""

    name: str
    device_used: str

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> FraudModel: ...

    def predict_fraud_proba(self, x: np.ndarray) -> np.ndarray: ...

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float]: ...

    def save(self, path: Path) -> Path: ...


@dataclass
class TrainingRunSummary:
    """Metadata produced after fitting a single candidate model."""

    model_name: str
    device_used: str
    train_duration_sec: float
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    artifact_path: Path | None = None
    extra_info: dict[str, Any] = field(default_factory=dict)
