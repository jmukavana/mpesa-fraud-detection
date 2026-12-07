"""Standalone production fraud predictor with risk tiering and SHAP explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from mpesa_fraud.explainability.shap_explainer import FraudSHAPExplainer
from mpesa_fraud.feature_engineering.engineer import (
    ALL_MODEL_FEATURES,
    build_inference_feature_dict,
)
from mpesa_fraud.models.pytorch_tabular import PyTorchTabularClassifier
from mpesa_fraud.utils.io import read_json
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)


class ProductionFraudPredictor:
    """Loads a saved production model bundle independently of the training pipeline."""

    def __init__(self, bundle_dir: Path) -> None:
        self.bundle_dir = Path(bundle_dir)
        meta_path = self.bundle_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Production model metadata not found at {meta_path}. Run training first."
            )

        self.metadata: dict[str, Any] = read_json(meta_path)
        self.model_name: str = str(self.metadata["model_name"])
        self.model_type: str = str(self.metadata["model_type"])
        self.model_version: str = str(self.metadata["model_version"])
        self.feature_names: list[str] = list(self.metadata["feature_names"])

        risk_cfg = self.metadata.get("risk_scoring", {})
        self.low_threshold: float = float(risk_cfg.get("low_threshold", 0.30))
        self.high_threshold: float = float(risk_cfg.get("high_threshold", 0.70))
        self.classification_threshold: float = float(
            self.metadata.get("optimal_threshold", risk_cfg.get("classification_threshold", 0.50))
        )
        self.actions: dict[str, str] = dict(
            risk_cfg.get("actions", {"LOW": "ALLOW", "MEDIUM": "STEP_UP_AUTH", "HIGH": "REVIEW"})
        )

        self.preprocessor = joblib.load(self.bundle_dir / "preprocessor.joblib")
        model_path = self.bundle_dir / self.metadata["model_file"]
        if self.model_type == "pytorch":
            self.model: Any = PyTorchTabularClassifier.load(model_path, device="auto")
        else:
            self.model = joblib.load(model_path)

        bg_path = self.bundle_dir / "shap_background.npy"
        self._background: np.ndarray | None = np.load(bg_path) if bg_path.is_file() else None
        self._explainer: FraudSHAPExplainer | None = None

        logger.info(
            "production_model_loaded",
            model_name=self.model_name,
            model_version=self.model_version,
            model_type=self.model_type,
        )

    def _get_explainer(self) -> FraudSHAPExplainer:
        if self._explainer is None:
            bg = (
                self._background
                if self._background is not None
                else np.zeros((10, len(self.feature_names)), dtype=np.float32)
            )
            self._explainer = FraudSHAPExplainer(
                model=self.model,
                feature_names=self.feature_names,
                background_data=bg,
            )
        return self._explainer

    def _transform_payloads(
        self,
        payloads: list[dict[str, Any]],
        contexts: list[dict[str, Any] | None] | None = None,
    ) -> np.ndarray:
        ctxs = contexts or [None] * len(payloads)
        rows = [
            build_inference_feature_dict(p, c)
            for p, c in zip(payloads, ctxs, strict=True)
        ]
        df = pd.DataFrame(rows)[list(ALL_MODEL_FEATURES)]
        return np.asarray(self.preprocessor.transform(df), dtype=np.float32)

    def _classify_score(self, prob: float) -> tuple[str, str, str]:
        if prob >= self.high_threshold:
            risk_level = "HIGH"
        elif prob >= self.low_threshold:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # Distinguish suspicious risk flags from confirmed fraud (requires analyst verification)
        prediction = "SUSPICIOUS" if prob >= self.classification_threshold else "LEGITIMATE"
        action = self.actions.get(risk_level, "REVIEW" if risk_level == "HIGH" else "ALLOW")
        return risk_level, prediction, action

    def predict_one(
        self,
        payload: dict[str, Any],
        context: dict[str, Any] | None = None,
        return_features: bool = False,
    ) -> dict[str, Any]:
        """Score a single transaction payload."""
        x_mat = self._transform_payloads([payload], [context])
        prob = float(np.clip(self.model.predict_fraud_proba(x_mat)[0], 0.0, 1.0))
        risk_level, prediction, action = self._classify_score(prob)
        result: dict[str, Any] = {
            "transaction_id": str(payload["transaction_id"]),
            "fraud_probability": round(prob, 4),
            "risk_level": risk_level,
            "prediction": prediction,
            "recommended_action": action,
            "model_version": self.model_version,
        }
        if return_features:
            result["_transformed_features"] = x_mat[0]
        return result

    def predict_batch(
        self,
        payloads: list[dict[str, Any]],
        contexts: list[dict[str, Any] | None] | None = None,
    ) -> list[dict[str, Any]]:
        """Score a batch of transactions in one vectorized forward pass."""
        if not payloads:
            return []
        x_mat = self._transform_payloads(payloads, contexts)
        probs = np.clip(self.model.predict_fraud_proba(x_mat), 0.0, 1.0)
        results: list[dict[str, Any]] = []
        for payload, prob_val in zip(payloads, probs.tolist(), strict=True):
            risk_level, prediction, action = self._classify_score(float(prob_val))
            results.append(
                {
                    "transaction_id": str(payload["transaction_id"]),
                    "fraud_probability": round(float(prob_val), 4),
                    "risk_level": risk_level,
                    "prediction": prediction,
                    "recommended_action": action,
                    "model_version": self.model_version,
                }
            )
        return results

    def explain_features(
        self,
        x_row: np.ndarray,
        fraud_probability: float,
        prediction: str,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Compute local SHAP feature attributions for a previously scored transaction."""
        explainer = self._get_explainer()
        return explainer.explain_single(
            x_row=x_row,
            fraud_probability=fraud_probability,
            classification=prediction,
            top_k=top_k,
        )

    def get_model_info(self) -> dict[str, Any]:
        """Expose model metadata for GET /api/v1/fraud/model-info."""
        return {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "model_version": self.model_version,
            "dataset_version": self.metadata.get("dataset_version"),
            "device_trained": self.metadata.get("device_trained"),
            "classification_threshold": self.classification_threshold,
            "risk_thresholds": {
                "low_max": self.low_threshold,
                "high_min": self.high_threshold,
            },
            "num_transformed_features": len(self.feature_names),
            "test_metrics": self.metadata.get("test_metrics", {}),
        }
