"""Global and individual SHAP explainability for fraud predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from mpesa_fraud.models.pytorch_tabular import PyTorchTabularClassifier
from mpesa_fraud.models.tabular_models import SklearnCompatibleFraudModel
from mpesa_fraud.utils.io import ensure_dir, write_json
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)

EXPLANATION_DISCLAIMER = (
    "SHAP values estimate each feature's contribution to the model's risk score for triage. "
    "They are decision-support signals, not proof that a transaction is fraudulent."
)


def _extract_positive_class_shap(values: Any) -> np.ndarray:
    """Normalize SHAP output shapes across TreeExplainer, LinearExplainer, and KernelExplainer."""
    if isinstance(values, list):
        arr = np.asarray(values[-1], dtype=np.float64)
    else:
        arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


class FraudSHAPExplainer:
    """Model-agnostic / Tree-accelerated SHAP explainer for global and single-transaction audits."""

    def __init__(
        self,
        model: Any,
        feature_names: list[str],
        background_data: np.ndarray,
    ) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        bg = np.asarray(background_data, dtype=np.float32)
        if len(bg) > 200:
            rng = np.random.default_rng(42)
            bg = bg[rng.choice(len(bg), size=200, replace=False)]
        self.background = bg
        self.explainer_type: str = "kernel"
        self._explainer = self._build_explainer()

    def _build_explainer(self) -> Any:
        if isinstance(self.model, SklearnCompatibleFraudModel):
            est = self.model.estimator
            if self.model.name in {"xgboost", "lightgbm", "catboost", "random_forest", "decision_tree"}:
                try:
                    self.explainer_type = "tree"
                    return shap.TreeExplainer(est)
                except Exception as exc:
                    logger.warning("tree_explainer_fallback", model=self.model.name, error=str(exc))
            if self.model.name == "logistic_regression":
                self.explainer_type = "linear"
                return shap.LinearExplainer(est, self.background)

        if isinstance(self.model, PyTorchTabularClassifier):
            self.explainer_type = "kernel"
            return shap.KernelExplainer(self.model.predict_fraud_proba, self.background[:50])

        self.explainer_type = "kernel"
        return shap.KernelExplainer(self.model.predict_fraud_proba, self.background[:50])

    def compute_shap_values(self, x: np.ndarray) -> np.ndarray:
        """Compute SHAP values for an array of preprocessed feature rows."""
        x_arr = np.asarray(x, dtype=np.float32)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        if self.explainer_type == "kernel":
            raw = self._explainer.shap_values(x_arr, nsamples=64, silent=True)
        else:
            raw = self._explainer.shap_values(x_arr)
        return _extract_positive_class_shap(raw)

    def explain_single(
        self,
        x_row: np.ndarray,
        fraud_probability: float,
        classification: str,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Return structured per-transaction risk contributors (positive and risk-reducing)."""
        sv = self.compute_shap_values(x_row)[0]
        pairs = list(zip(self.feature_names, sv.tolist(), strict=True))
        ranked_abs = sorted(pairs, key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        positives = sorted([kv for kv in pairs if kv[1] > 0], key=lambda kv: kv[1], reverse=True)[:top_k]
        negatives = sorted([kv for kv in pairs if kv[1] < 0], key=lambda kv: kv[1])[:top_k]

        return {
            "fraud_probability": round(float(fraud_probability), 6),
            "classification": classification,
            "explainer_type": self.explainer_type,
            "top_contributing_features": [
                {"feature": f, "shap_value": round(float(v), 6)} for f, v in ranked_abs
            ],
            "positive_risk_contributors": [
                {"feature": f, "shap_value": round(float(v), 6)} for f, v in positives
            ],
            "risk_reducing_factors": [
                {"feature": f, "shap_value": round(float(v), 6)} for f, v in negatives
            ],
            "disclaimer": EXPLANATION_DISCLAIMER,
        }

    def generate_global_report(
        self,
        x_sample: np.ndarray,
        output_dir: Path,
        max_samples: int = 500,
    ) -> dict[str, Any]:
        """Compute global mean |SHAP| feature importance and save visualization + JSON."""
        ensure_dir(output_dir)
        x_arr = np.asarray(x_sample, dtype=np.float32)
        if len(x_arr) > max_samples:
            rng = np.random.default_rng(42)
            x_arr = x_arr[rng.choice(len(x_arr), size=max_samples, replace=False)]

        sv = self.compute_shap_values(x_arr)
        mean_abs = np.mean(np.abs(sv), axis=0)
        ranked = sorted(
            zip(self.feature_names, mean_abs.tolist(), strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_20 = ranked[:20]

        fig, ax = plt.subplots(figsize=(10, 7))
        names = [f for f, _ in reversed(top_20)]
        vals = [v for _, v in reversed(top_20)]
        ax.barh(names, vals, color="#d62728")
        ax.set_xlabel("Mean |SHAP value| (impact on fraud risk score)")
        ax.set_title("Global Top-20 Fraud Risk Drivers (SHAP)")
        fig.tight_layout()
        plot_path = output_dir / "shap_global_importance.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

        report = {
            "explainer_type": self.explainer_type,
            "samples_analyzed": int(len(x_arr)),
            "top_features": [{"feature": f, "mean_abs_shap": round(float(v), 6)} for f, v in top_20],
            "plot_path": str(plot_path),
            "disclaimer": EXPLANATION_DISCLAIMER,
        }
        write_json(report, output_dir / "shap_global_importance.json")
        return report
