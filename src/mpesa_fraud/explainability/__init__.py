"""SHAP Explainable AI package."""

from mpesa_fraud.explainability.shap_explainer import (
    EXPLANATION_DISCLAIMER,
    FraudSHAPExplainer,
)

__all__ = ["EXPLANATION_DISCLAIMER", "FraudSHAPExplainer"]
