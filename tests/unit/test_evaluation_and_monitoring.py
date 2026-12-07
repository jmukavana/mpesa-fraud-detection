"""Unit tests for imbalanced evaluation metrics, business impact, drift PSI, and promotion gates."""

from __future__ import annotations

import numpy as np
import pytest

from mpesa_fraud.config import PlatformConfig
from mpesa_fraud.evaluation import evaluate_predictions, find_optimal_threshold
from mpesa_fraud.monitoring import (
    compute_psi,
    evaluate_promotion_gates,
    evaluate_retraining_triggers,
)


@pytest.mark.unit
def test_imbalanced_evaluation_and_business_impact() -> None:
    y_true = np.array([0] * 95 + [1] * 5, dtype=np.int32)
    y_prob = np.concatenate([np.linspace(0.01, 0.25, 95), np.array([0.82, 0.91, 0.95, 0.78, 0.15])])
    amounts = np.full(100, 10_000.0)

    thr = find_optimal_threshold(y_true, y_prob, beta=2.0)
    metrics = evaluate_predictions(
        y_true=y_true,
        y_prob=y_prob,
        amounts_kes=amounts,
        threshold=thr,
        k_values=[5, 10],
    )

    assert metrics["pr_auc"] > 0.75
    assert metrics["roc_auc"] > 0.85
    assert metrics["confusion_matrix"]["tp"] >= 4
    assert metrics["precision_at_k"]["p@5"] >= 0.8
    assert metrics["business_impact"]["fraud_losses_prevented_kes"] > 0.0


@pytest.mark.unit
def test_psi_detects_distribution_shift() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=5000)
    same = rng.normal(loc=0.0, scale=1.0, size=5000)
    shifted = rng.normal(loc=2.5, scale=1.5, size=5000)

    assert compute_psi(ref, same) < 0.05
    assert compute_psi(ref, shifted) > 0.50


@pytest.mark.unit
def test_retraining_triggers_and_strict_promotion_gates(platform_config: PlatformConfig) -> None:
    # Trigger on drift
    dec = evaluate_retraining_triggers(
        monitoring_cfg=platform_config.monitoring,
        drift_detected=True,
        new_labeled_samples=0,
    )
    assert dec.should_retrain is True
    assert len(dec.reasons) >= 1

    # Weak candidate MUST be rejected by promotion gates
    weak = {"pr_auc": 0.45, "roc_auc": 0.70, "recall": 0.40, "f2_score": 0.42, "fpr": 0.12}
    gate_fail = evaluate_promotion_gates(
        candidate_metrics=weak,
        monitoring_cfg=platform_config.monitoring,
    )
    assert gate_fail.approved is False
    assert len(gate_fail.failed_checks) >= 4

    # Strong candidate that beats production MUST pass
    prod = {"pr_auc": 0.85, "roc_auc": 0.94, "recall": 0.82, "f2_score": 0.80, "fpr": 0.01}
    strong = {"pr_auc": 0.90, "roc_auc": 0.96, "recall": 0.88, "f2_score": 0.86, "fpr": 0.008}
    gate_pass = evaluate_promotion_gates(
        candidate_metrics=strong,
        monitoring_cfg=platform_config.monitoring,
        production_metrics=prod,
    )
    assert gate_pass.approved is True
    assert gate_pass.failed_checks == []
