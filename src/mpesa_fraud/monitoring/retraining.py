"""Automated retraining trigger evaluation and strict model promotion gates."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mpesa_fraud.config.schemas import MonitoringConfig, PlatformConfig
from mpesa_fraud.utils.io import ensure_dir, read_json, write_json
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RetrainingDecision:
    """Structured decision explaining whether retraining should trigger and why."""

    should_retrain: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class PromotionGateResult:
    """Validation gate evaluation result controlling whether a candidate can enter production."""

    approved: bool
    passed_checks: list[str] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)


def evaluate_retraining_triggers(
    *,
    monitoring_cfg: MonitoringConfig,
    drift_detected: bool,
    new_labeled_samples: int = 0,
    days_since_last_train: int = 0,
    live_metrics: dict[str, float] | None = None,
) -> RetrainingDecision:
    """Evaluate all configured MLOps triggers for automated retraining."""
    r_cfg = monitoring_cfg.retraining
    gates = monitoring_cfg.performance_gates
    reasons: list[str] = []

    if r_cfg.trigger_on_data_drift and drift_detected:
        reasons.append("Significant feature or prediction drift detected.")

    if new_labeled_samples >= r_cfg.min_new_labeled_samples:
        reasons.append(
            f"New labeled samples ({new_labeled_samples:,}) reached threshold "
            f"({r_cfg.min_new_labeled_samples:,})."
        )

    if days_since_last_train >= r_cfg.max_days_since_last_train:
        reasons.append(
            f"Model age ({days_since_last_train} days) exceeded maximum cadence "
            f"({r_cfg.max_days_since_last_train} days)."
        )

    if r_cfg.trigger_on_performance_degradation and live_metrics:
        if live_metrics.get("pr_auc", 1.0) < gates.min_pr_auc:
            reasons.append(
                f"Live PR-AUC ({live_metrics['pr_auc']:.4f}) fell below gate ({gates.min_pr_auc:.4f})."
            )
        if live_metrics.get("recall", 1.0) < gates.min_recall:
            reasons.append(
                f"Live Recall ({live_metrics['recall']:.4f}) fell below gate ({gates.min_recall:.4f})."
            )
        if live_metrics.get("fpr", 0.0) > gates.max_fpr:
            reasons.append(
                f"Live FPR ({live_metrics['fpr']:.4f}) exceeded gate ({gates.max_fpr:.4f})."
            )

    decision = RetrainingDecision(should_retrain=len(reasons) > 0, reasons=reasons)
    logger.info(
        "retraining_trigger_evaluated",
        should_retrain=decision.should_retrain,
        reasons=decision.reasons,
    )
    return decision


def evaluate_promotion_gates(
    *,
    candidate_metrics: dict[str, Any],
    monitoring_cfg: MonitoringConfig,
    production_metrics: dict[str, Any] | None = None,
) -> PromotionGateResult:
    """Strictly verify candidate metrics before allowing promotion to production."""
    gates = monitoring_cfg.performance_gates
    passed: list[str] = []
    failed: list[str] = []

    checks = [
        ("pr_auc", float(candidate_metrics.get("pr_auc", 0.0)), ">=", gates.min_pr_auc),
        ("roc_auc", float(candidate_metrics.get("roc_auc", 0.0)), ">=", gates.min_roc_auc),
        ("recall", float(candidate_metrics.get("recall", 0.0)), ">=", gates.min_recall),
        ("f2_score", float(candidate_metrics.get("f2_score", 0.0)), ">=", gates.min_f2),
        ("fpr", float(candidate_metrics.get("fpr", 1.0)), "<=", gates.max_fpr),
    ]

    for metric_name, val, op, threshold in checks:
        ok = (val >= threshold) if op == ">=" else (val <= threshold)
        msg = f"{metric_name}={val:.4f} {op} {threshold:.4f}"
        if ok:
            passed.append(msg)
        else:
            failed.append(msg)

    if gates.require_improvement_over_production and production_metrics is not None:
        cand_pr = float(candidate_metrics.get("pr_auc", 0.0))
        prod_pr = float(production_metrics.get("pr_auc", 0.0))
        delta = cand_pr - prod_pr
        if delta >= gates.min_pr_auc_delta:
            passed.append(f"pr_auc_delta={delta:+.4f} >= {gates.min_pr_auc_delta:+.4f}")
        else:
            failed.append(
                f"pr_auc_delta={delta:+.4f} < required +{gates.min_pr_auc_delta:.4f} over production ({prod_pr:.4f})"
            )

    result = PromotionGateResult(
        approved=len(failed) == 0,
        passed_checks=passed,
        failed_checks=failed,
    )
    logger.info(
        "promotion_gates_evaluated",
        approved=result.approved,
        passed=passed,
        failed=failed,
    )
    return result


def run_gated_retraining_check(
    config: PlatformConfig,
    *,
    drift_detected: bool,
    new_labeled_samples: int = 0,
    days_since_last_train: int = 0,
    live_metrics: dict[str, float] | None = None,
    candidate_metrics: dict[str, Any] | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate triggers and promotion gates against the active production model metadata."""
    decision = evaluate_retraining_triggers(
        monitoring_cfg=config.monitoring,
        drift_detected=drift_detected,
        new_labeled_samples=new_labeled_samples,
        days_since_last_train=days_since_last_train,
        live_metrics=live_metrics,
    )

    prod_meta_path = (
        config.project_root / config.training.artifacts.models_dir / "production" / "metadata.json"
    )
    prod_metrics = (
        read_json(prod_meta_path).get("test_metrics") if prod_meta_path.is_file() else None
    )

    gate_eval: PromotionGateResult | None = None
    if candidate_metrics is not None:
        gate_eval = evaluate_promotion_gates(
            candidate_metrics=candidate_metrics,
            monitoring_cfg=config.monitoring,
            production_metrics=prod_metrics,
        )

    payload = {
        "should_retrain": decision.should_retrain,
        "trigger_reasons": decision.reasons,
        "promotion_evaluated": gate_eval is not None,
        "promotion_approved": gate_eval.approved if gate_eval is not None else False,
        "passed_gates": gate_eval.passed_checks if gate_eval is not None else [],
        "failed_gates": gate_eval.failed_checks if gate_eval is not None else [],
    }
    if report_path is not None:
        ensure_dir(report_path.parent)
        write_json(payload, report_path)
    return payload
