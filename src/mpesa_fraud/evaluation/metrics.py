"""Imbalanced fraud model evaluation, thresholding, KES business impact, and comparison reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from mpesa_fraud.config.schemas import BusinessImpactConfig
from mpesa_fraud.utils.io import ensure_dir, write_json


def precision_recall_at_k(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k_values: list[int],
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute Precision@K and Recall@K across top-K highest-risk predictions."""
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    total_pos = max(1, int(np.sum(y_true == 1)))
    p_at_k: dict[str, float] = {}
    r_at_k: dict[str, float] = {}
    n = len(y_true)
    for k in k_values:
        eff_k = min(k, n)
        if eff_k <= 0:
            continue
        hits = int(np.sum(y_sorted[:eff_k] == 1))
        p_at_k[f"p@{k}"] = round(hits / eff_k, 6)
        r_at_k[f"r@{k}"] = round(hits / total_pos, 6)
    return p_at_k, r_at_k


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 2.0,
) -> float:
    """Find the probability threshold maximizing F-beta (default F2) on validation data."""
    best_thr = 0.50
    best_score = -1.0
    for thr in np.linspace(0.05, 0.95, 91):
        preds = (y_prob >= thr).astype(np.int32)
        score = float(fbeta_score(y_true, preds, beta=beta, zero_division=0))
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return round(best_thr, 4)


def evaluate_predictions(
    *,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts_kes: np.ndarray,
    threshold: float = 0.50,
    k_values: list[int] | None = None,
    business_cfg: BusinessImpactConfig | None = None,
) -> dict[str, Any]:
    """Compute complete imbalanced classification metrics and KES financial impact."""
    bcfg = business_cfg or BusinessImpactConfig()
    ks = k_values or [100, 500, 1000]

    y_true_i = np.asarray(y_true, dtype=np.int32)
    y_prob_f = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob_f >= threshold).astype(np.int32)
    amts = np.asarray(amounts_kes, dtype=np.float64)

    tn, fp, fn, tp = confusion_matrix(y_true_i, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(1, fp + tn))
    fnr = float(fn / max(1, fn + tp))

    has_both_classes = len(np.unique(y_true_i)) > 1
    roc_auc = float(roc_auc_score(y_true_i, y_prob_f)) if has_both_classes else 0.0
    pr_auc = float(average_precision_score(y_true_i, y_prob_f)) if has_both_classes else 0.0

    prec = float(precision_score(y_true_i, y_pred, zero_division=0))
    rec = float(recall_score(y_true_i, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_i, y_pred, zero_division=0))
    f2 = float(fbeta_score(y_true_i, y_pred, beta=2.0, zero_division=0))

    p_at_k, r_at_k = precision_recall_at_k(y_true_i, y_prob_f, ks)

    # Financial impact in KES
    tp_mask = (y_true_i == 1) & (y_pred == 1)
    fn_mask = (y_true_i == 1) & (y_pred == 0)
    unrecovered_factor = 1.0 - bcfg.fraud_recovery_rate

    fraud_prevented_kes = float(np.sum(amts[tp_mask]) * unrecovered_factor)
    fraud_missed_kes = float(np.sum(amts[fn_mask]) * unrecovered_factor)
    fp_friction_kes = float(fp * bcfg.false_positive_cost_kes)
    investigation_kes = float((tp + fp) * bcfg.investigation_cost_kes)
    net_business_value_kes = fraud_prevented_kes - fraud_missed_kes - fp_friction_kes - investigation_kes

    return {
        "threshold": round(float(threshold), 4),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "f2_score": round(f2, 6),
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "precision_at_k": p_at_k,
        "recall_at_k": r_at_k,
        "business_impact": {
            "fraud_losses_prevented_kes": round(fraud_prevented_kes, 2),
            "fraud_losses_missed_kes": round(fraud_missed_kes, 2),
            "false_positive_friction_cost_kes": round(fp_friction_kes, 2),
            "investigation_cost_kes": round(investigation_kes, 2),
            "legitimate_transactions_blocked": int(fp),
            "net_business_value_kes": round(net_business_value_kes, 2),
        },
    }


def evaluate_by_scenario(
    meta_df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
    scenario_labels_path: Path | None,
) -> dict[str, dict[str, Any]]:
    """Measure detection rate across fraud scenarios and false-alarm rate on benign anomalies."""
    if scenario_labels_path is None or not scenario_labels_path.is_file():
        return {}
    if "transaction_id" not in meta_df.columns:
        return {}

    labels = pl.read_parquet(scenario_labels_path).to_pandas()
    merged = meta_df[["transaction_id"]].copy()
    merged["y_prob"] = y_prob
    merged["y_pred"] = (y_prob >= threshold).astype(np.int32)
    merged = merged.merge(labels, on="transaction_id", how="left")
    merged["scenario_label"] = merged["scenario_label"].fillna("unknown")

    breakdown: dict[str, dict[str, Any]] = {}
    for scenario, grp in merged.groupby("scenario_label"):
        cnt = int(len(grp))
        flagged = int(grp["y_pred"].sum())
        breakdown[str(scenario)] = {
            "count": cnt,
            "flagged": flagged,
            "flag_rate": round(flagged / max(1, cnt), 4),
            "mean_probability": round(float(grp["y_prob"].mean()), 4),
        }
    return breakdown


def select_best_candidate(
    results: dict[str, dict[str, Any]],
    primary_metric: str = "pr_auc",
) -> str:
    """Choose the best model candidate objectively based on configured metric / business value."""
    if not results:
        raise ValueError("Cannot select best candidate from empty evaluation results.")

    def score_fn(name: str) -> tuple[float, float]:
        m = results[name]["test_metrics"]
        if primary_metric == "net_business_value_kes":
            return (float(m["business_impact"]["net_business_value_kes"]), float(m["pr_auc"]))
        return (float(m.get(primary_metric, m["pr_auc"])), float(m["f2_score"]))

    return max(results.keys(), key=score_fn)


def write_model_comparison_report(
    results: dict[str, dict[str, Any]],
    best_model_name: str,
    primary_metric: str,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Generate JSON and Markdown model comparison reports."""
    ensure_dir(output_dir)
    json_path = output_dir / "model_comparison.json"
    write_json(
        {
            "primary_metric": primary_metric,
            "best_model": best_model_name,
            "models": results,
        },
        json_path,
    )

    ranked = sorted(
        results.items(),
        key=lambda kv: float(kv[1]["test_metrics"].get("pr_auc", 0.0)),
        reverse=True,
    )

    lines = [
        "# M-Pesa Fraud Detection — Model Comparison & Evaluation Report",
        "",
        f"- **Selection Objective:** `{primary_metric}`",
        f"- **Selected Champion Candidate:** `{best_model_name}`",
        "",
        "> **Caution:** Metrics below are measured on time-split synthetic M-Pesa data. Strong synthetic metrics do not guarantee production readiness without shadow-mode calibration on live traffic.",
        "",
        "## Test Set Performance Comparison",
        "| Model | Device | PR-AUC | ROC-AUC | F2 | F1 | Precision | Recall | FPR | Net Value (KES) | Train (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name, info in ranked:
        tm = info["test_metrics"]
        bi = tm["business_impact"]
        marker = " **(best)**" if name == best_model_name else ""
        lines.append(
            f"| `{name}`{marker} | {info['device_used']} | {tm['pr_auc']:.4f} | {tm['roc_auc']:.4f} "
            f"| {tm['f2_score']:.4f} | {tm['f1_score']:.4f} | {tm['precision']:.4f} | {tm['recall']:.4f} "
            f"| {tm['fpr']:.4f} | {bi['net_business_value_kes']:,.0f} | {info['train_duration_sec']:.1f} |"
        )

    champ_scen = results[best_model_name].get("scenario_breakdown", {})
    if champ_scen:
        lines.extend(
            [
                "",
                f"## Champion (`{best_model_name}`) Per-Scenario Detection & Benign False-Alarm Breakdown",
                "| Scenario | Count | Flagged | Flag Rate | Mean Risk Prob |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for sc, stats in sorted(champ_scen.items()):
            lines.append(
                f"| `{sc}` | {stats['count']:,} | {stats['flagged']:,} | {stats['flag_rate']:.2%} | {stats['mean_probability']:.4f} |"
            )

    md_path = output_dir / "model_comparison.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
