"""Data drift, prediction drift, and data quality monitoring using Evidently + PSI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report

from mpesa_fraud.config.schemas import DriftConfig
from mpesa_fraud.utils.io import ensure_dir, write_json
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)

MONITORED_NUMERIC_FEATURES: tuple[str, ...] = (
    "transaction_amount",
    "amount_to_avg_ratio",
    "amount_zscore",
    "txns_last_5m",
    "txns_last_30m",
    "txns_last_24h",
    "amount_last_1h",
    "geo_distance_from_prev_km",
    "is_new_device",
    "is_new_recipient",
    "previous_failed_transactions",
    "sender_account_age_days",
)


@dataclass
class DriftMonitorResult:
    """Structured outputs from an Evidently + PSI drift check."""

    dataset_drift_detected: bool
    drifted_feature_share: float
    prediction_psi: float
    feature_psi: dict[str, float]
    html_report_path: Path
    json_summary_path: Path
    summary: dict[str, Any]


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current numeric arrays."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_hist / max(1, ref_hist.sum()), eps, 1.0)
    cur_pct = np.clip(cur_hist / max(1, cur_hist.sum()), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def run_drift_monitoring(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    drift_cfg: DriftConfig,
    output_dir: Path,
    reference_probs: np.ndarray | None = None,
    current_probs: np.ndarray | None = None,
) -> DriftMonitorResult:
    """Generate Evidently HTML drift/quality report and compute deterministic PSI alerts."""
    ensure_dir(output_dir)

    cols = [c for c in MONITORED_NUMERIC_FEATURES if c in reference_df.columns and c in current_df.columns]
    ref_sub = reference_df[cols].copy()
    cur_sub = current_df[cols].copy()

    if len(ref_sub) > drift_cfg.reference_window_size:
        ref_sub = ref_sub.sample(n=drift_cfg.reference_window_size, random_state=42)
    if len(cur_sub) > drift_cfg.current_window_size:
        cur_sub = cur_sub.sample(n=drift_cfg.current_window_size, random_state=42)

    if reference_probs is not None and current_probs is not None:
        ref_n = min(len(ref_sub), len(reference_probs))
        cur_n = min(len(cur_sub), len(current_probs))
        ref_sub = ref_sub.iloc[:ref_n].copy()
        cur_sub = cur_sub.iloc[:cur_n].copy()
        ref_sub["fraud_probability"] = np.asarray(reference_probs[:ref_n], dtype=np.float64)
        cur_sub["fraud_probability"] = np.asarray(current_probs[:cur_n], dtype=np.float64)

    # Compute PSI per monitored feature
    feature_psi: dict[str, float] = {}
    for c in cols:
        feature_psi[c] = round(compute_psi(ref_sub[c].to_numpy(), cur_sub[c].to_numpy()), 6)

    pred_psi = (
        round(compute_psi(reference_probs, current_probs), 6)
        if (reference_probs is not None and current_probs is not None)
        else 0.0
    )

    # Evidently Report (Data Drift + Data Quality)
    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    report.run(reference_data=ref_sub, current_data=cur_sub)

    html_path = output_dir / "evidently_drift_report.html"
    report.save_html(str(html_path))

    ev_dict = report.as_dict()
    drifted_share = 0.0
    ev_dataset_drift = False
    for metric_entry in ev_dict.get("metrics", []):
        res = metric_entry.get("result", {})
        if "share_of_drifted_columns" in res:
            drifted_share = float(res["share_of_drifted_columns"])
            ev_dataset_drift = bool(res.get("dataset_drift", False))
            break

    psi_drifted_features = [f for f, v in feature_psi.items() if v >= drift_cfg.psi_threshold]
    psi_share = len(psi_drifted_features) / max(1, len(feature_psi))

    effective_drift_share = max(drifted_share, psi_share)
    drift_alert = bool(
        ev_dataset_drift
        or effective_drift_share >= drift_cfg.drifted_feature_share_threshold
        or pred_psi >= drift_cfg.prediction_drift_threshold
    )

    summary = {
        "dataset_drift_detected": drift_alert,
        "evidently_dataset_drift": ev_dataset_drift,
        "evidently_drifted_feature_share": round(drifted_share, 4),
        "psi_drifted_feature_share": round(psi_share, 4),
        "psi_drifted_features": psi_drifted_features,
        "prediction_psi": pred_psi,
        "feature_psi": feature_psi,
        "reference_rows": int(len(ref_sub)),
        "current_rows": int(len(cur_sub)),
        "thresholds": {
            "psi_threshold": drift_cfg.psi_threshold,
            "drifted_feature_share_threshold": drift_cfg.drifted_feature_share_threshold,
            "prediction_drift_threshold": drift_cfg.prediction_drift_threshold,
        },
        "html_report_path": str(html_path),
    }

    json_path = output_dir / "drift_summary.json"
    write_json(summary, json_path)

    logger.info(
        "drift_monitoring_completed",
        drift_detected=drift_alert,
        drifted_share=round(effective_drift_share, 4),
        prediction_psi=pred_psi,
    )

    return DriftMonitorResult(
        dataset_drift_detected=drift_alert,
        drifted_feature_share=effective_drift_share,
        prediction_psi=pred_psi,
        feature_psi=feature_psi,
        html_report_path=html_path,
        json_summary_path=json_path,
        summary=summary,
    )


def run_drift_check_from_parquet(
    reference_path: Path,
    current_path: Path,
    drift_cfg: DriftConfig,
    output_dir: Path,
    reference_probs: np.ndarray | None = None,
    current_probs: np.ndarray | None = None,
) -> DriftMonitorResult:
    """Convenience wrapper loading reference/current Parquet datasets into Pandas for drift checks."""
    ref_df = pl.read_parquet(reference_path).to_pandas()
    cur_df = pl.read_parquet(current_path).to_pandas()
    return run_drift_monitoring(
        reference_df=ref_df,
        current_df=cur_df,
        drift_cfg=drift_cfg,
        output_dir=output_dir,
        reference_probs=reference_probs,
        current_probs=current_probs,
    )
