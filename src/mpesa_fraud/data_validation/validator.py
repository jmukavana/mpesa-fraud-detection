"""Schema validation, cleaning, deduplication, outlier analysis, and data quality reporting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mpesa_fraud.data_generation.generator import TRANSACTION_COLUMNS
from mpesa_fraud.utils.io import ensure_dir, write_json
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)

VALID_TRANSACTION_TYPES: frozenset[str] = frozenset(
    {
        "Send Money",
        "Buy Goods",
        "PayBill",
        "Withdraw Cash",
        "Deposit",
        "Airtime Purchase",
        "Bank Transfer",
        "Reversal",
    }
)
VALID_STATUSES: frozenset[str] = frozenset({"COMPLETED", "FAILED", "REVERSED"})
VALID_KYC_LEVELS: frozenset[str] = frozenset({"TIER_1", "TIER_2", "TIER_3"})
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset({"scenario_label"})


@dataclass
class ValidationResult:
    """Outputs and summary metrics from the data validation stage."""

    validated_path: Path
    report_path: Path
    report: dict[str, Any]
    is_valid: bool


def validate_and_clean_transactions(
    input_path: Path,
    output_dir: Path,
    report_path: Path,
    max_amount_kes: float = 250_000.0,
) -> ValidationResult:
    """Validate raw transaction Parquet data, clean anomalies, and emit a quality report."""
    ensure_dir(output_dir)
    df = pl.read_parquet(input_path)
    initial_rows = df.height

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Schema checks
    missing_cols = [c for c in TRANSACTION_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    leaked_cols = [c for c in FORBIDDEN_LEAKAGE_COLUMNS if c in df.columns]
    if leaked_cols:
        warnings.append(f"Dropped forbidden ground-truth columns from model input: {leaked_cols}")
        df = df.drop(leaked_cols)

    if errors:
        report = {
            "is_valid": False,
            "initial_rows": initial_rows,
            "validated_rows": 0,
            "errors": errors,
            "warnings": warnings,
        }
        write_json(report, report_path)
        raise ValueError(f"Schema validation failed: {errors}")

    # 2. Missing values audit & deterministic imputation
    null_counts = {col: int(df[col].null_count()) for col in df.columns if df[col].null_count() > 0}
    if null_counts:
        warnings.append(f"Null values detected and imputed/filtered: {null_counts}")

    # Drop rows missing critical identifiers or target
    critical_cols = [
        "transaction_id",
        "sender_customer_id",
        "receiver_customer_id",
        "transaction_timestamp",
        "transaction_amount",
        "is_fraud",
    ]
    df = df.drop_nulls(subset=critical_cols)

    # Impute non-critical nullable fields safely
    df = df.with_columns(
        pl.col("transaction_fee").fill_null(0.0).clip(lower_bound=0.0),
        pl.col("sender_average_transaction_amount").fill_null(
            pl.col("sender_average_transaction_amount").median()
        ),
        pl.col("previous_failed_transactions").fill_null(0).clip(lower_bound=0),
        pl.col("sender_location").fill_null("Nairobi"),
        pl.col("receiver_location").fill_null("Nairobi"),
        pl.col("sender_kyc_level").fill_null("TIER_2"),
        pl.col("receiver_kyc_level").fill_null("TIER_2"),
        pl.col("transaction_channel").fill_null("MPESA_APP"),
        pl.col("transaction_status").fill_null("COMPLETED"),
    )

    # 3. Duplicate detection & removal
    dup_id_count = int(df.height - df["transaction_id"].n_unique())
    if dup_id_count > 0:
        warnings.append(f"Removed {dup_id_count} duplicate transaction_id records.")
        df = df.unique(subset=["transaction_id"], keep="first", maintain_order=True)

    # 4. Domain & range checks
    invalid_amt = int(df.filter((pl.col("transaction_amount") <= 0) | (pl.col("transaction_amount") > max_amount_kes * 2)).height)
    if invalid_amt > 0:
        warnings.append(f"Filtered {invalid_amt} out-of-range transaction amounts.")
        df = df.filter((pl.col("transaction_amount") > 0) & (pl.col("transaction_amount") <= max_amount_kes * 2))

    unknown_types = set(df["transaction_type"].unique().to_list()) - VALID_TRANSACTION_TYPES
    if unknown_types:
        errors.append(f"Unknown transaction types: {sorted(unknown_types)}")

    unknown_statuses = set(df["transaction_status"].unique().to_list()) - VALID_STATUSES
    if unknown_statuses:
        errors.append(f"Unknown transaction statuses: {sorted(unknown_statuses)}")

    # 5. Outlier analysis (IQR + high quantile statistics)
    amounts = df["transaction_amount"].to_numpy()
    q25, q50, q75, q95, q99 = np.percentile(amounts, [25, 50, 75, 95, 99])
    iqr = float(q75 - q25)
    upper_fence = float(q75 + 1.5 * iqr)
    outlier_count = int((amounts > upper_fence).sum())

    # Sort strictly chronologically for downstream causal feature engineering
    df = df.sort("transaction_timestamp")

    validated_path = output_dir / "transactions.parquet"
    df.write_parquet(validated_path, compression="zstd")

    fraud_count = int(df["is_fraud"].sum())
    fraud_rate = fraud_count / max(1, df.height)

    report = {
        "is_valid": len(errors) == 0,
        "initial_rows": initial_rows,
        "validated_rows": df.height,
        "dropped_rows": initial_rows - df.height,
        "duplicate_ids_removed": dup_id_count,
        "null_counts_before_cleaning": null_counts,
        "fraud_count": fraud_count,
        "fraud_rate": round(fraud_rate, 6),
        "amount_distribution_kes": {
            "min": round(float(amounts.min()), 2),
            "q25": round(float(q25), 2),
            "median": round(float(q50), 2),
            "q75": round(float(q75), 2),
            "q95": round(float(q95), 2),
            "q99": round(float(q99), 2),
            "max": round(float(amounts.max()), 2),
            "iqr_upper_fence": round(upper_fence, 2),
            "iqr_outlier_count": outlier_count,
            "iqr_outlier_rate": round(outlier_count / max(1, df.height), 6),
        },
        "time_range_utc": {
            "min": str(df["transaction_timestamp"].min()),
            "max": str(df["transaction_timestamp"].max()),
        },
        "errors": errors,
        "warnings": warnings,
    }
    write_json(report, report_path)

    logger.info(
        "validation_completed",
        initial_rows=initial_rows,
        validated_rows=df.height,
        fraud_rate=round(fraud_rate, 4),
        is_valid=report["is_valid"],
    )

    if errors:
        raise ValueError(f"Domain validation failed: {errors}")

    return ValidationResult(
        validated_path=validated_path,
        report_path=report_path,
        report=report,
        is_valid=True,
    )
