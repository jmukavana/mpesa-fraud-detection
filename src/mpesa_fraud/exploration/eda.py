"""Comprehensive Exploratory Data Analysis module (Matplotlib, Plotly, Markdown report)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import polars as pl
import seaborn as sns

from mpesa_fraud.utils.io import ensure_dir, write_json
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class EDAResult:
    """Paths to generated EDA visualizations and summary reports."""

    report_md_path: Path
    summary_json_path: Path
    figures_dir: Path
    interactive_dir: Path
    generated_files: list[Path]


def run_eda(
    features_path: Path,
    output_dir: Path,
    scenario_labels_path: Path | None = None,
    sample_for_plots: int = 100_000,
) -> EDAResult:
    """Generate static (Matplotlib) and interactive (Plotly) EDA charts and a Markdown report."""
    ensure_dir(output_dir)
    figures_dir = ensure_dir(output_dir / "figures")
    interactive_dir = ensure_dir(output_dir / "interactive")

    df = pl.read_parquet(features_path)
    total_rows = df.height
    fraud_rows = int(df["is_fraud"].sum())
    legit_rows = total_rows - fraud_rows
    fraud_rate = fraud_rows / max(1, total_rows)
    imbalance_ratio = legit_rows / max(1, fraud_rows)

    # Aggregations on full dataset via Polars
    by_type = (
        df.group_by("transaction_type")
        .agg(
            pl.len().alias("count"),
            pl.col("is_fraud").sum().alias("fraud_count"),
            pl.col("is_fraud").mean().alias("fraud_rate"),
            pl.col("transaction_amount").mean().alias("mean_amount_kes"),
        )
        .sort("fraud_rate", descending=True)
        .to_pandas()
    )

    by_location = (
        df.group_by("sender_location")
        .agg(
            pl.len().alias("count"),
            pl.col("is_fraud").sum().alias("fraud_count"),
            pl.col("is_fraud").mean().alias("fraud_rate"),
        )
        .sort("fraud_rate", descending=True)
        .to_pandas()
    )

    df_hour = df.with_columns(
        df["transaction_timestamp"].dt.offset_by("3h").dt.hour().alias("hour_eat")
    )
    by_hour = (
        df_hour.group_by("hour_eat")
        .agg(
            pl.len().alias("count"),
            pl.col("is_fraud").mean().alias("fraud_rate"),
        )
        .sort("hour_eat")
        .to_pandas()
    )

    by_device = (
        df.group_by("is_new_device")
        .agg(
            pl.len().alias("count"),
            pl.col("is_fraud").mean().alias("fraud_rate"),
        )
        .sort("is_new_device")
        .to_pandas()
    )

    # Sample for distribution / scatter / correlation plots
    if df.height > sample_for_plots:
        plot_pd = df.sample(n=sample_for_plots, seed=42).to_pandas()
    else:
        plot_pd = df.to_pandas()

    plot_pd["label"] = np.where(plot_pd["is_fraud"] == 1, "Fraud", "Legitimate")

    generated: list[Path] = []
    sns.set_theme(style="whitegrid")

    # 1. Class imbalance & transaction amount distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(["Legitimate", "Fraud"], [legit_rows, fraud_rows], color=["#2b7bba", "#d62728"])
    axes[0].set_title(f"Class Imbalance (Fraud Rate: {fraud_rate:.2%}, Ratio 1:{imbalance_ratio:.1f})")
    axes[0].set_ylabel("Transactions")
    axes[0].set_yscale("log")

    sns.histplot(
        data=plot_pd,
        x="log_transaction_amount",
        hue="label",
        stat="density",
        common_norm=False,
        bins=40,
        ax=axes[1],
        palette={"Legitimate": "#2b7bba", "Fraud": "#d62728"},
    )
    axes[1].set_title("Log(1 + Amount KES) Distribution: Legitimate vs Fraud")
    axes[1].set_xlabel("log1p(Transaction Amount KES)")
    fig.tight_layout()
    p1 = figures_dir / "01_class_and_amount_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(p1)

    # 2. Fraud rate by transaction type & device change
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=by_type, y="transaction_type", x="fraud_rate", ax=axes[0], color="#d62728")
    axes[0].set_title("Fraud Rate by M-Pesa Transaction Type")
    axes[0].set_xlabel("Fraud Rate")

    dev_labels = ["Existing Device" if v == 0 else "New Device" for v in by_device["is_new_device"]]
    axes[1].bar(dev_labels, by_device["fraud_rate"], color=["#2b7bba", "#ff7f0e"])
    axes[1].set_title("Fraud Rate by Device Change Indicator")
    axes[1].set_ylabel("Fraud Rate")
    fig.tight_layout()
    p2 = figures_dir / "02_fraud_by_type_and_device.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(p2)

    # 3. Fraud by Kenyan location & time of day (EAT)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    top_locs = by_location.head(15)
    sns.barplot(data=top_locs, y="sender_location", x="fraud_rate", ax=axes[0], color="#1f77b4")
    axes[0].set_title("Fraud Rate by Sender Location (Top 15 Kenyan Towns)")
    axes[0].set_xlabel("Fraud Rate")

    axes[1].plot(by_hour["hour_eat"], by_hour["fraud_rate"], marker="o", color="#d62728", linewidth=2)
    axes[1].set_title("Fraud Rate by Hour of Day (EAT, UTC+3)")
    axes[1].set_xlabel("Hour of Day (0-23)")
    axes[1].set_ylabel("Fraud Rate")
    axes[1].set_xticks(range(0, 24, 2))
    fig.tight_layout()
    p3 = figures_dir / "03_fraud_by_location_and_hour.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    generated.append(p3)

    # 4. Account age & transaction velocity analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    age_bins = pd.cut(
        plot_pd["sender_account_age_days"],
        bins=[0, 30, 90, 180, 365, 730, 4000],
        labels=["0-30d", "31-90d", "91-180d", "181-365d", "1-2y", "2y+"],
    )
    age_stats = plot_pd.groupby(age_bins, observed=False)["is_fraud"].mean().reset_index()
    sns.barplot(data=age_stats, x="sender_account_age_days", y="is_fraud", ax=axes[0], color="#2ca02c")
    axes[0].set_title("Fraud Rate by Sender Account Age")
    axes[0].set_xlabel("Account Age Band")
    axes[0].set_ylabel("Fraud Rate")

    vel_bins = pd.cut(
        plot_pd["txns_last_30m"],
        bins=[-1, 0, 1, 3, 6, 1000],
        labels=["0", "1", "2-3", "4-6", "7+"],
    )
    vel_stats = plot_pd.groupby(vel_bins, observed=False)["is_fraud"].mean().reset_index()
    sns.barplot(data=vel_stats, x="txns_last_30m", y="is_fraud", ax=axes[1], color="#9467bd")
    axes[1].set_title("Fraud Rate by 30-Minute Transaction Velocity")
    axes[1].set_xlabel("Prior Transactions in Last 30 Minutes")
    axes[1].set_ylabel("Fraud Rate")
    fig.tight_layout()
    p4 = figures_dir / "04_account_age_and_velocity.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    generated.append(p4)

    # 5. Correlation heatmap of core fraud indicators
    corr_cols = [
        "transaction_amount",
        "amount_to_avg_ratio",
        "amount_zscore",
        "txns_last_5m",
        "txns_last_30m",
        "amount_last_1h",
        "geo_distance_from_prev_km",
        "implied_travel_speed_kmh",
        "is_new_device",
        "is_new_recipient",
        "is_new_location",
        "previous_failed_transactions",
        "is_circular_pair_prior",
        "receiver_reversal_rate_prior",
        "is_fraud",
    ]
    available_corr = [c for c in corr_cols if c in plot_pd.columns]
    corr_mat = plot_pd[available_corr].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Matrix (with Fraud Target)")
    fig.tight_layout()
    p5 = figures_dir / "05_correlation_heatmap.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    generated.append(p5)

    # Interactive Plotly charts
    fig_type_px = px.bar(
        by_type,
        x="transaction_type",
        y="fraud_rate",
        color="mean_amount_kes",
        hover_data=["count", "fraud_count"],
        title="Interactive Fraud Rate by M-Pesa Transaction Type",
    )
    h1 = interactive_dir / "fraud_by_transaction_type.html"
    fig_type_px.write_html(h1, include_plotlyjs="cdn")
    generated.append(h1)

    fig_loc_px = px.bar(
        by_location,
        x="sender_location",
        y="fraud_rate",
        hover_data=["count", "fraud_count"],
        title="Interactive Fraud Rate by Kenyan Town / County",
    )
    h2 = interactive_dir / "fraud_by_location.html"
    fig_loc_px.write_html(h2, include_plotlyjs="cdn")
    generated.append(h2)

    fig_hr_px = px.line(
        by_hour,
        x="hour_eat",
        y="fraud_rate",
        markers=True,
        title="Interactive Fraud Rate by Hour of Day (EAT)",
    )
    h3 = interactive_dir / "fraud_by_hour.html"
    fig_hr_px.write_html(h3, include_plotlyjs="cdn")
    generated.append(h3)

    # Optional scenario breakdown (for offline analysis only — never used as model input)
    scenario_summary: dict[str, int] = {}
    if scenario_labels_path is not None and scenario_labels_path.is_file():
        sc_df = pl.read_parquet(scenario_labels_path)
        for row in sc_df.group_by("scenario_label").len().sort("len", descending=True).to_dicts():
            scenario_summary[str(row["scenario_label"])] = int(row["len"])

    top_corr_with_fraud = (
        corr_mat["is_fraud"]
        .drop(labels=["is_fraud"], errors="ignore")
        .abs()
        .sort_values(ascending=False)
        .head(8)
        .to_dict()
    )

    summary: dict[str, Any] = {
        "total_transactions": total_rows,
        "legitimate_transactions": legit_rows,
        "fraud_transactions": fraud_rows,
        "fraud_rate": round(fraud_rate, 6),
        "imbalance_ratio": round(imbalance_ratio, 2),
        "top_correlated_features_abs": {k: round(float(v), 4) for k, v in top_corr_with_fraud.items()},
        "fraud_rate_by_type": by_type.to_dict(orient="records"),
        "scenario_breakdown": scenario_summary,
    }
    summary_json_path = output_dir / "eda_summary.json"
    write_json(summary, summary_json_path)

    # Comprehensive Markdown EDA report
    lines = [
        "# M-Pesa Fraud Detection — Exploratory Data Analysis Report",
        "",
        "## 1. Dataset Overview & Class Imbalance",
        f"- **Total transactions:** {total_rows:,}",
        f"- **Legitimate transactions:** {legit_rows:,} ({1 - fraud_rate:.2%})",
        f"- **Fraudulent transactions:** {fraud_rows:,} ({fraud_rate:.2%})",
        f"- **Class imbalance ratio:** 1 : {imbalance_ratio:.1f}",
        "",
        "## 2. Fraud Rate by M-Pesa Transaction Type",
        "| Transaction Type | Total Txns | Fraud Txns | Fraud Rate | Mean Amount (KES) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in by_type.itertuples(index=False):
        lines.append(
            f"| {row.transaction_type} | {int(row.count):,} | {int(row.fraud_count):,} "
            f"| {row.fraud_rate:.2%} | {row.mean_amount_kes:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Top Features Correlated with Fraud (|r|)",
            "| Feature | Absolute Correlation with `is_fraud` |",
            "|---|---:|",
        ]
    )
    for feat, val in top_corr_with_fraud.items():
        lines.append(f"| `{feat}` | {val:.4f} |")

    if scenario_summary:
        lines.extend(
            [
                "",
                "## 4. Simulation Scenario Breakdown (Offline Evaluation Only)",
                "| Scenario | Count |",
                "|---|---:|",
            ]
        )
        for sc_name, sc_cnt in scenario_summary.items():
            lines.append(f"| `{sc_name}` | {sc_cnt:,} |")

    lines.extend(
        [
            "",
            "## 5. Generated Visualizations",
            "- `figures/01_class_and_amount_distribution.png`",
            "- `figures/02_fraud_by_type_and_device.png`",
            "- `figures/03_fraud_by_location_and_hour.png`",
            "- `figures/04_account_age_and_velocity.png`",
            "- `figures/05_correlation_heatmap.png`",
            "- `interactive/fraud_by_transaction_type.html`",
            "- `interactive/fraud_by_location.html`",
            "- `interactive/fraud_by_hour.html`",
            "",
        ]
    )

    report_md_path = output_dir / "eda_report.md"
    report_md_path.write_text("\n".join(lines), encoding="utf-8")

    logger.info("eda_completed", report=str(report_md_path), charts=len(generated))
    return EDAResult(
        report_md_path=report_md_path,
        summary_json_path=summary_json_path,
        figures_dir=figures_dir,
        interactive_dir=interactive_dir,
        generated_files=generated,
    )
