"""Unit tests for synthetic Kenyan M-Pesa transaction generation and fraud scenarios."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from mpesa_fraud.config import PlatformConfig
from mpesa_fraud.data_generation import (
    FRAUD_SCENARIO_NAMES,
    TRANSACTION_COLUMNS,
    MpesaTransactionGenerator,
)


@pytest.mark.unit
def test_synthetic_generation_schema_distribution_and_scenarios(
    platform_config: PlatformConfig,
    tmp_path: Path,
) -> None:
    gen = MpesaTransactionGenerator(platform_config.data, output_dir=tmp_path)
    res = gen.generate(num_transactions=5_000, seed=42, chunk_size=2_500)

    df = pl.read_parquet(res.transactions_path)
    sc = pl.read_parquet(res.scenario_labels_path)

    # All 30 required transaction columns present and scenario_label NOT leaked into transactions
    assert tuple(df.columns) == TRANSACTION_COLUMNS
    assert "scenario_label" not in df.columns
    assert df.height == 5_000
    assert sc.height == 5_000

    # Target fraud rate within 1% - 3%
    assert 0.01 <= res.fraud_rate <= 0.03

    # Kenyan phone format checks (+254 or 07/01)
    sample_phones = df["sender_phone"].head(100).to_list()
    assert all(p.startswith(("+254", "07", "01")) for p in sample_phones)

    # All 8 fraud scenarios AND benign anomalies are represented in ground truth labels
    present_scenarios = set(sc["scenario_label"].unique().to_list())
    for expected_fraud in FRAUD_SCENARIO_NAMES:
        assert expected_fraud in present_scenarios, f"Missing scenario: {expected_fraud}"
    assert any(s.startswith("benign_") for s in present_scenarios)

    # Benign anomalies must have is_fraud == 0
    benign_rows = sc.filter(pl.col("scenario_label").str.starts_with("benign_"))
    assert int(benign_rows["is_fraud"].sum()) == 0


@pytest.mark.unit
def test_synthetic_generation_reproducibility(
    platform_config: PlatformConfig,
    tmp_path: Path,
) -> None:
    gen1 = MpesaTransactionGenerator(platform_config.data, output_dir=tmp_path / "run1")
    gen2 = MpesaTransactionGenerator(platform_config.data, output_dir=tmp_path / "run2")

    r1 = gen1.generate(num_transactions=1_500, seed=99, chunk_size=1_000)
    r2 = gen2.generate(num_transactions=1_500, seed=99, chunk_size=1_000)

    df1 = pl.read_parquet(r1.transactions_path)
    df2 = pl.read_parquet(r2.transactions_path)

    assert df1.equals(df2)
