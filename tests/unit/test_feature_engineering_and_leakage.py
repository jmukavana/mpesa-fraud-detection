"""Unit tests for data validation, causal feature engineering, and data leakage prevention."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from mpesa_fraud.config import PlatformConfig
from mpesa_fraud.data_generation import MpesaTransactionGenerator
from mpesa_fraud.data_validation import validate_and_clean_transactions
from mpesa_fraud.feature_engineering import ALL_MODEL_FEATURES, engineer_features
from mpesa_fraud.preprocessing import time_based_split_and_preprocess


@pytest.mark.unit
def test_no_temporal_leakage_in_causal_features(tmp_path: Path) -> None:
    """Mutating future transactions MUST NOT alter features computed for earlier transactions."""
    t0 = datetime(2026, 2, 1, 10, 0, 0, tzinfo=UTC)

    def _make_df(future_amount: float) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "transaction_id": ["T1", "T2", "T3"],
                "transaction_reference": ["UA11111111", "UA22222222", "UA33333333"],
                "sender_phone": ["+254712000001"] * 3,
                "receiver_phone": ["+254712000002", "+254712000003", "+254712000002"],
                "sender_customer_id": ["CUST_1", "CUST_1", "CUST_1"],
                "receiver_customer_id": ["CUST_2", "CUST_3", "CUST_2"],
                "transaction_type": ["Send Money", "Send Money", "Withdraw Cash"],
                "transaction_amount": [1000.0, 2000.0, future_amount],
                "transaction_fee": [13.0, 33.0, 108.0],
                "transaction_status": ["COMPLETED", "COMPLETED", "COMPLETED"],
                "transaction_timestamp": [t0, t0 + timedelta(minutes=2), t0 + timedelta(minutes=4)],
                "sender_account_age_days": [500, 500, 500],
                "receiver_account_age_days": [400, 300, 400],
                "sender_transaction_count_24h": [1, 2, 3],
                "sender_transaction_count_7d": [5, 6, 7],
                "sender_transaction_count_30d": [20, 21, 22],
                "sender_average_transaction_amount": [1500.0, 1500.0, 1500.0],
                "sender_device_id": ["DEV_1", "DEV_1", "DEV_NEW"],
                "receiver_device_id": ["DEV_2", "DEV_3", "DEV_2"],
                "device_ip": ["10.0.0.1", "10.0.0.1", "10.0.0.2"],
                "sender_location": ["Nairobi", "Nairobi", "Mombasa"],
                "receiver_location": ["Nairobi", "Kisumu", "Mombasa"],
                "sender_kyc_level": ["TIER_2", "TIER_2", "TIER_2"],
                "receiver_kyc_level": ["TIER_2", "TIER_2", "TIER_2"],
                "is_international": [0, 0, 0],
                "is_new_device": [0, 0, 1],
                "is_new_recipient": [0, 1, 0],
                "previous_failed_transactions": [0, 0, 2],
                "transaction_channel": ["MPESA_APP", "MPESA_APP", "MPESA_APP"],
                "is_fraud": [0, 0, 1],
            }
        )

    p_a = tmp_path / "a.parquet"
    p_b = tmp_path / "b.parquet"
    _make_df(future_amount=5000.0).write_parquet(p_a)
    _make_df(future_amount=240_000.0).write_parquet(p_b)

    f_a = pl.read_parquet(engineer_features(p_a, tmp_path / "feat_a"))
    f_b = pl.read_parquet(engineer_features(p_b, tmp_path / "feat_b"))

    # Rows 0 and 1 (T1, T2) must be bit-for-bit identical despite massive change in T3
    assert f_a.slice(0, 2).select(list(ALL_MODEL_FEATURES)).equals(
        f_b.slice(0, 2).select(list(ALL_MODEL_FEATURES))
    )

    # Row 2 (T3) should reflect causal velocity & impossible travel (Nairobi -> Mombasa in 2 min!)
    row2 = f_b.row(2, named=True)
    assert row2["txns_last_5m"] == 2.0
    assert row2["geo_distance_from_prev_km"] > 400.0
    assert row2["implied_travel_speed_kmh"] > 1000.0


@pytest.mark.unit
def test_validation_and_chronological_split_have_no_overlap(
    platform_config: PlatformConfig,
    tmp_path: Path,
) -> None:
    gen = MpesaTransactionGenerator(platform_config.data, output_dir=tmp_path / "raw")
    gen_res = gen.generate(num_transactions=3_000, seed=7, chunk_size=1_500)

    val_res = validate_and_clean_transactions(
        input_path=gen_res.transactions_path,
        output_dir=tmp_path / "validated",
        report_path=tmp_path / "reports" / "quality.json",
    )
    assert val_res.is_valid is True

    feat_path = engineer_features(val_res.validated_path, tmp_path / "features")
    splits = time_based_split_and_preprocess(
        features_path=feat_path,
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
    )

    tr = pl.read_parquet(splits.train_path)
    va = pl.read_parquet(splits.val_path)
    te = pl.read_parquet(splits.test_path)

    # Strict chronological ordering and disjoint transaction_ids
    assert tr["transaction_timestamp"].max() <= va["transaction_timestamp"].min()
    assert va["transaction_timestamp"].max() <= te["transaction_timestamp"].min()
    assert set(tr["transaction_id"]).isdisjoint(set(va["transaction_id"]))
    assert set(va["transaction_id"]).isdisjoint(set(te["transaction_id"]))
    assert set(tr["transaction_id"]).isdisjoint(set(te["transaction_id"]))
