"""Unit tests for deterministic seeding and I/O utilities."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mpesa_fraud.utils.io import read_json, read_parquet_polars, write_json, write_parquet
from mpesa_fraud.utils.seeding import set_global_seed


@pytest.mark.unit
def test_global_seed_reproducibility() -> None:
    set_global_seed(123)
    a_py = [random.random() for _ in range(5)]
    a_np = np.random.rand(5).tolist()

    set_global_seed(123)
    b_py = [random.random() for _ in range(5)]
    b_np = np.random.rand(5).tolist()

    assert a_py == b_py
    assert a_np == b_np


@pytest.mark.unit
def test_parquet_and_json_roundtrip(tmp_path: Path) -> None:
    df = pl.DataFrame({"transaction_id": ["T1", "T2"], "amount_kes": [100.0, 2500.5]})
    pq_path = write_parquet(df, tmp_path / "nested" / "sample.parquet")
    loaded = read_parquet_polars(pq_path)
    assert loaded.shape == (2, 2)
    assert loaded["transaction_id"].to_list() == ["T1", "T2"]

    json_path = write_json({"status": "ok", "count": 2}, tmp_path / "nested" / "meta.json")
    assert read_json(json_path) == {"status": "ok", "count": 2}
