"""File I/O helpers for Parquet datasets and JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl


def ensure_dir(path: Path | str) -> Path:
    """Create directory (and parents) if missing and return its Path."""
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def write_parquet(df: pl.DataFrame | pd.DataFrame, path: Path | str, compression: str = "zstd") -> Path:
    """Write a Polars or Pandas DataFrame to Parquet with ZSTD compression."""
    target = Path(path)
    ensure_dir(target.parent)
    if isinstance(df, pl.DataFrame):
        df.write_parquet(target, compression=compression)
    else:
        df.to_parquet(target, index=False, compression=compression)
    return target


def read_parquet_polars(path: Path | str) -> pl.DataFrame:
    """Read a Parquet file or partitioned directory into a Polars DataFrame."""
    return pl.read_parquet(Path(path))


def read_parquet_pandas(path: Path | str) -> pd.DataFrame:
    """Read a Parquet file or partitioned directory into a Pandas DataFrame."""
    return pd.read_parquet(Path(path))


def write_json(payload: dict[str, Any], path: Path | str) -> Path:
    """Persist a JSON-serializable dictionary with pretty formatting."""
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return target


def read_json(path: Path | str) -> dict[str, Any]:
    """Load a JSON file as a dictionary."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}.")
    return data
