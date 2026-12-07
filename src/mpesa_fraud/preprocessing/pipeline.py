"""Time-based dataset splitting and train-only scikit-learn preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mpesa_fraud.feature_engineering.engineer import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from mpesa_fraud.utils.io import ensure_dir, write_json
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SplitArtifacts:
    """Paths to time-split Parquet datasets and fitted preprocessor."""

    train_path: Path
    val_path: Path
    test_path: Path
    preprocessor_path: Path
    metadata_path: Path
    train_rows: int
    val_rows: int
    test_rows: int


def build_preprocessor() -> ColumnTransformer:
    """Create a deterministic, leakage-safe numeric + categorical ColumnTransformer."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, list(NUMERIC_FEATURE_COLUMNS)),
            ("cat", categorical_pipe, list(CATEGORICAL_FEATURE_COLUMNS)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def time_based_split_and_preprocess(
    features_path: Path,
    processed_dir: Path,
    models_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> SplitArtifacts:
    """Split features chronologically (no temporal leakage) and fit preprocessor on train only."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    ensure_dir(processed_dir)
    ensure_dir(models_dir)

    df = pl.read_parquet(features_path).sort("transaction_timestamp")
    n = df.height
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.slice(0, train_end)
    val_df = df.slice(train_end, val_end - train_end)
    test_df = df.slice(val_end, n - val_end)

    # Guardrail: assert strict temporal ordering
    if train_df.height > 0 and val_df.height > 0:
        assert train_df["transaction_timestamp"].max() <= val_df["transaction_timestamp"].min()
    if val_df.height > 0 and test_df.height > 0:
        assert val_df["transaction_timestamp"].max() <= test_df["transaction_timestamp"].min()

    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    test_path = processed_dir / "test.parquet"

    train_df.write_parquet(train_path, compression="zstd")
    val_df.write_parquet(val_path, compression="zstd")
    test_df.write_parquet(test_path, compression="zstd")

    # Fit preprocessor strictly on train split only (never on val/test)
    train_pd = train_df.select(list(ALL_MODEL_FEATURES)).to_pandas()
    preprocessor = build_preprocessor()
    preprocessor.fit(train_pd)

    preprocessor_path = models_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)

    feature_names = [str(f) for f in preprocessor.get_feature_names_out()]
    metadata_path = processed_dir / "split_metadata.json"
    write_json(
        {
            "strategy": "time_based",
            "train_rows": train_df.height,
            "val_rows": val_df.height,
            "test_rows": test_df.height,
            "train_fraud_rate": round(float(train_df[TARGET_COLUMN].mean()), 6),
            "val_fraud_rate": round(float(val_df[TARGET_COLUMN].mean()), 6),
            "test_fraud_rate": round(float(test_df[TARGET_COLUMN].mean()), 6),
            "train_time_range": [
                str(train_df["transaction_timestamp"].min()),
                str(train_df["transaction_timestamp"].max()),
            ],
            "val_time_range": [
                str(val_df["transaction_timestamp"].min()),
                str(val_df["transaction_timestamp"].max()),
            ],
            "test_time_range": [
                str(test_df["transaction_timestamp"].min()),
                str(test_df["transaction_timestamp"].max()),
            ],
            "raw_feature_count": len(ALL_MODEL_FEATURES),
            "transformed_feature_count": len(feature_names),
            "transformed_feature_names": feature_names,
            "preprocessor_path": str(preprocessor_path),
        },
        metadata_path,
    )

    logger.info(
        "preprocessing_completed",
        train_rows=train_df.height,
        val_rows=val_df.height,
        test_rows=test_df.height,
        transformed_features=len(feature_names),
    )

    return SplitArtifacts(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        preprocessor_path=preprocessor_path,
        metadata_path=metadata_path,
        train_rows=train_df.height,
        val_rows=val_df.height,
        test_rows=test_df.height,
    )


def load_transformed_split(
    split_path: Path,
    preprocessor: ColumnTransformer,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load a Parquet split and transform model features into float32 arrays + metadata frame."""
    df = pl.read_parquet(split_path)
    x_pd = df.select(list(ALL_MODEL_FEATURES)).to_pandas()
    x_mat = np.asarray(preprocessor.transform(x_pd), dtype=np.float32)
    y_vec = df[TARGET_COLUMN].to_numpy().astype(np.int32)
    meta_cols = [
        c
        for c in ("transaction_id", "transaction_amount", "transaction_type", "transaction_timestamp")
        if c in df.columns
    ]
    meta_pd = df.select(meta_cols).to_pandas()
    return x_mat, y_vec, meta_pd
