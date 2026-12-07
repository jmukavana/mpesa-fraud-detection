"""Unit tests for Pydantic configuration loading and validation."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from pydantic import ValidationError

from mpesa_fraud.config import PlatformConfig, load_platform_config
from mpesa_fraud.config.schemas import DataConfig, MonitoringConfig, RiskScoringConfig


@pytest.mark.unit
def test_load_platform_config(project_root: Path) -> None:
    cfg = load_platform_config(project_root=project_root)
    assert isinstance(cfg, PlatformConfig)
    assert cfg.data.generation.num_transactions == 1_000_000
    assert 0.01 <= cfg.data.fraud_simulation.target_fraud_rate <= 0.03
    assert cfg.data.splits.strategy == "time_based"
    assert cfg.monitoring.retraining.auto_promote_without_gate is False


@pytest.mark.unit
def test_split_ratios_must_sum_to_one(platform_config: PlatformConfig) -> None:
    raw = platform_config.data.model_dump()
    raw["splits"]["train_ratio"] = 0.80
    raw["splits"]["val_ratio"] = 0.20
    raw["splits"]["test_ratio"] = 0.15
    with pytest.raises(ValidationError, match="Split ratios must sum to 1.0"):
        DataConfig.model_validate(raw)


@pytest.mark.unit
def test_transaction_type_weights_must_sum_to_one(platform_config: PlatformConfig) -> None:
    raw = copy.deepcopy(platform_config.data.model_dump())
    raw["transaction_types"]["Send Money"]["weight"] = 0.90
    with pytest.raises(ValidationError, match="transaction_types weights must sum to 1.0"):
        DataConfig.model_validate(raw)


@pytest.mark.unit
def test_risk_scoring_thresholds_ordered() -> None:
    with pytest.raises(ValidationError, match="low_threshold must be strictly less"):
        RiskScoringConfig(low_threshold=0.8, high_threshold=0.5, classification_threshold=0.6)


@pytest.mark.unit
def test_auto_promote_without_gate_is_forbidden(platform_config: PlatformConfig) -> None:
    raw = copy.deepcopy(platform_config.monitoring.model_dump())
    raw["retraining"]["auto_promote_without_gate"] = True
    with pytest.raises(ValidationError, match="auto_promote_without_gate cannot be enabled"):
        MonitoringConfig.model_validate(raw)
