"""Configuration file loading and environment override resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from mpesa_fraud.config.schemas import (
    AppSettings,
    DataConfig,
    ModelConfig,
    MonitoringConfig,
    PlatformConfig,
    TrainingConfig,
)


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing pyproject.toml."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return current


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary, raising a descriptive error if invalid."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(payload).__name__}.")
    return payload


def _resolve_config_dir(config_dir: Path | str | None, project_root: Path) -> Path:
    if config_dir is None:
        return project_root / "configs"
    path = Path(config_dir)
    return path if path.is_absolute() else (project_root / path)


def load_data_config(
    config_dir: Path | str | None = None,
    project_root: Path | None = None,
) -> DataConfig:
    """Load and validate configs/data_config.yaml."""
    root = project_root or find_project_root()
    cfg_dir = _resolve_config_dir(config_dir, root)
    return DataConfig.model_validate(load_yaml(cfg_dir / "data_config.yaml"))


def load_model_config(
    config_dir: Path | str | None = None,
    project_root: Path | None = None,
) -> ModelConfig:
    """Load and validate configs/model_config.yaml."""
    root = project_root or find_project_root()
    cfg_dir = _resolve_config_dir(config_dir, root)
    return ModelConfig.model_validate(load_yaml(cfg_dir / "model_config.yaml"))


def load_training_config(
    config_dir: Path | str | None = None,
    project_root: Path | None = None,
) -> TrainingConfig:
    """Load and validate configs/training_config.yaml."""
    root = project_root or find_project_root()
    cfg_dir = _resolve_config_dir(config_dir, root)
    return TrainingConfig.model_validate(load_yaml(cfg_dir / "training_config.yaml"))


def load_monitoring_config(
    config_dir: Path | str | None = None,
    project_root: Path | None = None,
) -> MonitoringConfig:
    """Load and validate configs/monitoring_config.yaml."""
    root = project_root or find_project_root()
    cfg_dir = _resolve_config_dir(config_dir, root)
    return MonitoringConfig.model_validate(load_yaml(cfg_dir / "monitoring_config.yaml"))


def load_platform_config(
    config_dir: Path | str | None = None,
    project_root: Path | None = None,
) -> PlatformConfig:
    """Load all YAML configurations and merge runtime environment overrides."""
    root = project_root or find_project_root()
    settings = AppSettings()
    effective_dir = _resolve_config_dir(config_dir or settings.mpesa_config_dir, root)

    data_cfg = load_data_config(effective_dir, root)
    model_cfg = load_model_config(effective_dir, root)
    training_cfg = load_training_config(effective_dir, root)
    monitoring_cfg = load_monitoring_config(effective_dir, root)

    # Apply explicit environment overrides without mutating YAML files on disk
    if settings.mpesa_device != "auto":
        model_cfg.hardware.device = settings.mpesa_device

    return PlatformConfig(
        project_root=root,
        settings=settings,
        data=data_cfg,
        model=model_cfg,
        training=training_cfg,
        monitoring=monitoring_cfg,
    )
