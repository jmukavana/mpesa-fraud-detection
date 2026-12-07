"""Shared Pytest fixtures for the M-Pesa Fraud Detection Platform."""

from __future__ import annotations

from pathlib import Path

import pytest

from mpesa_fraud.config import PlatformConfig, find_project_root, load_platform_config


@pytest.fixture(scope="session")
def project_root() -> Path:
    return find_project_root(Path(__file__).resolve().parent)


@pytest.fixture(scope="session")
def platform_config(project_root: Path) -> PlatformConfig:
    return load_platform_config(project_root=project_root)
