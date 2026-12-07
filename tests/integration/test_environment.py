"""Integration tests verifying the installed Python/ML/CUDA environment and CLI."""

from __future__ import annotations

import importlib

import pytest
from typer.testing import CliRunner

from mpesa_fraud.cli import app
from mpesa_fraud.utils.hardware import detect_hardware, get_xgboost_device_params

runner = CliRunner()


@pytest.mark.integration
@pytest.mark.parametrize(
    "module_name",
    [
        "numpy",
        "pandas",
        "polars",
        "pyarrow",
        "faker",
        "pydantic",
        "sklearn",
        "imblearn",
        "xgboost",
        "lightgbm",
        "catboost",
        "shap",
        "optuna",
        "torch",
        "mlflow",
        "evidently",
        "dvc",
        "fastapi",
        "uvicorn",
        "sqlalchemy",
        "redis",
        "celery",
        "prometheus_client",
        "matplotlib",
        "plotly",
    ],
)
def test_core_stack_imports(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    assert mod is not None


@pytest.mark.integration
def test_hardware_detection_and_cli() -> None:
    report = detect_hardware(requested_device="auto")
    assert report.cpu_count_logical >= 1
    assert report.torch_installed is True
    assert report.xgboost_installed is True
    assert report.selected_device in {"cuda", "cpu"}

    env_res = runner.invoke(app, ["check-env", "--json"])
    assert env_res.exit_code == 0, env_res.output
    assert '"selected_device"' in env_res.output

    cfg_res = runner.invoke(app, ["validate-config"])
    assert cfg_res.exit_code == 0, cfg_res.output
    assert "validated successfully" in cfg_res.output


@pytest.mark.integration
@pytest.mark.gpu
def test_nvidia_gpu_acceleration_when_present() -> None:
    report = detect_hardware(requested_device="auto")
    if not report.gpus:
        pytest.skip("No NVIDIA GPU present on this host.")

    assert report.torch_cuda_available is True
    assert report.torch_cuda_usable is True
    assert report.selected_device == "cuda"
    assert report.xgboost_cuda_supported is True
    assert get_xgboost_device_params(requested_device="auto")["device"] == "cuda"
