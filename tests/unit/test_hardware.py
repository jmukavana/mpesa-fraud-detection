"""Unit tests for hardware detection, AMP policy, and CPU fallback logic."""

from __future__ import annotations

import pytest

from mpesa_fraud.utils.hardware import (
    get_xgboost_device_params,
    resolve_amp_config,
    select_device,
)


@pytest.mark.unit
def test_explicit_cpu_device_selection() -> None:
    assert select_device(requested_device="cpu") == "cpu"
    assert get_xgboost_device_params(requested_device="cpu") == {
        "tree_method": "hist",
        "device": "cpu",
    }


@pytest.mark.unit
def test_cpu_only_models_are_never_forced_to_gpu() -> None:
    gpu_models = ["pytorch_mlp", "xgboost"]
    assert (
        select_device(
            requested_device="auto",
            model_name="logistic_regression",
            gpu_enabled_models=gpu_models,
        )
        == "cpu"
    )
    assert (
        select_device(
            requested_device="auto",
            model_name="random_forest",
            gpu_enabled_models=gpu_models,
        )
        == "cpu"
    )


@pytest.mark.unit
def test_amp_config_matches_architecture() -> None:
    cpu_amp = resolve_amp_config(device="cpu", compute_capability=(7, 5), requested_amp=True)
    assert cpu_amp.enabled is False
    assert cpu_amp.dtype_name == "float32"

    turing_amp = resolve_amp_config(device="cuda", compute_capability=(7, 5), requested_amp=True)
    assert turing_amp.enabled is True
    assert turing_amp.dtype_name == "float16"
    assert turing_amp.use_grad_scaler is True

    ampere_amp = resolve_amp_config(device="cuda", compute_capability=(8, 6), requested_amp=True)
    assert ampere_amp.enabled is True
    assert ampere_amp.dtype_name == "bfloat16"
    assert ampere_amp.use_grad_scaler is False
