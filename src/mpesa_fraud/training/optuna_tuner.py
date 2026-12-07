"""Optuna hyperparameter optimization for gradient-boosted fraud models (GPU/CPU aware)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import optuna
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from mpesa_fraud.models.tabular_models import SklearnCompatibleFraudModel
from mpesa_fraud.utils.hardware import get_xgboost_device_params
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_xgboost_optuna(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 10,
    timeout_seconds: int = 600,
    seed: int = 42,
    requested_device: Literal["auto", "cuda", "cpu"] = "auto",
    min_free_vram_mb: int = 1024,
) -> tuple[SklearnCompatibleFraudModel, dict[str, Any]]:
    """Tune XGBoost hyperparameters with Optuna maximizing validation PR-AUC."""
    xgb_hw = get_xgboost_device_params(
        requested_device=requested_device,
        min_free_vram_mb=min_free_vram_mb,
    )
    pos = max(1, int(np.sum(y_train == 1)))
    neg = max(1, int(np.sum(y_train == 0)))
    base_spw = float(neg / pos)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", max(1.0, base_spw * 0.5), base_spw * 1.5
            ),
            "max_bin": 256,
            "tree_method": xgb_hw["tree_method"],
            "device": xgb_hw["device"],
            "eval_metric": "aucpr",
            "random_state": seed,
            "n_jobs": -1,
        }
        clf = XGBClassifier(**params)
        clf.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        probs = clf.predict_proba(x_val)[:, 1]
        return float(average_precision_score(y_val, probs))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, timeout=timeout_seconds)

    best_params = dict(study.best_params)
    best_params.update(
        {
            "max_bin": 256,
            "tree_method": xgb_hw["tree_method"],
            "device": xgb_hw["device"],
            "eval_metric": "aucpr",
            "random_state": seed,
            "n_jobs": -1,
        }
    )

    best_model = SklearnCompatibleFraudModel(
        name="xgboost_tuned",
        estimator=XGBClassifier(**best_params),
        device_used=xgb_hw["device"],
        supports_eval_set=True,
        hyperparameters=best_params,
    )
    best_model.fit(x_train, y_train, x_val, y_val)

    summary = {
        "n_trials": len(study.trials),
        "best_val_pr_auc": round(float(study.best_value), 6),
        "best_params": best_params,
        "device": xgb_hw["device"],
    }
    logger.info("optuna_tuning_completed", **summary)
    return best_model, summary
