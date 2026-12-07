"""Baseline, gradient-boosted (CPU & CUDA XGBoost), and anomaly detection fraud models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from mpesa_fraud.utils.hardware import get_xgboost_device_params
from mpesa_fraud.utils.io import ensure_dir
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)


class SklearnCompatibleFraudModel:
    """Wrapper unifying scikit-learn, XGBoost, LightGBM, and CatBoost classifiers."""

    def __init__(
        self,
        name: str,
        estimator: Any,
        device_used: str = "cpu",
        use_sample_weights: bool = False,
        supports_eval_set: bool = False,
        hyperparameters: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.estimator = estimator
        self.device_used = device_used
        self.use_sample_weights = use_sample_weights
        self.supports_eval_set = supports_eval_set
        self.hyperparameters = hyperparameters or {}

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> SklearnCompatibleFraudModel:
        if self.name == "xgboost" and x_val is not None and y_val is not None:
            self.estimator.fit(
                x_train,
                y_train,
                eval_set=[(x_val, y_val)],
                verbose=False,
            )
        elif self.name == "lightgbm" and x_val is not None and y_val is not None:
            self.estimator.fit(
                x_train,
                y_train,
                eval_set=[(x_val, y_val)],
            )
        elif self.name == "catboost" and x_val is not None and y_val is not None:
            self.estimator.fit(
                x_train,
                y_train,
                eval_set=(x_val, y_val),
                verbose=False,
            )
        elif self.use_sample_weights:
            sw = compute_sample_weight(class_weight="balanced", y=y_train)
            self.estimator.fit(x_train, y_train, sample_weight=sw)
        else:
            self.estimator.fit(x_train, y_train)
        return self

    def predict_fraud_proba(self, x: np.ndarray) -> np.ndarray:
        probs = self.estimator.predict_proba(x)
        return np.asarray(probs[:, 1], dtype=np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        raw: np.ndarray | None = None
        if hasattr(self.estimator, "feature_importances_"):
            raw = np.asarray(self.estimator.feature_importances_, dtype=np.float64)
        elif hasattr(self.estimator, "coef_"):
            raw = np.abs(np.asarray(self.estimator.coef_, dtype=np.float64).ravel())
        if raw is None or len(raw) != len(feature_names):
            return {}
        total = float(raw.sum())
        if total > 0:
            raw = raw / total
        ranked = sorted(zip(feature_names, raw.tolist(), strict=True), key=lambda kv: kv[1], reverse=True)
        return {k: round(float(v), 6) for k, v in ranked[:25]}

    def save(self, path: Path) -> Path:
        ensure_dir(path.parent)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> SklearnCompatibleFraudModel:
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SklearnCompatibleFraudModel in {path}, got {type(obj).__name__}.")
        return obj


class IsolationForestFraudModel:
    """Unsupervised Isolation Forest anomaly detector with bounded [0, 1] risk scoring."""

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float = 0.02,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.name = "isolation_forest"
        self.device_used = "cpu"
        self.hyperparameters = {
            "n_estimators": n_estimators,
            "contamination": contamination,
            "random_state": random_state,
        }
        self.estimator = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        self._score_min: float = -0.5
        self._score_max: float = 0.5

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> IsolationForestFraudModel:
        # Unsupervised fit on training features (no label access)
        self.estimator.fit(x_train)
        raw = -self.estimator.decision_function(x_train)
        self._score_min = float(np.percentile(raw, 1))
        self._score_max = float(np.percentile(raw, 99.5))
        if self._score_max <= self._score_min:
            self._score_max = self._score_min + 1.0
        return self

    def predict_fraud_proba(self, x: np.ndarray) -> np.ndarray:
        raw = -self.estimator.decision_function(x)
        scaled = (raw - self._score_min) / (self._score_max - self._score_min)
        return np.clip(scaled, 0.0, 1.0).astype(np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        return {}

    def save(self, path: Path) -> Path:
        ensure_dir(path.parent)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> IsolationForestFraudModel:
        return joblib.load(path)


def build_tabular_models(
    model_configs: dict[str, dict[str, Any]],
    y_train: np.ndarray,
    seed: int = 42,
    requested_device: Literal["auto", "cuda", "cpu"] = "auto",
    min_free_vram_mb: int = 1024,
    include_models: list[str] | None = None,
) -> dict[str, SklearnCompatibleFraudModel | IsolationForestFraudModel]:
    """Instantiate baseline, advanced GBDT, and anomaly models from validated config."""
    pos = max(1, int(np.sum(y_train == 1)))
    neg = max(1, int(np.sum(y_train == 0)))
    scale_pos_weight = float(neg / pos)

    xgb_hw = get_xgboost_device_params(
        requested_device=requested_device,
        min_free_vram_mb=min_free_vram_mb,
    )

    selected = set(include_models) if include_models is not None else {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "hist_gradient_boosting",
        "xgboost",
        "lightgbm",
        "catboost",
        "isolation_forest",
    }

    registry: dict[str, SklearnCompatibleFraudModel | IsolationForestFraudModel] = {}

    if "logistic_regression" in selected:
        p = dict(model_configs.get("logistic_regression", {}))
        registry["logistic_regression"] = SklearnCompatibleFraudModel(
            name="logistic_regression",
            estimator=LogisticRegression(
                C=p.get("C", 1.0),
                max_iter=p.get("max_iter", 1000),
                class_weight=p.get("class_weight", "balanced"),
                random_state=seed,
            ),
            device_used="cpu",
            hyperparameters=p,
        )

    if "decision_tree" in selected:
        p = dict(model_configs.get("decision_tree", {}))
        registry["decision_tree"] = SklearnCompatibleFraudModel(
            name="decision_tree",
            estimator=DecisionTreeClassifier(
                max_depth=p.get("max_depth", 12),
                min_samples_leaf=p.get("min_samples_leaf", 50),
                class_weight=p.get("class_weight", "balanced"),
                random_state=seed,
            ),
            device_used="cpu",
            hyperparameters=p,
        )

    if "random_forest" in selected:
        p = dict(model_configs.get("random_forest", {}))
        registry["random_forest"] = SklearnCompatibleFraudModel(
            name="random_forest",
            estimator=RandomForestClassifier(
                n_estimators=p.get("n_estimators", 200),
                max_depth=p.get("max_depth", 16),
                min_samples_leaf=p.get("min_samples_leaf", 20),
                class_weight=p.get("class_weight", "balanced_subsample"),
                n_jobs=p.get("n_jobs", -1),
                random_state=seed,
            ),
            device_used="cpu",
            hyperparameters=p,
        )

    if "hist_gradient_boosting" in selected:
        p = dict(model_configs.get("hist_gradient_boosting", {}))
        registry["hist_gradient_boosting"] = SklearnCompatibleFraudModel(
            name="hist_gradient_boosting",
            estimator=HistGradientBoostingClassifier(
                max_iter=p.get("max_iter", 300),
                max_depth=p.get("max_depth", 8),
                learning_rate=p.get("learning_rate", 0.05),
                l2_regularization=p.get("l2_regularization", 1.0),
                random_state=seed,
            ),
            device_used="cpu",
            use_sample_weights=True,
            hyperparameters=p,
        )

    if "xgboost" in selected:
        p = dict(model_configs.get("xgboost", {}))
        xgb_params = {
            "n_estimators": p.get("n_estimators", 500),
            "max_depth": p.get("max_depth", 6),
            "learning_rate": p.get("learning_rate", 0.05),
            "subsample": p.get("subsample", 0.8),
            "colsample_bytree": p.get("colsample_bytree", 0.8),
            "max_bin": p.get("max_bin", 256),
            "tree_method": xgb_hw["tree_method"],
            "device": xgb_hw["device"],
            "eval_metric": p.get("eval_metric", "aucpr"),
            "scale_pos_weight": round(scale_pos_weight, 4),
            "random_state": seed,
            "n_jobs": -1,
        }
        registry["xgboost"] = SklearnCompatibleFraudModel(
            name="xgboost",
            estimator=XGBClassifier(**xgb_params),
            device_used=xgb_hw["device"],
            supports_eval_set=True,
            hyperparameters=xgb_params,
        )

    if "lightgbm" in selected:
        p = dict(model_configs.get("lightgbm", {}))
        lgbm_params = {
            "n_estimators": p.get("n_estimators", 500),
            "num_leaves": p.get("num_leaves", 63),
            "max_depth": p.get("max_depth", -1),
            "learning_rate": p.get("learning_rate", 0.05),
            "subsample": p.get("subsample", 0.8),
            "colsample_bytree": p.get("colsample_bytree", 0.8),
            "is_unbalance": p.get("is_unbalance", True),
            "n_jobs": p.get("n_jobs", -1),
            "random_state": seed,
            "verbose": -1,
        }
        registry["lightgbm"] = SklearnCompatibleFraudModel(
            name="lightgbm",
            estimator=LGBMClassifier(**lgbm_params),
            device_used="cpu",
            supports_eval_set=True,
            hyperparameters=lgbm_params,
        )

    if "catboost" in selected:
        p = dict(model_configs.get("catboost", {}))
        cb_params = {
            "iterations": p.get("iterations", 500),
            "depth": p.get("depth", 6),
            "learning_rate": p.get("learning_rate", 0.05),
            "auto_class_weights": p.get("auto_class_weights", "Balanced"),
            "eval_metric": p.get("eval_metric", "PRAUC"),
            "random_seed": seed,
            "verbose": False,
            "allow_writing_files": False,
        }
        registry["catboost"] = SklearnCompatibleFraudModel(
            name="catboost",
            estimator=CatBoostClassifier(**cb_params),
            device_used="cpu",
            supports_eval_set=True,
            hyperparameters=cb_params,
        )

    if "isolation_forest" in selected:
        p = dict(model_configs.get("isolation_forest", {}))
        registry["isolation_forest"] = IsolationForestFraudModel(
            n_estimators=p.get("n_estimators", 200),
            contamination=p.get("contamination", 0.02),
            n_jobs=p.get("n_jobs", -1),
            random_state=seed,
        )

    logger.info(
        "models_initialized",
        models=list(registry.keys()),
        xgboost_device=xgb_hw["device"],
        scale_pos_weight=round(scale_pos_weight, 2),
    )
    return registry
