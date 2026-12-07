"""End-to-end multi-model training, Optuna tuning, SHAP, evaluation, and MLflow registry pipeline."""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from mpesa_fraud.config.schemas import PlatformConfig
from mpesa_fraud.evaluation.metrics import (
    evaluate_by_scenario,
    evaluate_predictions,
    find_optimal_threshold,
    select_best_candidate,
    write_model_comparison_report,
)
from mpesa_fraud.explainability.shap_explainer import FraudSHAPExplainer
from mpesa_fraud.models.pytorch_tabular import PyTorchTabularClassifier
from mpesa_fraud.models.tabular_models import build_tabular_models
from mpesa_fraud.preprocessing.pipeline import load_transformed_split
from mpesa_fraud.training.mlflow_tracker import (
    MLflowExperimentTracker,
    compute_dataset_version_hash,
)
from mpesa_fraud.training.optuna_tuner import tune_xgboost_optuna
from mpesa_fraud.utils.io import ensure_dir, write_json
from mpesa_fraud.utils.logging import get_logger
from mpesa_fraud.utils.seeding import set_global_seed

logger = get_logger(__name__)


@dataclass
class TrainingPipelineResult:
    """Summary outputs from a full multi-model training and registration run."""

    best_model_name: str
    model_version: str
    production_bundle_dir: Path
    comparison_json_path: Path
    comparison_md_path: Path
    shap_report_path: Path
    results: dict[str, dict[str, Any]]


def run_training_pipeline(
    config: PlatformConfig,
    *,
    include_models: list[str] | None = None,
    include_pytorch: bool = True,
    run_optuna: bool | None = None,
    optuna_trials: int | None = None,
    pytorch_epochs: int | None = None,
    log_to_mlflow: bool = True,
    promotion_alias: str = "production",
) -> TrainingPipelineResult:
    """Train all configured ML & PyTorch models, compare objectively, explain with SHAP, and register."""
    set_global_seed(config.training.seed)

    processed_dir = config.project_root / config.data.paths.processed_dir
    raw_dir = config.project_root / config.data.paths.raw_dir
    models_dir = ensure_dir(config.project_root / config.training.artifacts.models_dir)
    reports_dir = ensure_dir(config.project_root / config.training.artifacts.reports_dir)

    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    test_path = processed_dir / "test.parquet"
    preprocessor_path = models_dir / "preprocessor.joblib"
    scenario_labels_path = raw_dir / "scenario_labels.parquet"

    preprocessor = joblib.load(preprocessor_path)
    feature_names = [str(f) for f in preprocessor.get_feature_names_out()]

    x_train, y_train, _ = load_transformed_split(train_path, preprocessor)
    x_val, y_val, meta_val = load_transformed_split(val_path, preprocessor)
    x_test, y_test, meta_test = load_transformed_split(test_path, preprocessor)

    val_amounts = meta_val["transaction_amount"].to_numpy(dtype=np.float64)
    test_amounts = meta_test["transaction_amount"].to_numpy(dtype=np.float64)
    dataset_version = compute_dataset_version_hash(train_path)

    candidates: dict[str, Any] = build_tabular_models(
        model_configs=config.model.models,
        y_train=y_train,
        seed=config.training.seed,
        requested_device=config.model.hardware.device,
        min_free_vram_mb=config.model.hardware.min_free_vram_mb,
        include_models=include_models,
    )

    if include_pytorch:
        pt_cfg = config.training.pytorch
        mlp_arch = config.model.models.get("pytorch_mlp", {})
        candidates["pytorch_mlp"] = PyTorchTabularClassifier(
            hidden_dims=mlp_arch.get("hidden_dims", [256, 128, 64]),
            dropout=mlp_arch.get("dropout", 0.25),
            use_batch_norm=mlp_arch.get("use_batch_norm", True),
            batch_size=pt_cfg.batch_size,
            eval_batch_size=pt_cfg.eval_batch_size,
            epochs=pytorch_epochs or pt_cfg.epochs,
            learning_rate=pt_cfg.learning_rate,
            weight_decay=pt_cfg.weight_decay,
            early_stopping_patience=pt_cfg.early_stopping_patience,
            use_amp=pt_cfg.use_amp,
            grad_clip_norm=pt_cfg.grad_clip_norm,
            requested_device=config.model.hardware.device,
            min_free_vram_mb=config.model.hardware.min_free_vram_mb,
            checkpoint_dir=config.project_root / pt_cfg.checkpoint_dir,
            seed=config.training.seed,
        )

    candidates_dir = ensure_dir(models_dir / "candidates")
    trained_models: dict[str, Any] = {}
    results: dict[str, dict[str, Any]] = {}

    tracker = (
        MLflowExperimentTracker(config.training.mlflow, config.project_root)
        if log_to_mlflow
        else None
    )

    def _fit_and_eval(name: str, model: Any, pre_fitted: bool = False, elapsed_override: float | None = None) -> None:
        t0 = time.perf_counter()
        if not pre_fitted:
            logger.info("training_model_started", model=name, device=getattr(model, "device_used", "cpu"))
            model.fit(x_train, y_train, x_val, y_val)
        elapsed = elapsed_override if elapsed_override is not None else (time.perf_counter() - t0)

        val_prob = model.predict_fraud_proba(x_val)
        test_prob = model.predict_fraud_proba(x_test)

        # Optimize classification threshold strictly on validation split
        opt_thr = find_optimal_threshold(y_val, val_prob, beta=2.0)

        val_metrics = evaluate_predictions(
            y_true=y_val,
            y_prob=val_prob,
            amounts_kes=val_amounts,
            threshold=opt_thr,
            k_values=config.training.evaluation_k_values,
            business_cfg=config.model.business_impact,
        )
        test_metrics = evaluate_predictions(
            y_true=y_test,
            y_prob=test_prob,
            amounts_kes=test_amounts,
            threshold=opt_thr,
            k_values=config.training.evaluation_k_values,
            business_cfg=config.model.business_impact,
        )
        scenario_breakdown = evaluate_by_scenario(
            meta_df=meta_test,
            y_prob=test_prob,
            threshold=opt_thr,
            scenario_labels_path=scenario_labels_path,
        )

        ext = ".pt" if isinstance(model, PyTorchTabularClassifier) else ".joblib"
        art_path = model.save(candidates_dir / f"{name}{ext}")
        fi = model.get_feature_importance(feature_names)

        mlflow_info: dict[str, Any] = {}
        if tracker is not None:
            mlflow_info = tracker.log_model_run(
                model_name=name,
                model_artifact_path=art_path,
                preprocessor_path=preprocessor_path,
                hyperparameters=getattr(model, "hyperparameters", {}),
                val_metrics=val_metrics,
                test_metrics=test_metrics,
                feature_importance=fi,
                train_duration_sec=elapsed,
                device_used=getattr(model, "device_used", "cpu"),
                dataset_version=dataset_version,
            )

        trained_models[name] = model
        results[name] = {
            "model_name": name,
            "model_type": "pytorch" if isinstance(model, PyTorchTabularClassifier) else "joblib",
            "device_used": getattr(model, "device_used", "cpu"),
            "train_duration_sec": round(elapsed, 3),
            "artifact_path": str(art_path),
            "optimal_threshold": opt_thr,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "scenario_breakdown": scenario_breakdown,
            "top_feature_importance": fi,
            "mlflow": mlflow_info,
        }
        logger.info(
            "training_model_completed",
            model=name,
            device=getattr(model, "device_used", "cpu"),
            test_pr_auc=test_metrics["pr_auc"],
            test_roc_auc=test_metrics["roc_auc"],
            test_f2=test_metrics["f2_score"],
            duration_sec=round(elapsed, 2),
        )

    for name, model in candidates.items():
        _fit_and_eval(name, model)

    # Optional Optuna HPO on XGBoost (GPU/CPU aware)
    do_optuna = config.training.optuna.enabled if run_optuna is None else run_optuna
    if do_optuna:
        t0 = time.perf_counter()
        tuned_model, _ = tune_xgboost_optuna(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            n_trials=optuna_trials or config.training.optuna.n_trials,
            timeout_seconds=config.training.optuna.timeout_seconds,
            seed=config.training.optuna.sampler_seed,
            requested_device=config.model.hardware.device,
            min_free_vram_mb=config.model.hardware.min_free_vram_mb,
        )
        _fit_and_eval("xgboost_tuned", tuned_model, pre_fitted=True, elapsed_override=time.perf_counter() - t0)

    best_name = select_best_candidate(results, primary_metric=config.training.primary_metric)
    best_model = trained_models[best_name]
    best_info = results[best_name]

    # Write model comparison reports
    eval_dir = ensure_dir(reports_dir / "evaluation")
    comp_json, comp_md = write_model_comparison_report(
        results=results,
        best_model_name=best_name,
        primary_metric=config.training.primary_metric,
        output_dir=eval_dir,
    )

    # Generate SHAP global explainability report for the champion model
    shap_dir = ensure_dir(reports_dir / "explainability")
    shap_explainer = FraudSHAPExplainer(
        model=best_model,
        feature_names=feature_names,
        background_data=x_train,
    )
    shap_explainer.generate_global_report(x_sample=x_test, output_dir=shap_dir)
    shap_report_path = shap_dir / "shap_global_importance.json"

    # Register champion in MLflow Model Registry & export standalone production bundle
    model_version = "1.0.0"
    if tracker is not None:
        champ_reg = tracker.log_model_run(
            model_name=f"{best_name}_champion",
            model_artifact_path=Path(best_info["artifact_path"]),
            preprocessor_path=preprocessor_path,
            hyperparameters=getattr(best_model, "hyperparameters", {}),
            val_metrics=best_info["val_metrics"],
            test_metrics=best_info["test_metrics"],
            feature_importance=best_info["top_feature_importance"],
            train_duration_sec=best_info["train_duration_sec"],
            device_used=best_info["device_used"],
            dataset_version=dataset_version,
            extra_artifacts=[comp_md, comp_json, shap_report_path],
            register_as_champion=True,
            promotion_alias=promotion_alias,
        )
        if champ_reg.get("registered_version"):
            model_version = f"1.0.{champ_reg['registered_version']}"

    # Self-contained production model bundle (loadable without training pipeline)
    prod_dir = ensure_dir(models_dir / "production")
    src_art = Path(best_info["artifact_path"])
    bundle_model_file = f"model{src_art.suffix}"
    shutil.copy2(src_art, prod_dir / bundle_model_file)
    shutil.copy2(preprocessor_path, prod_dir / "preprocessor.joblib")

    # Save small background sample for real-time SHAP explanations
    rng = np.random.default_rng(config.training.seed)
    bg_n = min(200, len(x_train))
    bg_sample = x_train[rng.choice(len(x_train), size=bg_n, replace=False)]
    np.save(prod_dir / "shap_background.npy", bg_sample.astype(np.float32))

    write_json(
        {
            "model_name": best_name,
            "model_type": best_info["model_type"],
            "model_file": bundle_model_file,
            "model_version": model_version,
            "dataset_version": dataset_version,
            "device_trained": best_info["device_used"],
            "feature_names": feature_names,
            "optimal_threshold": best_info["optimal_threshold"],
            "risk_scoring": config.model.risk_scoring.model_dump(),
            "test_metrics": best_info["test_metrics"],
        },
        prod_dir / "metadata.json",
    )

    logger.info(
        "training_pipeline_completed",
        best_model=best_name,
        model_version=model_version,
        test_pr_auc=best_info["test_metrics"]["pr_auc"],
        bundle_dir=str(prod_dir),
    )

    return TrainingPipelineResult(
        best_model_name=best_name,
        model_version=model_version,
        production_bundle_dir=prod_dir,
        comparison_json_path=comp_json,
        comparison_md_path=comp_md,
        shap_report_path=shap_report_path,
        results=results,
    )
