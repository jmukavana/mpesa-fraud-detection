"""MLflow experiment tracking and Model Registry alias management."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from mpesa_fraud.config.schemas import MLflowConfig
from mpesa_fraud.utils.io import ensure_dir, write_json
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)


def resolve_mlflow_tracking_uri(tracking_uri: str, project_root: Path) -> str:
    """Resolve relative sqlite/file MLflow URIs safely across Windows and POSIX."""
    if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
        rel = tracking_uri.removeprefix("sqlite:///")
        rel_path = Path(rel)
        abs_path = rel_path if rel_path.is_absolute() else (project_root / rel_path)
        ensure_dir(abs_path.parent)
        return f"sqlite:///{abs_path.as_posix()}"
    return tracking_uri


def compute_dataset_version_hash(path: Path) -> str:
    """Compute a fast deterministic fingerprint for the training dataset file."""
    stat = path.stat()
    raw = f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}".encode()
    return hashlib.sha256(raw).hexdigest()[:12]


class MLflowExperimentTracker:
    """Wrapper managing MLflow runs, metrics, artifacts, and model registry aliases."""

    def __init__(self, config: MLflowConfig, project_root: Path) -> None:
        self.config = config
        self.project_root = project_root
        self.tracking_uri = resolve_mlflow_tracking_uri(config.tracking_uri, project_root)
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(config.experiment_name)
        self.client = MlflowClient(tracking_uri=self.tracking_uri)

    def log_model_run(
        self,
        *,
        model_name: str,
        model_artifact_path: Path,
        preprocessor_path: Path,
        hyperparameters: dict[str, Any],
        val_metrics: dict[str, Any],
        test_metrics: dict[str, Any],
        feature_importance: dict[str, float],
        train_duration_sec: float,
        device_used: str,
        dataset_version: str,
        extra_artifacts: list[Path] | None = None,
        register_as_champion: bool = False,
        promotion_alias: str = "production",
    ) -> dict[str, Any]:
        """Log a full training/evaluation run to MLflow and optionally register the model."""
        with mlflow.start_run(run_name=f"{model_name}-{device_used}") as run:
            run_id = run.info.run_id

            # Log sanitized hyperparameters & provenance tags
            mlflow.set_tags(
                {
                    "model_name": model_name,
                    "training_device": device_used,
                    "dataset_version": dataset_version,
                    "platform": "mpesa-fraud-detection",
                }
            )
            flat_params = {
                f"hp_{k}": str(v)[:240] for k, v in hyperparameters.items()
            }
            flat_params["training_device"] = device_used
            flat_params["dataset_version"] = dataset_version
            mlflow.log_params(flat_params)

            # Log validation & test metrics + KES business impact
            metrics_to_log: dict[str, float] = {
                "train_duration_sec": float(train_duration_sec),
                "val_pr_auc": float(val_metrics["pr_auc"]),
                "val_roc_auc": float(val_metrics["roc_auc"]),
                "val_f1": float(val_metrics["f1_score"]),
                "val_f2": float(val_metrics["f2_score"]),
                "val_recall": float(val_metrics["recall"]),
                "val_precision": float(val_metrics["precision"]),
                "val_fpr": float(val_metrics["fpr"]),
                "test_pr_auc": float(test_metrics["pr_auc"]),
                "test_roc_auc": float(test_metrics["roc_auc"]),
                "test_f1": float(test_metrics["f1_score"]),
                "test_f2": float(test_metrics["f2_score"]),
                "test_recall": float(test_metrics["recall"]),
                "test_precision": float(test_metrics["precision"]),
                "test_fpr": float(test_metrics["fpr"]),
                "test_fnr": float(test_metrics["fnr"]),
                "test_threshold": float(test_metrics["threshold"]),
                "test_fraud_prevented_kes": float(
                    test_metrics["business_impact"]["fraud_losses_prevented_kes"]
                ),
                "test_fraud_missed_kes": float(
                    test_metrics["business_impact"]["fraud_losses_missed_kes"]
                ),
                "test_net_business_value_kes": float(
                    test_metrics["business_impact"]["net_business_value_kes"]
                ),
            }
            for k_name, k_val in test_metrics.get("precision_at_k", {}).items():
                metrics_to_log[f"test_{k_name.replace('@', '_at_')}"] = float(k_val)
            for k_name, k_val in test_metrics.get("recall_at_k", {}).items():
                metrics_to_log[f"test_{k_name.replace('@', '_at_')}"] = float(k_val)

            mlflow.log_metrics(metrics_to_log)

            # Log model artifact, preprocessor, feature importance, and evaluation JSON
            mlflow.log_artifact(str(model_artifact_path), artifact_path="model_bundle")
            mlflow.log_artifact(str(preprocessor_path), artifact_path="model_bundle")

            tmp_dir = ensure_dir(model_artifact_path.parent / "_mlflow_tmp")
            fi_path = write_json(feature_importance, tmp_dir / f"{model_name}_feature_importance.json")
            mlflow.log_artifact(str(fi_path), artifact_path="diagnostics")
            metrics_path = write_json(
                {"val": val_metrics, "test": test_metrics},
                tmp_dir / f"{model_name}_metrics.json",
            )
            mlflow.log_artifact(str(metrics_path), artifact_path="diagnostics")

            for art in extra_artifacts or []:
                if art.is_file():
                    mlflow.log_artifact(str(art), artifact_path="reports")

            registered_version: str | None = None
            if register_as_champion:
                registered_version = self._register_and_alias(
                    run_id=run_id,
                    model_name=model_name,
                    promotion_alias=promotion_alias,
                )

            logger.info(
                "mlflow_run_logged",
                model=model_name,
                run_id=run_id,
                test_pr_auc=test_metrics["pr_auc"],
                registered_version=registered_version,
            )
            return {
                "run_id": run_id,
                "registered_version": registered_version,
                "tracking_uri": self.tracking_uri,
            }

    def _register_and_alias(
        self,
        *,
        run_id: str,
        model_name: str,
        promotion_alias: str,
    ) -> str:
        reg_name = self.config.registered_model_name
        try:
            self.client.get_registered_model(reg_name)
        except Exception:
            self.client.create_registered_model(
                name=reg_name,
                description="Registered M-Pesa Fraud Detection champion model bundle.",
            )

        mv = self.client.create_model_version(
            name=reg_name,
            source=f"runs:/{run_id}/model_bundle",
            run_id=run_id,
            tags={"candidate_model": model_name},
        )
        version_str = str(mv.version)

        # Assign development -> staging -> requested promotion alias
        dev_alias = self.config.aliases.get("development", "development")
        staging_alias = self.config.aliases.get("staging", "staging")
        self.client.set_registered_model_alias(reg_name, dev_alias, version_str)
        self.client.set_registered_model_alias(reg_name, staging_alias, version_str)
        if promotion_alias:
            self.client.set_registered_model_alias(reg_name, promotion_alias, version_str)
        return version_str
