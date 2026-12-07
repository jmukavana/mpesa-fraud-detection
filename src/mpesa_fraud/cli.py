"""Unified command-line interface for all phases of the M-Pesa Fraud Detection Platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from mpesa_fraud import __version__
from mpesa_fraud.config import load_platform_config
from mpesa_fraud.data_generation import MpesaTransactionGenerator
from mpesa_fraud.data_validation import validate_and_clean_transactions
from mpesa_fraud.exploration import run_eda
from mpesa_fraud.feature_engineering import engineer_features
from mpesa_fraud.inference import ProductionFraudPredictor
from mpesa_fraud.monitoring import run_drift_check_from_parquet, run_gated_retraining_check
from mpesa_fraud.preprocessing import time_based_split_and_preprocess
from mpesa_fraud.streaming import TransactionStreamSimulator
from mpesa_fraud.training import run_training_pipeline
from mpesa_fraud.utils.hardware import detect_hardware
from mpesa_fraud.utils.logging import configure_logging, get_logger

app = typer.Typer(
    name="mpesa-fraud",
    help="M-Pesa Fraud Detection Platform CLI.",
    no_args_is_help=True,
)
console = Console()


@app.command("version")
def show_version() -> None:
    """Display platform version."""
    console.print(f"mpesa-fraud-detection v{__version__}")


@app.command("check-env")
def check_env(
    device: Annotated[str, typer.Option("--device", help="auto, cuda, or cpu.")] = "auto",
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Inspect OS, CPU, RAM, NVIDIA GPU, PyTorch CUDA, XGBoost CUDA, and RAPIDS cuDF."""
    configure_logging()
    report = detect_hardware(requested_device=device)  # type: ignore[arg-type]

    if as_json:
        typer.echo(json.dumps(report.model_dump(), indent=2))
        return

    table = Table(title="M-Pesa Fraud Detection Platform — Environment & Hardware Diagnostics")
    table.add_column("Component", style="cyan", no_wrap=True)
    table.add_column("Status / Details", style="white")

    table.add_row("OS", f"{report.os_name} ({report.os_version}) [{report.architecture}]")
    table.add_row("Python", report.python_version)
    table.add_row("Logical CPUs", str(report.cpu_count_logical))
    if report.ram_total_gb is not None:
        table.add_row(
            "System RAM",
            f"{report.ram_total_gb:.2f} GB total ({report.ram_available_gb:.2f} GB available)",
        )

    if report.gpus:
        for gpu in report.gpus:
            util = f"{gpu.utilization_percent}%" if gpu.utilization_percent is not None else "N/A"
            table.add_row(
                f"NVIDIA GPU [{gpu.index}]",
                f"{gpu.name} | CC {gpu.compute_capability or 'N/A'} | "
                f"VRAM {gpu.free_memory_mb}/{gpu.total_memory_mb} MiB free | "
                f"Util {util} | Driver {gpu.driver_version or 'N/A'}",
            )
    else:
        table.add_row("NVIDIA GPU", "None detected")

    table.add_row(
        "PyTorch",
        f"{report.torch_version or 'Not installed'} | "
        f"CUDA build: {report.torch_cuda_version or 'CPU-only'} | "
        f"CUDA usable: {report.torch_cuda_usable}",
    )
    table.add_row(
        "Mixed Precision (AMP)",
        f"enabled={report.amp_config.enabled}, dtype={report.amp_config.dtype_name}, "
        f"grad_scaler={report.amp_config.use_grad_scaler}",
    )
    table.add_row(
        "XGBoost",
        f"{report.xgboost_version or 'Not installed'} | CUDA hist usable: {report.xgboost_cuda_supported}",
    )
    table.add_row("RAPIDS cuDF", f"available={report.cudf_available} ({report.cudf_reason})")
    table.add_row("Selected Training Device", report.selected_device.upper())
    if report.fallback_reason:
        table.add_row("Fallback / Note", report.fallback_reason)
    console.print(table)


@app.command("validate-config")
def validate_config(
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Load and validate all YAML configuration files and environment settings."""
    configure_logging()
    logger = get_logger(__name__)
    cfg = load_platform_config(config_dir=config_dir)
    logger.info(
        "configuration_validated",
        project_root=str(cfg.project_root),
        num_transactions=cfg.data.generation.num_transactions,
        target_fraud_rate=cfg.data.fraud_simulation.target_fraud_rate,
        device_policy=cfg.model.hardware.device,
        mlflow_experiment=cfg.training.mlflow.experiment_name,
    )
    console.print("[green]All configuration files validated successfully.[/green]")
    console.print(f"  Project root:      {cfg.project_root}")
    console.print(f"  Transactions:      {cfg.data.generation.num_transactions:,} (chunk={cfg.data.generation.chunk_size:,})")
    console.print(f"  Target fraud rate: {cfg.data.fraud_simulation.target_fraud_rate:.2%}")
    console.print(f"  Device policy:     {cfg.model.hardware.device}")
    console.print(f"  Primary metric:    {cfg.training.primary_metric}")


@app.command("generate-data")
def generate_data(
    num_transactions: Annotated[int | None, typer.Option("--num-transactions", "-n")] = None,
    seed: Annotated[int | None, typer.Option("--seed")] = None,
    chunk_size: Annotated[int | None, typer.Option("--chunk-size")] = None,
) -> None:
    """Generate synthetic Kenyan M-Pesa transactions with sequence-level fraud scenarios."""
    configure_logging()
    cfg = load_platform_config()
    gen = MpesaTransactionGenerator(cfg.data, output_dir=cfg.project_root / cfg.data.paths.raw_dir)
    res = gen.generate(num_transactions=num_transactions, seed=seed, chunk_size=chunk_size)
    console.print(f"[green]Generated {res.num_transactions:,} synthetic M-Pesa transactions.[/green]")
    console.print(f"  Fraud transactions: {res.num_fraud:,} ({res.fraud_rate:.2%})")
    console.print(f"  Transactions file:  {res.transactions_path}")
    console.print(f"  Scenario labels:    {res.scenario_labels_path}")


@app.command("prepare-data")
def prepare_data() -> None:
    """Run data validation, causal feature engineering, and time-based train/val/test splits."""
    configure_logging()
    cfg = load_platform_config()
    raw_path = cfg.project_root / cfg.data.paths.raw_dir / "transactions.parquet"
    val_dir = cfg.project_root / cfg.data.paths.validated_dir
    feat_dir = cfg.project_root / cfg.data.paths.features_dir
    proc_dir = cfg.project_root / cfg.data.paths.processed_dir
    models_dir = cfg.project_root / cfg.training.artifacts.models_dir
    quality_report = cfg.project_root / cfg.training.artifacts.reports_dir / "data_quality_report.json"

    val_res = validate_and_clean_transactions(
        input_path=raw_path,
        output_dir=val_dir,
        report_path=quality_report,
        max_amount_kes=cfg.data.generation.max_transaction_amount_kes,
    )
    feat_path = engineer_features(validated_path=val_res.validated_path, output_dir=feat_dir)
    split_res = time_based_split_and_preprocess(
        features_path=feat_path,
        processed_dir=proc_dir,
        models_dir=models_dir,
        train_ratio=cfg.data.splits.train_ratio,
        val_ratio=cfg.data.splits.val_ratio,
        test_ratio=cfg.data.splits.test_ratio,
    )
    console.print("[green]Data engineering pipeline completed.[/green]")
    console.print(f"  Train / Val / Test: {split_res.train_rows:,} / {split_res.val_rows:,} / {split_res.test_rows:,}")
    console.print(f"  Preprocessor saved: {split_res.preprocessor_path}")


@app.command("run-eda")
def eda_cmd() -> None:
    """Generate Exploratory Data Analysis charts (Matplotlib + Plotly) and Markdown report."""
    configure_logging()
    cfg = load_platform_config()
    feat_path = cfg.project_root / cfg.data.paths.features_dir / "features.parquet"
    scen_path = cfg.project_root / cfg.data.paths.raw_dir / "scenario_labels.parquet"
    out_dir = cfg.project_root / cfg.training.artifacts.reports_dir / "eda"
    res = run_eda(feat_path, out_dir, scenario_labels_path=scen_path)
    console.print(f"[green]EDA report saved to {res.report_md_path}[/green]")


@app.command("train")
def train_cmd(
    optuna: Annotated[bool, typer.Option("--optuna/--no-optuna")] = True,
    optuna_trials: Annotated[int | None, typer.Option("--optuna-trials")] = None,
    epochs: Annotated[int | None, typer.Option("--epochs")] = None,
    mlflow_log: Annotated[bool, typer.Option("--mlflow/--no-mlflow")] = True,
) -> None:
    """Train all baseline, GBDT, anomaly, and CUDA PyTorch models, evaluate, explain, and register."""
    configure_logging()
    cfg = load_platform_config()
    res = run_training_pipeline(
        cfg,
        run_optuna=optuna,
        optuna_trials=optuna_trials,
        pytorch_epochs=epochs,
        log_to_mlflow=mlflow_log,
    )
    best_m = res.results[res.best_model_name]["test_metrics"]
    console.print(f"[green]Training completed. Champion model: {res.best_model_name} (v{res.model_version})[/green]")
    console.print(
        f"  Test PR-AUC: {best_m['pr_auc']:.4f} | ROC-AUC: {best_m['roc_auc']:.4f} | "
        f"F2: {best_m['f2_score']:.4f} | Recall: {best_m['recall']:.4f} | FPR: {best_m['fpr']:.4f}"
    )
    console.print(f"  Comparison report: {res.comparison_md_path}")
    console.print(f"  Production bundle: {res.production_bundle_dir}")


@app.command("serve")
def serve_cmd(
    host: Annotated[str, typer.Option("--host")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port")] = 8000,
    reload: Annotated[bool, typer.Option("--reload")] = False,
) -> None:
    """Start the FastAPI Fraud Detection REST API with Uvicorn."""
    uvicorn.run("mpesa_fraud.api.app:app", host=host, port=port, reload=reload)


@app.command("simulate-stream")
def simulate_stream_cmd(
    num_events: Annotated[int, typer.Option("--num-events", "-n")] = 200,
    concurrency: Annotated[int, typer.Option("--concurrency", "-c")] = 8,
    api_url: Annotated[str, typer.Option("--api-url")] = "http://127.0.0.1:8000",
    in_process: Annotated[bool, typer.Option("--in-process/--live-http")] = True,
) -> None:
    """Simulate real-time M-Pesa transaction stream scoring and report throughput/latency SLAs."""
    configure_logging()
    cfg = load_platform_config()
    test_path = cfg.project_root / cfg.data.paths.processed_dir / "test.parquet"
    report_path = cfg.project_root / cfg.training.artifacts.reports_dir / "streaming" / "stream_benchmark.json"

    asgi_app = None
    if in_process:
        from mpesa_fraud.api.app import create_app

        asgi_app = create_app()
        # Trigger startup manually for ASGI in-process transport
        prod_dir = cfg.project_root / cfg.training.artifacts.models_dir / "production"
        asgi_app.state.service.predictor = ProductionFraudPredictor(prod_dir)

    sim = TransactionStreamSimulator(api_base_url=api_url, asgi_app=asgi_app)
    res = sim.replay_parquet(
        parquet_path=test_path,
        num_events=num_events,
        concurrency=concurrency,
        report_output_path=report_path,
    )
    console.print("[green]Stream simulation completed.[/green]")
    console.print(
        f"  Throughput: {res.transactions_per_second:.1f} TPS | "
        f"Avg: {res.avg_latency_ms:.2f} ms | P95: {res.p95_latency_ms:.2f} ms | P99: {res.p99_latency_ms:.2f} ms"
    )
    console.print(f"  Suspicious flagged: {res.suspicious_count}/{res.succeeded} | Report: {report_path}")


@app.command("monitor-drift")
def monitor_drift_cmd() -> None:
    """Run Evidently data/prediction drift monitoring and evaluate gated retraining triggers."""
    configure_logging()
    cfg = load_platform_config()
    proc_dir = cfg.project_root / cfg.data.paths.processed_dir
    out_dir = cfg.project_root / cfg.monitoring.drift.report_output_dir
    prod_dir = cfg.project_root / cfg.training.artifacts.models_dir / "production"

    ref_probs = None
    cur_probs = None
    if (prod_dir / "metadata.json").is_file():
        import polars as pl

        predictor = ProductionFraudPredictor(prod_dir)
        from mpesa_fraud.feature_engineering import ALL_MODEL_FEATURES

        ref_df = pl.read_parquet(proc_dir / "train.parquet").sample(n=min(5000, pl.read_parquet(proc_dir / "train.parquet").height), seed=42)
        cur_df = pl.read_parquet(proc_dir / "test.parquet").sample(n=min(5000, pl.read_parquet(proc_dir / "test.parquet").height), seed=42)
        x_ref = predictor.preprocessor.transform(ref_df.select(list(ALL_MODEL_FEATURES)).to_pandas())
        x_cur = predictor.preprocessor.transform(cur_df.select(list(ALL_MODEL_FEATURES)).to_pandas())
        ref_probs = predictor.model.predict_fraud_proba(x_ref)
        cur_probs = predictor.model.predict_fraud_proba(x_cur)

    drift_res = run_drift_check_from_parquet(
        reference_path=proc_dir / "train.parquet",
        current_path=proc_dir / "test.parquet",
        drift_cfg=cfg.monitoring.drift,
        output_dir=out_dir,
        reference_probs=ref_probs,
        current_probs=cur_probs,
    )
    retrain_report = run_gated_retraining_check(
        cfg,
        drift_detected=drift_res.dataset_drift_detected,
        report_path=out_dir / "retraining_decision.json",
    )
    console.print(f"[green]Evidently drift report saved to {drift_res.html_report_path}[/green]")
    console.print(
        f"  Drift detected: {drift_res.dataset_drift_detected} | "
        f"Drifted feature share: {drift_res.drifted_feature_share:.2%} | "
        f"Prediction PSI: {drift_res.prediction_psi:.4f}"
    )
    console.print(f"  Should retrain: {retrain_report['should_retrain']} ({retrain_report['trigger_reasons']})")


def main() -> None:
    """Entry point for the `mpesa-fraud` script."""
    app()


if __name__ == "__main__":
    main()
