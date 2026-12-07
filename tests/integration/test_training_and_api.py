"""End-to-end integration tests: pipeline, training, CPU fallback, API, SHAP, streaming, and drift."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mpesa_fraud.api.app import create_app
from mpesa_fraud.config import PlatformConfig
from mpesa_fraud.data_generation import MpesaTransactionGenerator
from mpesa_fraud.data_validation import validate_and_clean_transactions
from mpesa_fraud.exploration import run_eda
from mpesa_fraud.feature_engineering import engineer_features
from mpesa_fraud.inference import ProductionFraudPredictor
from mpesa_fraud.monitoring import run_drift_check_from_parquet
from mpesa_fraud.preprocessing import time_based_split_and_preprocess
from mpesa_fraud.streaming import TransactionStreamSimulator
from mpesa_fraud.training import run_training_pipeline


@pytest.mark.integration
def test_end_to_end_pipeline_api_streaming_and_drift(
    platform_config: PlatformConfig,
    tmp_path: Path,
) -> None:
    cfg = copy.deepcopy(platform_config)
    cfg.project_root = tmp_path
    cfg.model.hardware.device = "cpu"  # Verify deterministic CPU fallback path cleanly
    cfg.training.optuna.enabled = False

    # 1. Generate -> Validate -> Featurize -> Time-Split
    gen = MpesaTransactionGenerator(cfg.data, output_dir=tmp_path / cfg.data.paths.raw_dir)
    gen_res = gen.generate(num_transactions=3_000, seed=42, chunk_size=1_500)

    val_res = validate_and_clean_transactions(
        input_path=gen_res.transactions_path,
        output_dir=tmp_path / cfg.data.paths.validated_dir,
        report_path=tmp_path / "reports" / "data_quality_report.json",
    )
    feat_path = engineer_features(val_res.validated_path, tmp_path / cfg.data.paths.features_dir)
    time_based_split_and_preprocess(
        features_path=feat_path,
        processed_dir=tmp_path / cfg.data.paths.processed_dir,
        models_dir=tmp_path / cfg.training.artifacts.models_dir,
    )

    # 2. EDA
    eda_res = run_eda(
        feat_path,
        tmp_path / "reports" / "eda",
        scenario_labels_path=gen_res.scenario_labels_path,
    )
    assert eda_res.report_md_path.is_file()
    assert len(eda_res.generated_files) >= 8

    # 3. Train baseline + XGBoost + PyTorch (CPU) + SHAP + standalone bundle
    train_res = run_training_pipeline(
        cfg,
        include_models=["logistic_regression", "xgboost"],
        include_pytorch=True,
        run_optuna=False,
        pytorch_epochs=3,
        log_to_mlflow=False,
    )
    assert train_res.production_bundle_dir.is_dir()
    assert train_res.comparison_md_path.is_file()
    assert train_res.shap_report_path.is_file()

    # 4. Prediction consistency across reloads of standalone ProductionFraudPredictor
    p1 = ProductionFraudPredictor(train_res.production_bundle_dir)
    p2 = ProductionFraudPredictor(train_res.production_bundle_dir)

    sample_payload = {
        "transaction_id": "TXN_TEST_001",
        "transaction_reference": "UA99998888",
        "sender_phone": "+254712345678",
        "receiver_phone": "+254798765432",
        "sender_customer_id": "CUST_0000010",
        "receiver_customer_id": "CUST_0000099",
        "transaction_type": "Withdraw Cash",
        "transaction_amount": 85000.0,
        "transaction_fee": 309.0,
        "transaction_status": "COMPLETED",
        "transaction_timestamp": "2026-03-20T23:15:00Z",
        "sender_account_age_days": 120,
        "receiver_account_age_days": 15,
        "sender_transaction_count_24h": 12,
        "sender_transaction_count_7d": 18,
        "sender_transaction_count_30d": 25,
        "sender_average_transaction_amount": 2500.0,
        "sender_device_id": "DEV_NEW_999",
        "receiver_device_id": "DEV_001",
        "device_ip": "197.232.10.5",
        "sender_location": "Mombasa",
        "receiver_location": "Nairobi",
        "sender_kyc_level": "TIER_2",
        "receiver_kyc_level": "TIER_1",
        "is_international": 0,
        "is_new_device": 1,
        "is_new_recipient": 1,
        "previous_failed_transactions": 4,
        "transaction_channel": "MPESA_APP",
    }
    pred_a = p1.predict_one(sample_payload)
    pred_b = p2.predict_one(sample_payload)
    assert pred_a == pred_b
    assert 0.0 <= pred_a["fraud_probability"] <= 1.0
    assert pred_a["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert pred_a["prediction"] in {"LEGITIMATE", "SUSPICIOUS"}

    # 5. FastAPI REST endpoints (health, model-info, predict, batch, explain, metrics, invalid payloads)
    api_app = create_app(
        model_bundle_dir=train_res.production_bundle_dir,
        sqlite_path=tmp_path / "predictions.db",
    )
    with TestClient(api_app) as client:
        h = client.get("/api/v1/fraud/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True

        mi = client.get("/api/v1/fraud/model-info")
        assert mi.status_code == 200
        assert mi.json()["model_name"] == train_res.best_model_name

        # Valid prediction
        pr = client.post("/api/v1/fraud/predict", json=sample_payload)
        assert pr.status_code == 200
        body = pr.json()
        assert body["transaction_id"] == "TXN_TEST_001"
        assert set(body.keys()) == {
            "transaction_id",
            "fraud_probability",
            "risk_level",
            "prediction",
            "recommended_action",
            "model_version",
        }

        # Invalid payload (negative amount & missing required fields) -> 422
        bad_payload = dict(sample_payload)
        bad_payload["transaction_amount"] = -50.0
        assert client.post("/api/v1/fraud/predict", json=bad_payload).status_code == 422
        assert client.post("/api/v1/fraud/predict", json={"transaction_id": "X"}).status_code == 422

        # Batch prediction
        b_resp = client.post("/api/v1/fraud/predict/batch", json={"transactions": [sample_payload]})
        assert b_resp.status_code == 200
        assert b_resp.json()["count"] == 1

        # On-demand SHAP explanation for scored transaction
        ex = client.get("/api/v1/fraud/explain/TXN_TEST_001")
        assert ex.status_code == 200
        ex_body = ex.json()
        assert len(ex_body["top_contributing_features"]) > 0
        assert "not proof" in ex_body["disclaimer"].lower()

        # Unknown transaction -> 404
        assert client.get("/api/v1/fraud/explain/DOES_NOT_EXIST").status_code == 404

        # Prometheus metrics endpoint
        met = client.get("/api/v1/fraud/metrics")
        assert met.status_code == 200
        assert "mpesa_fraud_predictions_total" in met.text

        # 6. In-process transaction stream simulator
        sim = TransactionStreamSimulator(asgi_app=api_app)
        stream_res = sim.replay_parquet(
            parquet_path=tmp_path / cfg.data.paths.processed_dir / "test.parquet",
            num_events=25,
            concurrency=4,
            report_output_path=tmp_path / "reports" / "stream.json",
        )
        assert stream_res.succeeded == 25
        assert stream_res.failed == 0
        assert stream_res.transactions_per_second > 0.0

    # 7. Evidently drift report
    drift_res = run_drift_check_from_parquet(
        reference_path=tmp_path / cfg.data.paths.processed_dir / "train.parquet",
        current_path=tmp_path / cfg.data.paths.processed_dir / "test.parquet",
        drift_cfg=cfg.monitoring.drift,
        output_dir=tmp_path / "reports" / "monitoring",
    )
    assert drift_res.html_report_path.is_file()
    assert drift_res.json_summary_path.is_file()
