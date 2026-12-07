"""Real-time M-Pesa transaction stream simulator and API latency/throughput benchmark."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

from mpesa_fraud.streaming.kafka_adapter import InMemoryEventBroker, TransactionEventBroker
from mpesa_fraud.utils.io import ensure_dir, write_json
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)

REQUEST_FIELDS: tuple[str, ...] = (
    "transaction_id",
    "transaction_reference",
    "sender_phone",
    "receiver_phone",
    "sender_customer_id",
    "receiver_customer_id",
    "transaction_type",
    "transaction_amount",
    "transaction_fee",
    "transaction_status",
    "transaction_timestamp",
    "sender_account_age_days",
    "receiver_account_age_days",
    "sender_transaction_count_24h",
    "sender_transaction_count_7d",
    "sender_transaction_count_30d",
    "sender_average_transaction_amount",
    "sender_device_id",
    "receiver_device_id",
    "device_ip",
    "sender_location",
    "receiver_location",
    "sender_kyc_level",
    "receiver_kyc_level",
    "is_international",
    "is_new_device",
    "is_new_recipient",
    "previous_failed_transactions",
    "transaction_channel",
)


@dataclass
class StreamBenchmarkResult:
    """Throughput, latency percentiles, and fraud detection stats from a stream simulation."""

    total_sent: int
    succeeded: int
    failed: int
    duration_seconds: float
    transactions_per_second: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    suspicious_count: int
    suspicious_rate: float
    fraud_detection_rate: float | None
    risk_level_counts: dict[str, int]
    report_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_sent": self.total_sent,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "duration_seconds": round(self.duration_seconds, 4),
            "transactions_per_second": round(self.transactions_per_second, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 3),
            "p50_latency_ms": round(self.p50_latency_ms, 3),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "p99_latency_ms": round(self.p99_latency_ms, 3),
            "suspicious_count": self.suspicious_count,
            "suspicious_rate": round(self.suspicious_rate, 4),
            "fraud_detection_rate": (
                round(self.fraud_detection_rate, 4) if self.fraud_detection_rate is not None else None
            ),
            "risk_level_counts": self.risk_level_counts,
        }


def _row_to_api_payload(row: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for field in REQUEST_FIELDS:
        val = row.get(field)
        if field == "transaction_timestamp" and val is not None:
            payload[field] = val.isoformat() if hasattr(val, "isoformat") else str(val)
        elif field in {
            "sender_account_age_days",
            "receiver_account_age_days",
            "sender_transaction_count_24h",
            "sender_transaction_count_7d",
            "sender_transaction_count_30d",
            "is_international",
            "is_new_device",
            "is_new_recipient",
            "previous_failed_transactions",
        }:
            payload[field] = int(val) if val is not None else 0
        elif field in {"transaction_amount", "transaction_fee", "sender_average_transaction_amount"}:
            payload[field] = float(val) if val is not None else 0.0
        else:
            payload[field] = str(val) if val is not None else ""

    # Attach optional precomputed velocity context when replaying from featured test parquet
    vel_keys = (
        "txns_last_1m",
        "txns_last_5m",
        "txns_last_30m",
        "txns_last_24h",
        "amount_last_1h",
        "amount_last_24h",
        "seconds_since_prev_txn",
        "geo_distance_from_prev_km",
        "is_new_location",
        "sender_inflow_last_1h",
        "is_circular_pair_prior",
        "receiver_reversal_rate_prior",
    )
    vel_ctx = {k: float(row[k]) for k in vel_keys if k in row and row[k] is not None}
    if vel_ctx:
        payload["velocity_context"] = vel_ctx
    return payload


class TransactionStreamSimulator:
    """Streams M-Pesa transactions through the FastAPI prediction endpoint and measures SLAs."""

    def __init__(
        self,
        api_base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        broker: TransactionEventBroker | None = None,
        topic: str = "mpesa.transactions.raw",
        asgi_app: Any | None = None,
    ) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key
        self.broker = broker or InMemoryEventBroker()
        self.topic = topic
        self.asgi_app = asgi_app

    async def _run_async(
        self,
        events: list[tuple[dict[str, Any], int | None]],
        concurrency: int = 8,
        delay_ms: float = 0.0,
    ) -> StreamBenchmarkResult:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["X-API-Key"] = self.api_key

        transport = httpx.ASGITransport(app=self.asgi_app) if self.asgi_app is not None else None
        base_url = "http://testserver" if self.asgi_app is not None else self.api_base_url

        sem = asyncio.Semaphore(max(1, concurrency))
        latencies_ms: list[float] = []
        risk_counts: dict[str, int] = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
        succeeded = 0
        failed = 0
        suspicious_count = 0
        true_fraud_total = 0
        true_fraud_detected = 0

        async with httpx.AsyncClient(
            transport=transport,
            base_url=base_url,
            headers=headers,
            timeout=15.0,
        ) as client:

            async def _send_one(payload: dict[str, Any], truth: int | None) -> None:
                nonlocal succeeded, failed, suspicious_count, true_fraud_total, true_fraud_detected
                async with sem:
                    if delay_ms > 0:
                        await asyncio.sleep(delay_ms / 1000.0)
                    t0 = time.perf_counter()
                    try:
                        resp = await client.post("/api/v1/fraud/predict", json=payload)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        if resp.status_code == 200:
                            body = resp.json()
                            succeeded += 1
                            latencies_ms.append(elapsed_ms)
                            rl = str(body.get("risk_level", "LOW"))
                            risk_counts[rl] = risk_counts.get(rl, 0) + 1
                            is_susp = body.get("prediction") == "SUSPICIOUS"
                            if is_susp:
                                suspicious_count += 1
                            if truth is not None and truth == 1:
                                true_fraud_total += 1
                                if is_susp:
                                    true_fraud_detected += 1
                        else:
                            failed += 1
                    except Exception:
                        failed += 1

            t_start = time.perf_counter()
            await asyncio.gather(*(_send_one(p, y) for p, y in events))
            total_duration = max(time.perf_counter() - t_start, 1e-6)

        lat_arr = np.array(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
        fraud_det_rate = (
            true_fraud_detected / true_fraud_total if true_fraud_total > 0 else None
        )

        return StreamBenchmarkResult(
            total_sent=len(events),
            succeeded=succeeded,
            failed=failed,
            duration_seconds=total_duration,
            transactions_per_second=succeeded / total_duration,
            avg_latency_ms=float(np.mean(lat_arr)),
            p50_latency_ms=float(np.percentile(lat_arr, 50)),
            p95_latency_ms=float(np.percentile(lat_arr, 95)),
            p99_latency_ms=float(np.percentile(lat_arr, 99)),
            suspicious_count=suspicious_count,
            suspicious_rate=suspicious_count / max(1, succeeded),
            fraud_detection_rate=fraud_det_rate,
            risk_level_counts=risk_counts,
        )

    def replay_parquet(
        self,
        parquet_path: Path,
        num_events: int = 200,
        concurrency: int = 8,
        delay_ms: float = 0.0,
        report_output_path: Path | None = None,
    ) -> StreamBenchmarkResult:
        """Publish transactions from Parquet onto the broker, consume them, and score via API."""
        df = pl.read_parquet(parquet_path)
        if df.height > num_events:
            # Sample a stratified mix preserving fraud events for realistic detection benchmarking
            fraud_df = df.filter(pl.col("is_fraud") == 1)
            legit_df = df.filter(pl.col("is_fraud") == 0)
            n_fraud = min(fraud_df.height, max(1, int(num_events * 0.05)))
            n_legit = max(0, num_events - n_fraud)
            parts = []
            if n_fraud > 0:
                parts.append(fraud_df.sample(n=n_fraud, seed=42))
            if n_legit > 0:
                parts.append(legit_df.sample(n=min(n_legit, legit_df.height), seed=42))
            df = pl.concat(parts).sample(fraction=1.0, shuffle=True, seed=42)

        for row in df.to_dicts():
            self.broker.publish(self.topic, row)

        events: list[tuple[dict[str, Any], int | None]] = []
        for raw_event in self.broker.consume(self.topic, max_messages=num_events):
            truth = int(raw_event["is_fraud"]) if "is_fraud" in raw_event else None
            events.append((_row_to_api_payload(raw_event), truth))

        result = asyncio.run(
            self._run_async(events=events, concurrency=concurrency, delay_ms=delay_ms)
        )

        if report_output_path is not None:
            ensure_dir(report_output_path.parent)
            write_json(result.to_dict(), report_output_path)
            result.report_path = report_output_path

        logger.info("stream_simulation_completed", **result.to_dict())
        return result
