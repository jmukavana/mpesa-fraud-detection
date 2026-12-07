"""Chunked synthetic Kenyan M-Pesa transaction dataset generator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from mpesa_fraud.config.schemas import DataConfig
from mpesa_fraud.data_generation.entities import EntityPool, build_entity_pool
from mpesa_fraud.data_generation.fraud_scenarios import generate_scenario_sequences
from mpesa_fraud.data_generation.kenya_context import (
    CHANNEL_WEIGHTS,
    HOURLY_ACTIVITY_WEIGHTS,
    LOCATION_NAMES,
    LOCATION_WEIGHTS,
    TRANSACTION_CHANNELS,
    calculate_mpesa_fee_vectorized,
    generate_mpesa_references,
)
from mpesa_fraud.utils.io import ensure_dir, write_json
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)

TRANSACTION_COLUMNS: tuple[str, ...] = (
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
    "is_fraud",
)


@dataclass
class GenerationResult:
    """Summary metadata from a synthetic dataset generation run."""

    transactions_path: Path
    scenario_labels_path: Path
    metadata_path: Path
    num_transactions: int
    num_fraud: int
    fraud_rate: float
    scenario_counts: dict[str, int]


class MpesaTransactionGenerator:
    """Configurable, reproducible, chunked synthetic M-Pesa transaction generator."""

    def __init__(self, config: DataConfig, output_dir: Path | None = None) -> None:
        self.config = config
        self.output_dir = ensure_dir(output_dir or Path(config.paths.raw_dir))

    def _sample_legitimate_chunk(
        self,
        *,
        entities: EntityPool,
        count: int,
        start_dt: datetime,
        end_dt: datetime,
        rng: np.random.Generator,
        id_offset: int,
    ) -> pl.DataFrame:
        """Vectorized generation of normal Kenyan M-Pesa transactions."""
        nc = entities.num_customers
        nm = entities.num_merchants

        sender_idx = rng.integers(0, nc, size=count, dtype=np.int32)

        # Transaction types
        type_names = list(self.config.transaction_types.keys())
        type_weights = np.array([self.config.transaction_types[t].weight for t in type_names], dtype=np.float64)
        type_weights = type_weights / type_weights.sum()
        txn_types = rng.choice(type_names, size=count, p=type_weights)

        # Transaction amounts blended from customer baseline and transaction-type scale
        cust_base = entities.customer_avg_amount[sender_idx]
        amounts = np.empty(count, dtype=np.float64)
        for tname, spec in self.config.transaction_types.items():
            mask = txn_types == tname
            n_mask = int(mask.sum())
            if n_mask == 0:
                continue
            type_draw = np.exp(rng.normal(np.log(spec.mean_amount_kes), spec.std_log, size=n_mask))
            blended = 0.55 * type_draw + 0.45 * cust_base[mask] * rng.lognormal(0.0, 0.35, size=n_mask)
            amounts[mask] = np.clip(
                blended,
                self.config.generation.min_transaction_amount_kes,
                min(spec.max_amount_kes, self.config.generation.max_transaction_amount_kes),
            )
        amounts = np.round(amounts, 2)
        fees = calculate_mpesa_fee_vectorized(amounts, txn_types)

        # Receivers: merchant for Buy Goods / PayBill / Airtime; customer otherwise
        is_merchant_txn = np.isin(txn_types, ["Buy Goods", "PayBill", "Airtime Purchase"])
        is_new_recipient = (rng.random(count) < 0.22).astype(np.int8)

        recv_cust_idx = np.empty(count, dtype=np.int32)
        fav_slot = rng.integers(0, entities.customer_frequent_recipients.shape[1], size=count)
        fav_recvs = entities.customer_frequent_recipients[sender_idx, fav_slot]
        rand_recvs = rng.integers(0, nc, size=count, dtype=np.int32)
        rand_recvs = np.where(rand_recvs == sender_idx, (rand_recvs + 1) % nc, rand_recvs)
        recv_cust_idx = np.where(is_new_recipient == 1, rand_recvs, fav_recvs)

        recv_merch_idx = rng.integers(0, nm, size=count, dtype=np.int32)

        receiver_ids = np.where(
            is_merchant_txn,
            entities.merchant_ids[recv_merch_idx],
            entities.customer_ids[recv_cust_idx],
        )
        receiver_phones = np.where(
            is_merchant_txn,
            entities.merchant_phones[recv_merch_idx],
            entities.customer_phones[recv_cust_idx],
        )
        receiver_devices = np.where(
            is_merchant_txn,
            entities.merchant_devices[recv_merch_idx],
            entities.customer_devices[recv_cust_idx],
        )
        receiver_locations = np.where(
            is_merchant_txn,
            entities.merchant_locations[recv_merch_idx],
            entities.customer_locations[recv_cust_idx],
        )
        receiver_ages = np.where(
            is_merchant_txn,
            entities.merchant_account_age_days[recv_merch_idx],
            entities.customer_account_age_days[recv_cust_idx],
        ).astype(np.int32)
        receiver_kycs = np.where(
            is_merchant_txn,
            entities.merchant_kyc_levels[recv_merch_idx],
            entities.customer_kyc_levels[recv_cust_idx],
        )

        # Realistic Kenyan daytime-weighted timestamps
        total_days = max(1, int((end_dt - start_dt).total_seconds() // 86400))
        day_offsets = rng.integers(0, total_days, size=count)
        hour_offsets = rng.choice(np.arange(24), size=count, p=HOURLY_ACTIVITY_WEIGHTS)
        sec_in_hour = rng.integers(0, 3600, size=count)
        ts_epochs = start_dt.timestamp() + day_offsets * 86400.0 + hour_offsets * 3600.0 + sec_in_hour
        ts_epochs = np.clip(ts_epochs, start_dt.timestamp(), end_dt.timestamp())

        # Historical activity counters aligned to customer daily rate
        daily = entities.customer_daily_rate[sender_idx]
        cnt_24h = rng.poisson(lam=daily).astype(np.int32)
        cnt_7d = cnt_24h + rng.poisson(lam=daily * 6.0).astype(np.int32)
        cnt_30d = cnt_7d + rng.poisson(lam=daily * 23.0).astype(np.int32)

        # Device / location stability for normal users
        is_new_device = (rng.random(count) < 0.025).astype(np.int8)
        sender_devices = np.where(
            is_new_device == 1,
            np.array([f"DEV_NEW_{x:07d}" for x in rng.integers(1_000_000, 9_999_999, size=count)], dtype=object),
            entities.customer_devices[sender_idx],
        )
        loc_changed = rng.random(count) < 0.04
        sender_locations = np.where(
            loc_changed,
            rng.choice(LOCATION_NAMES, size=count, p=LOCATION_WEIGHTS),
            entities.customer_locations[sender_idx],
        )

        # Status, failures, international flag, channel
        status = np.where(
            txn_types == "Reversal",
            "REVERSED",
            np.where(rng.random(count) < 0.018, "FAILED", "COMPLETED"),
        )
        prev_failed = rng.choice([0, 1, 2], size=count, p=[0.90, 0.08, 0.02]).astype(np.int32)
        is_international = (rng.random(count) < 0.012).astype(np.int8)
        channels = rng.choice(TRANSACTION_CHANNELS, size=count, p=CHANNEL_WEIGHTS)

        txn_ids = [f"TXN_{i:010d}" for i in range(id_offset, id_offset + count)]
        txn_refs = generate_mpesa_references(rng, count).tolist()

        return pl.DataFrame(
            {
                "transaction_id": txn_ids,
                "transaction_reference": txn_refs,
                "sender_phone": entities.customer_phones[sender_idx].tolist(),
                "receiver_phone": receiver_phones.tolist(),
                "sender_customer_id": entities.customer_ids[sender_idx].tolist(),
                "receiver_customer_id": receiver_ids.tolist(),
                "transaction_type": txn_types.tolist(),
                "transaction_amount": amounts,
                "transaction_fee": fees,
                "transaction_status": status.tolist(),
                "transaction_timestamp": pl.from_epoch(
                    pl.Series((ts_epochs * 1_000_000).astype(np.int64)), time_unit="us"
                ).dt.replace_time_zone("UTC"),
                "sender_account_age_days": entities.customer_account_age_days[sender_idx].astype(np.int32),
                "receiver_account_age_days": receiver_ages,
                "sender_transaction_count_24h": cnt_24h,
                "sender_transaction_count_7d": cnt_7d,
                "sender_transaction_count_30d": cnt_30d,
                "sender_average_transaction_amount": entities.customer_avg_amount[sender_idx].astype(np.float64),
                "sender_device_id": sender_devices.tolist(),
                "receiver_device_id": receiver_devices.tolist(),
                "device_ip": entities.customer_ips[sender_idx].tolist(),
                "sender_location": sender_locations.tolist(),
                "receiver_location": receiver_locations.tolist(),
                "sender_kyc_level": entities.customer_kyc_levels[sender_idx].tolist(),
                "receiver_kyc_level": receiver_kycs.tolist(),
                "is_international": is_international,
                "is_new_device": is_new_device,
                "is_new_recipient": is_new_recipient,
                "previous_failed_transactions": prev_failed,
                "transaction_channel": channels.tolist(),
                "is_fraud": np.zeros(count, dtype=np.int8),
                "scenario_label": ["legitimate"] * count,
            }
        )

    def generate(
        self,
        num_transactions: int | None = None,
        seed: int | None = None,
        chunk_size: int | None = None,
    ) -> GenerationResult:
        """Generate the full synthetic M-Pesa transaction dataset and separate scenario labels."""
        total_txns = num_transactions or self.config.generation.num_transactions
        effective_seed = self.config.seed if seed is None else seed
        effective_chunk = chunk_size or self.config.generation.chunk_size

        rng = np.random.default_rng(effective_seed)

        # Scale entity pool proportionally for small test runs while preserving defaults for >=100k
        num_customers = min(self.config.generation.num_customers, max(200, total_txns // 5))
        num_merchants = min(self.config.generation.num_merchants, max(50, total_txns // 40))

        logger.info(
            "generation_started",
            num_transactions=total_txns,
            chunk_size=effective_chunk,
            num_customers=num_customers,
            num_merchants=num_merchants,
            seed=effective_seed,
        )

        entities = build_entity_pool(
            num_customers=num_customers,
            num_merchants=num_merchants,
            seed=effective_seed,
        )

        target_fraud = max(1, int(round(total_txns * self.config.fraud_simulation.target_fraud_rate)))
        target_benign_anom = int(round(total_txns * self.config.fraud_simulation.benign_anomaly_rate))
        normal_count = max(0, total_txns - target_fraud - target_benign_anom)

        start_dt = self.config.generation.start_date
        end_dt = self.config.generation.end_date
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=UTC)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=UTC)

        # Clean previous chunk files in output_dir
        for old in self.output_dir.glob("chunk_*.parquet"):
            old.unlink()

        chunk_paths: list[Path] = []
        id_cursor = 1
        chunk_idx = 0

        # 1. Generate normal transactions in memory-safe chunks
        remaining_normal = normal_count
        while remaining_normal > 0:
            batch_n = min(effective_chunk, remaining_normal)
            df_chunk = self._sample_legitimate_chunk(
                entities=entities,
                count=batch_n,
                start_dt=start_dt,
                end_dt=end_dt,
                rng=rng,
                id_offset=id_cursor,
            )
            cpath = self.output_dir / f"chunk_{chunk_idx:04d}.parquet"
            df_chunk.write_parquet(cpath, compression="zstd")
            chunk_paths.append(cpath)
            id_cursor += batch_n
            remaining_normal -= batch_n
            chunk_idx += 1

        # 2. Generate sequence-level fraud + benign anomaly transactions
        scen_cols = generate_scenario_sequences(
            entities=entities,
            target_fraud_txns=target_fraud,
            target_benign_anomaly_txns=target_benign_anom,
            scenario_weights=self.config.fraud_simulation.scenario_weights,
            start_dt=start_dt,
            end_dt=end_dt,
            max_amount_kes=self.config.generation.max_transaction_amount_kes,
            rng=rng,
            id_offset=id_cursor,
        )
        if scen_cols:
            ts_us = (scen_cols["transaction_timestamp"].astype(np.float64) * 1_000_000).astype(np.int64)
            df_scen = pl.DataFrame(
                {
                    "transaction_id": scen_cols["transaction_id"].tolist(),
                    "transaction_reference": scen_cols["transaction_reference"].tolist(),
                    "sender_phone": scen_cols["sender_phone"].tolist(),
                    "receiver_phone": scen_cols["receiver_phone"].tolist(),
                    "sender_customer_id": scen_cols["sender_customer_id"].tolist(),
                    "receiver_customer_id": scen_cols["receiver_customer_id"].tolist(),
                    "transaction_type": scen_cols["transaction_type"].tolist(),
                    "transaction_amount": scen_cols["transaction_amount"].astype(np.float64),
                    "transaction_fee": scen_cols["transaction_fee"].astype(np.float64),
                    "transaction_status": scen_cols["transaction_status"].tolist(),
                    "transaction_timestamp": pl.from_epoch(pl.Series(ts_us), time_unit="us").dt.replace_time_zone("UTC"),
                    "sender_account_age_days": scen_cols["sender_account_age_days"].astype(np.int32),
                    "receiver_account_age_days": scen_cols["receiver_account_age_days"].astype(np.int32),
                    "sender_transaction_count_24h": scen_cols["sender_transaction_count_24h"].astype(np.int32),
                    "sender_transaction_count_7d": scen_cols["sender_transaction_count_7d"].astype(np.int32),
                    "sender_transaction_count_30d": scen_cols["sender_transaction_count_30d"].astype(np.int32),
                    "sender_average_transaction_amount": scen_cols["sender_average_transaction_amount"].astype(np.float64),
                    "sender_device_id": scen_cols["sender_device_id"].tolist(),
                    "receiver_device_id": scen_cols["receiver_device_id"].tolist(),
                    "device_ip": scen_cols["device_ip"].tolist(),
                    "sender_location": scen_cols["sender_location"].tolist(),
                    "receiver_location": scen_cols["receiver_location"].tolist(),
                    "sender_kyc_level": scen_cols["sender_kyc_level"].tolist(),
                    "receiver_kyc_level": scen_cols["receiver_kyc_level"].tolist(),
                    "is_international": scen_cols["is_international"].astype(np.int8),
                    "is_new_device": scen_cols["is_new_device"].astype(np.int8),
                    "is_new_recipient": scen_cols["is_new_recipient"].astype(np.int8),
                    "previous_failed_transactions": scen_cols["previous_failed_transactions"].astype(np.int32),
                    "transaction_channel": scen_cols["transaction_channel"].tolist(),
                    "is_fraud": scen_cols["is_fraud"].astype(np.int8),
                    "scenario_label": scen_cols["scenario_label"].tolist(),
                }
            )
            spath = self.output_dir / f"chunk_{chunk_idx:04d}.parquet"
            df_scen.write_parquet(spath, compression="zstd")
            chunk_paths.append(spath)

        # 3. Combine, chronologically sort, and separate scenario labels from model input table
        combined = pl.concat([pl.scan_parquet(p) for p in chunk_paths]).sort("transaction_timestamp").collect()

        transactions_path = self.output_dir / "transactions.parquet"
        scenario_labels_path = self.output_dir / "scenario_labels.parquet"

        combined.select(list(TRANSACTION_COLUMNS)).write_parquet(transactions_path, compression="zstd")
        combined.select(["transaction_id", "is_fraud", "scenario_label"]).write_parquet(
            scenario_labels_path, compression="zstd"
        )

        # Clean intermediate chunk files once consolidated
        for p in chunk_paths:
            p.unlink(missing_ok=True)

        num_rows = combined.height
        num_fraud = int(combined["is_fraud"].sum())
        fraud_rate = num_fraud / max(1, num_rows)
        scenario_vc = (
            combined.group_by("scenario_label")
            .len()
            .sort("len", descending=True)
            .to_dicts()
        )
        scenario_counts = {str(r["scenario_label"]): int(r["len"]) for r in scenario_vc}

        metadata_path = self.output_dir / "generation_metadata.json"
        write_json(
            {
                "seed": effective_seed,
                "num_transactions": num_rows,
                "num_fraud": num_fraud,
                "fraud_rate": round(fraud_rate, 6),
                "scenario_counts": scenario_counts,
                "transactions_path": str(transactions_path),
                "scenario_labels_path": str(scenario_labels_path),
            },
            metadata_path,
        )

        logger.info(
            "generation_completed",
            num_transactions=num_rows,
            num_fraud=num_fraud,
            fraud_rate=round(fraud_rate, 4),
            output=str(transactions_path),
        )

        return GenerationResult(
            transactions_path=transactions_path,
            scenario_labels_path=scenario_labels_path,
            metadata_path=metadata_path,
            num_transactions=num_rows,
            num_fraud=num_fraud,
            fraud_rate=fraud_rate,
            scenario_counts=scenario_counts,
        )
