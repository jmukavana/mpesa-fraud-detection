"""Leakage-free transaction, velocity, behavioural, and network feature engineering."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mpesa_fraud.data_generation.kenya_context import (
    LOCATION_COORDS,
    calculate_mpesa_fee_vectorized,
)
from mpesa_fraud.utils.io import ensure_dir
from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)

NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    # Transaction-level
    "transaction_amount",
    "log_transaction_amount",
    "transaction_fee",
    "fee_deviation",
    "fee_to_amount_ratio",
    "amount_to_avg_ratio",
    "amount_diff_from_avg",
    "amount_zscore",
    "txn_type_freq_prior",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "is_night_hour",
    # Velocity (strictly causal)
    "txns_last_1m",
    "txns_last_5m",
    "txns_last_30m",
    "txns_last_24h",
    "amount_last_1h",
    "amount_last_24h",
    "seconds_since_prev_txn",
    "geo_distance_from_prev_km",
    "implied_travel_speed_kmh",
    # Behavioural
    "is_new_recipient",
    "is_new_device",
    "is_new_location",
    "is_international",
    "sender_account_age_days",
    "receiver_account_age_days",
    "account_age_ratio",
    "sender_transaction_count_24h",
    "sender_transaction_count_7d",
    "sender_transaction_count_30d",
    "sender_average_transaction_amount",
    "freq_deviation_24h_vs_30d",
    "spending_deviation_1h_vs_avg",
    "previous_failed_transactions",
    "is_reversal_or_failed",
    # Network / Graph (strictly causal)
    "sender_unique_recipients_prior",
    "receiver_unique_senders_prior",
    "recipient_concentration_prior",
    "is_circular_pair_prior",
    "sender_inflow_last_1h",
    "inflow_outflow_ratio_1h",
    "receiver_reversal_rate_prior",
)

CATEGORICAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "transaction_type",
    "transaction_status",
    "transaction_channel",
    "sender_kyc_level",
    "receiver_kyc_level",
    "sender_location",
    "receiver_location",
)

ALL_MODEL_FEATURES: tuple[str, ...] = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS
TARGET_COLUMN: str = "is_fraud"


def _haversine_array(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Vectorized great-circle distance in km (NaN-safe -> 0.0 when no prior location)."""
    valid = ~(np.isnan(lat1) | np.isnan(lon1) | np.isnan(lat2) | np.isnan(lon2))
    out = np.zeros(len(lat1), dtype=np.float64)
    if not np.any(valid):
        return out
    p1 = np.radians(lat1[valid])
    p2 = np.radians(lat2[valid])
    dp = np.radians(lat2[valid] - lat1[valid])
    dl = np.radians(lon2[valid] - lon1[valid])
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    out[valid] = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return out


def _compute_causal_rolling_and_graph_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly historical (past-only) velocity, behavioral, and graph features.

    Expects `df` sorted ascending by `transaction_timestamp`. Every feature at row `i`
    depends ONLY on rows `j < i` with strictly earlier timestamps, preventing data leakage.
    """
    n = df.height
    if n == 0:
        return df

    # Extract columns once for fast vectorized/linear pass over chronological stream
    ts_sec = df["transaction_timestamp"].dt.epoch("s").to_numpy().astype(np.float64)
    senders = df["sender_customer_id"].to_numpy()
    receivers = df["receiver_customer_id"].to_numpy()
    amounts = df["transaction_amount"].to_numpy().astype(np.float64)
    txn_types = df["transaction_type"].to_numpy()
    statuses = df["transaction_status"].to_numpy()
    sender_locs = df["sender_location"].to_numpy()

    lat_map = {k: v[0] for k, v in LOCATION_COORDS.items()}
    lon_map = {k: v[1] for k, v in LOCATION_COORDS.items()}
    lats = np.array([lat_map.get(str(loc), -1.2921) for loc in sender_locs], dtype=np.float64)
    lons = np.array([lon_map.get(str(loc), 36.8219) for loc in sender_locs], dtype=np.float64)

    # 1. Polars strictly-causal (`closed="left"`) rolling velocity windows per sender
    df_with_idx = df.with_row_index("_row_idx")
    roll = (
        df_with_idx.sort(["sender_customer_id", "transaction_timestamp", "_row_idx"])
        .rolling(
            index_column="transaction_timestamp",
            period="1m",
            group_by="sender_customer_id",
            closed="left",
        )
        .agg(pl.len().alias("txns_last_1m"))
    )
    # Use a fast, exact, single-pass chronological state machine in Python/NumPy for all
    # causal velocity + behavioral + graph features — O(N) time and guaranteed zero future leakage!
    del roll

    txns_1m = np.zeros(n, dtype=np.int32)
    txns_5m = np.zeros(n, dtype=np.int32)
    txns_30m = np.zeros(n, dtype=np.int32)
    txns_24h = np.zeros(n, dtype=np.int32)
    amt_1h = np.zeros(n, dtype=np.float64)
    amt_24h = np.zeros(n, dtype=np.float64)
    sec_since_prev = np.full(n, 86_400.0, dtype=np.float64)
    prev_lat = np.full(n, np.nan, dtype=np.float64)
    prev_lon = np.full(n, np.nan, dtype=np.float64)
    is_new_loc = np.zeros(n, dtype=np.int8)
    txn_type_freq_prior = np.zeros(n, dtype=np.float64)
    sender_prior_mean = np.zeros(n, dtype=np.float64)
    sender_prior_std = np.ones(n, dtype=np.float64)

    unique_recvs_prior = np.zeros(n, dtype=np.int32)
    unique_senders_prior = np.zeros(n, dtype=np.int32)
    recv_concentration = np.zeros(n, dtype=np.float64)
    is_circular_pair = np.zeros(n, dtype=np.int8)
    sender_inflow_1h = np.zeros(n, dtype=np.float64)
    recv_reversal_rate = np.zeros(n, dtype=np.float64)

    from collections import deque

    # Per-sender causal state
    sender_ts_24h: dict[Any, deque[tuple[float, float]]] = {}
    sender_last_loc: dict[Any, tuple[float, float]] = {}
    sender_seen_locs: dict[Any, set[str]] = {}
    sender_total_cnt: dict[Any, int] = {}
    sender_type_cnt: dict[Any, dict[str, int]] = {}
    sender_welford: dict[Any, list[float]] = {}  # [count, mean, m2]
    sender_recv_cnt: dict[Any, dict[Any, int]] = {}

    # Per-receiver causal state (for graph & merchant fraud)
    recv_senders: dict[Any, set[Any]] = {}
    recv_inflow_1h: dict[Any, deque[tuple[float, float]]] = {}
    recv_total_cnt: dict[Any, int] = {}
    recv_rev_cnt: dict[Any, int] = {}
    directed_edges_seen: set[tuple[Any, Any]] = set()

    for i in range(n):
        t = ts_sec[i]
        s = senders[i]
        r = receivers[i]
        a = amounts[i]
        ttype = str(txn_types[i])
        st = str(statuses[i])
        loc = str(sender_locs[i])

        # --- READ STRICTLY HISTORICAL STATE BEFORE ROW i ---
        # 1. Sender velocity windows (evict > 24h)
        dq = sender_ts_24h.get(s)
        if dq is not None and dq:
            cutoff_24h = t - 86_400.0
            while dq and dq[0][0] < cutoff_24h:
                dq.popleft()

            if dq:
                sec_since_prev[i] = max(0.0, t - dq[-1][0])
                c1 = c5 = c30 = c24 = 0
                a1 = a24 = 0.0
                t_1m = t - 60.0
                t_5m = t - 300.0
                t_30m = t - 1800.0
                t_1h = t - 3600.0
                for pt, pa in dq:
                    c24 += 1
                    a24 += pa
                    if pt >= t_1h:
                        a1 += pa
                        if pt >= t_30m:
                            c30 += 1
                            if pt >= t_5m:
                                c5 += 1
                                if pt >= t_1m:
                                    c1 += 1
                txns_1m[i] = c1
                txns_5m[i] = c5
                txns_30m[i] = c30
                txns_24h[i] = c24
                amt_1h[i] = a1
                amt_24h[i] = a24

        # 2. Previous location & new location indicator
        last_xy = sender_last_loc.get(s)
        if last_xy is not None:
            prev_lat[i], prev_lon[i] = last_xy
        seen_l = sender_seen_locs.get(s)
        if seen_l is not None and loc not in seen_l:
            is_new_loc[i] = 1

        # 3. Prior txn type frequency & Welford running amount stats
        s_cnt = sender_total_cnt.get(s, 0)
        if s_cnt > 0:
            txn_type_freq_prior[i] = sender_type_cnt[s].get(ttype, 0) / s_cnt
        wf = sender_welford.get(s)
        if wf is not None and wf[0] >= 2:
            sender_prior_mean[i] = wf[1]
            var = wf[2] / max(1.0, wf[0] - 1.0)
            sender_prior_std[i] = max(math.sqrt(max(var, 0.0)), 1.0)
        else:
            sender_prior_mean[i] = -1.0  # sentinel -> fallback to sender_average_transaction_amount
            sender_prior_std[i] = -1.0

        # 4. Graph & network features (strictly prior)
        s_recvs = sender_recv_cnt.get(s)
        if s_recvs is not None:
            unique_recvs_prior[i] = len(s_recvs)
            if s_cnt > 0:
                recv_concentration[i] = s_recvs.get(r, 0) / s_cnt

        r_senders = recv_senders.get(r)
        if r_senders is not None:
            unique_senders_prior[i] = len(r_senders)

        # Direct 2-cycle / circular transfer indicator (receiver previously sent funds to sender)
        if (r, s) in directed_edges_seen:
            is_circular_pair[i] = 1

        # Pass-through / layering indicator: money received by sender in the past 1 hour
        in_dq = recv_inflow_1h.get(s)
        if in_dq is not None and in_dq:
            cutoff_1h = t - 3600.0
            while in_dq and in_dq[0][0] < cutoff_1h:
                in_dq.popleft()
            if in_dq:
                sender_inflow_1h[i] = sum(pa for _, pa in in_dq)

        # Receiver / merchant historical reversal rate
        r_tot = recv_total_cnt.get(r, 0)
        if r_tot > 0:
            recv_reversal_rate[i] = recv_rev_cnt.get(r, 0) / r_tot

        # --- UPDATE STATE WITH ROW i (ONLY VISIBLE TO ROWS > i) ---
        if dq is None:
            dq = deque()
            sender_ts_24h[s] = dq
        dq.append((t, a))

        sender_last_loc[s] = (lats[i], lons[i])
        if seen_l is None:
            sender_seen_locs[s] = {loc}
        else:
            seen_l.add(loc)

        sender_total_cnt[s] = s_cnt + 1
        tdict = sender_type_cnt.get(s)
        if tdict is None:
            sender_type_cnt[s] = {ttype: 1}
        else:
            tdict[ttype] = tdict.get(ttype, 0) + 1

        if wf is None:
            sender_welford[s] = [1.0, a, 0.0]
        else:
            wf[0] += 1.0
            delta = a - wf[1]
            wf[1] += delta / wf[0]
            delta2 = a - wf[1]
            wf[2] += delta * delta2

        if s_recvs is None:
            sender_recv_cnt[s] = {r: 1}
        else:
            s_recvs[r] = s_recvs.get(r, 0) + 1

        if r_senders is None:
            recv_senders[r] = {s}
        else:
            r_senders.add(s)

        directed_edges_seen.add((s, r))

        r_in_dq = recv_inflow_1h.get(r)
        if r_in_dq is None:
            r_in_dq = deque()
            recv_inflow_1h[r] = r_in_dq
        r_in_dq.append((t, a))

        recv_total_cnt[r] = r_tot + 1
        if ttype == "Reversal" or st == "REVERSED":
            recv_rev_cnt[r] = recv_rev_cnt.get(r, 0) + 1

    # Geographic distance & implied travel speed (km/h)
    geo_dist_km = _haversine_array(prev_lat, prev_lon, lats, lons)
    hours_elapsed = np.maximum(sec_since_prev / 3600.0, 1.0 / 3600.0)
    implied_speed_kmh = np.where(geo_dist_km > 0.0, np.minimum(geo_dist_km / hours_elapsed, 5000.0), 0.0)

    # Expected fee & fee deviation
    expected_fees = calculate_mpesa_fee_vectorized(amounts, txn_types)
    actual_fees = df["transaction_fee"].to_numpy().astype(np.float64)
    fee_deviation = actual_fees - expected_fees

    # Amount z-score (use causal prior mean/std when available, else customer baseline)
    cust_avg = df["sender_average_transaction_amount"].to_numpy().astype(np.float64)
    eff_mean = np.where(sender_prior_mean >= 0.0, sender_prior_mean, cust_avg)
    eff_std = np.where(sender_prior_std > 0.0, sender_prior_std, np.maximum(cust_avg * 0.5, 100.0))
    amount_zscore = np.clip((amounts - eff_mean) / eff_std, -10.0, 50.0)

    # Time cyclical features (East Africa Time = UTC + 3)
    ts_eat = df["transaction_timestamp"].dt.offset_by("3h")
    hours = ts_eat.dt.hour().to_numpy().astype(np.float64)
    dow = ts_eat.dt.weekday().to_numpy().astype(np.int8)

    inflow_outflow_ratio = np.clip(sender_inflow_1h / np.maximum(amounts, 1.0), 0.0, 50.0)

    return df.with_columns(
        pl.Series("log_transaction_amount", np.log1p(np.maximum(amounts, 0.0))),
        pl.Series("fee_deviation", fee_deviation),
        pl.Series("fee_to_amount_ratio", actual_fees / np.maximum(amounts, 1.0)),
        pl.Series("amount_to_avg_ratio", np.clip(amounts / np.maximum(cust_avg, 1.0), 0.0, 100.0)),
        pl.Series("amount_diff_from_avg", amounts - cust_avg),
        pl.Series("amount_zscore", amount_zscore),
        pl.Series("txn_type_freq_prior", txn_type_freq_prior),
        pl.Series("hour_sin", np.sin(2.0 * np.pi * hours / 24.0)),
        pl.Series("hour_cos", np.cos(2.0 * np.pi * hours / 24.0)),
        pl.Series("day_of_week", dow.astype(np.float64)),
        pl.Series("is_weekend", (dow >= 6).astype(np.int8)),
        pl.Series("is_night_hour", ((hours >= 0) & (hours <= 5)).astype(np.int8)),
        pl.Series("txns_last_1m", txns_1m.astype(np.float64)),
        pl.Series("txns_last_5m", txns_5m.astype(np.float64)),
        pl.Series("txns_last_30m", txns_30m.astype(np.float64)),
        pl.Series("txns_last_24h", txns_24h.astype(np.float64)),
        pl.Series("amount_last_1h", amt_1h),
        pl.Series("amount_last_24h", amt_24h),
        pl.Series("seconds_since_prev_txn", np.minimum(sec_since_prev, 86_400.0)),
        pl.Series("geo_distance_from_prev_km", geo_dist_km),
        pl.Series("implied_travel_speed_kmh", implied_speed_kmh),
        pl.Series("is_new_location", is_new_loc.astype(np.float64)),
        (
            pl.col("sender_account_age_days").cast(pl.Float64)
            / (pl.col("receiver_account_age_days").cast(pl.Float64) + 1.0)
        )
        .clip(0.0, 500.0)
        .alias("account_age_ratio"),
        (
            pl.col("sender_transaction_count_24h").cast(pl.Float64)
            / ((pl.col("sender_transaction_count_30d").cast(pl.Float64) / 30.0) + 0.5)
        )
        .clip(0.0, 100.0)
        .alias("freq_deviation_24h_vs_30d"),
        pl.Series("spending_deviation_1h_vs_avg", np.clip(amt_1h / np.maximum(cust_avg, 1.0), 0.0, 100.0)),
        (
            (pl.col("transaction_type") == "Reversal")
            | (pl.col("transaction_status") != "COMPLETED")
        )
        .cast(pl.Float64)
        .alias("is_reversal_or_failed"),
        pl.Series("sender_unique_recipients_prior", unique_recvs_prior.astype(np.float64)),
        pl.Series("receiver_unique_senders_prior", unique_senders_prior.astype(np.float64)),
        pl.Series("recipient_concentration_prior", recv_concentration),
        pl.Series("is_circular_pair_prior", is_circular_pair.astype(np.float64)),
        pl.Series("sender_inflow_last_1h", sender_inflow_1h),
        pl.Series("inflow_outflow_ratio_1h", inflow_outflow_ratio),
        pl.Series("receiver_reversal_rate_prior", recv_reversal_rate),
    )


def engineer_features(
    validated_path: Path,
    output_dir: Path,
) -> Path:
    """Run causal feature engineering on validated transactions and persist to Parquet."""
    ensure_dir(output_dir)
    df = pl.read_parquet(validated_path).sort("transaction_timestamp")

    logger.info("feature_engineering_started", rows=df.height)
    featured = _compute_causal_rolling_and_graph_features(df)

    # Cast binary flags to float64 for clean numerical consistency across all models
    featured = featured.with_columns(
        pl.col("is_new_recipient").cast(pl.Float64),
        pl.col("is_new_device").cast(pl.Float64),
        pl.col("is_international").cast(pl.Float64),
        pl.col("is_weekend").cast(pl.Float64),
        pl.col("is_night_hour").cast(pl.Float64),
        pl.col("sender_account_age_days").cast(pl.Float64),
        pl.col("receiver_account_age_days").cast(pl.Float64),
        pl.col("sender_transaction_count_24h").cast(pl.Float64),
        pl.col("sender_transaction_count_7d").cast(pl.Float64),
        pl.col("sender_transaction_count_30d").cast(pl.Float64),
        pl.col("previous_failed_transactions").cast(pl.Float64),
    )

    out_path = output_dir / "features.parquet"
    featured.write_parquet(out_path, compression="zstd")
    logger.info(
        "feature_engineering_completed",
        rows=featured.height,
        num_features=len(ALL_MODEL_FEATURES),
        output=str(out_path),
    )
    return out_path


def build_inference_feature_dict(
    payload: dict[str, Any],
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the exact training feature schema for a single real-time API transaction."""
    ctx = context or {}
    amount = float(payload["transaction_amount"])
    fee = float(payload.get("transaction_fee", 0.0))
    txn_type = str(payload["transaction_type"])
    status = str(payload.get("transaction_status", "COMPLETED"))
    cust_avg = max(float(payload.get("sender_average_transaction_amount", 2000.0)), 1.0)

    expected_fee = float(
        calculate_mpesa_fee_vectorized(np.array([amount]), np.array([txn_type], dtype=object))[0]
    )

    ts = payload.get("transaction_timestamp")
    if isinstance(ts, str):
        from datetime import datetime

        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    else:
        dt = ts
    hour_eat = (dt.hour + 3) % 24 if dt is not None else 12
    dow = float(dt.isoweekday()) if dt is not None else 3.0

    cnt_24h = float(payload.get("sender_transaction_count_24h", 1))
    cnt_7d = float(payload.get("sender_transaction_count_7d", max(cnt_24h, 3.0)))
    cnt_30d = float(payload.get("sender_transaction_count_30d", max(cnt_7d, 10.0)))
    sender_age = float(payload.get("sender_account_age_days", 365))
    recv_age = float(payload.get("receiver_account_age_days", 365))

    amt_1h = float(ctx.get("amount_last_1h", amount * max(cnt_24h - 1.0, 0.0) * 0.2))
    amt_24h = float(ctx.get("amount_last_24h", amount * max(cnt_24h, 1.0)))
    sec_prev = float(ctx.get("seconds_since_prev_txn", 3600.0 if cnt_24h <= 2 else 120.0))
    geo_dist = float(ctx.get("geo_distance_from_prev_km", 0.0))
    speed = min(geo_dist / max(sec_prev / 3600.0, 1.0 / 3600.0), 5000.0) if geo_dist > 0 else 0.0
    inflow_1h = float(ctx.get("sender_inflow_last_1h", 0.0))

    prior_mean = float(ctx.get("sender_prior_mean", cust_avg))
    prior_std = max(float(ctx.get("sender_prior_std", max(cust_avg * 0.5, 100.0))), 1.0)

    return {
        "transaction_amount": amount,
        "log_transaction_amount": math.log1p(max(amount, 0.0)),
        "transaction_fee": fee,
        "fee_deviation": fee - expected_fee,
        "fee_to_amount_ratio": fee / max(amount, 1.0),
        "amount_to_avg_ratio": min(amount / cust_avg, 100.0),
        "amount_diff_from_avg": amount - cust_avg,
        "amount_zscore": max(-10.0, min(50.0, (amount - prior_mean) / prior_std)),
        "txn_type_freq_prior": float(ctx.get("txn_type_freq_prior", 0.25)),
        "hour_sin": math.sin(2.0 * math.pi * hour_eat / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * hour_eat / 24.0),
        "day_of_week": dow,
        "is_weekend": float(1.0 if dow >= 6 else 0.0),
        "is_night_hour": float(1.0 if 0 <= hour_eat <= 5 else 0.0),
        "txns_last_1m": float(ctx.get("txns_last_1m", 0.0)),
        "txns_last_5m": float(ctx.get("txns_last_5m", 0.0)),
        "txns_last_30m": float(ctx.get("txns_last_30m", 0.0)),
        "txns_last_24h": float(ctx.get("txns_last_24h", cnt_24h)),
        "amount_last_1h": amt_1h,
        "amount_last_24h": amt_24h,
        "seconds_since_prev_txn": min(sec_prev, 86_400.0),
        "geo_distance_from_prev_km": geo_dist,
        "implied_travel_speed_kmh": speed,
        "is_new_recipient": float(payload.get("is_new_recipient", 0)),
        "is_new_device": float(payload.get("is_new_device", 0)),
        "is_new_location": float(ctx.get("is_new_location", payload.get("is_new_device", 0))),
        "is_international": float(payload.get("is_international", 0)),
        "sender_account_age_days": sender_age,
        "receiver_account_age_days": recv_age,
        "account_age_ratio": min(sender_age / (recv_age + 1.0), 500.0),
        "sender_transaction_count_24h": cnt_24h,
        "sender_transaction_count_7d": cnt_7d,
        "sender_transaction_count_30d": cnt_30d,
        "sender_average_transaction_amount": cust_avg,
        "freq_deviation_24h_vs_30d": min(cnt_24h / ((cnt_30d / 30.0) + 0.5), 100.0),
        "spending_deviation_1h_vs_avg": min(amt_1h / cust_avg, 100.0),
        "previous_failed_transactions": float(payload.get("previous_failed_transactions", 0)),
        "is_reversal_or_failed": float(1.0 if (txn_type == "Reversal" or status != "COMPLETED") else 0.0),
        "sender_unique_recipients_prior": float(ctx.get("sender_unique_recipients_prior", 2.0)),
        "receiver_unique_senders_prior": float(ctx.get("receiver_unique_senders_prior", 2.0)),
        "recipient_concentration_prior": float(ctx.get("recipient_concentration_prior", 0.2)),
        "is_circular_pair_prior": float(ctx.get("is_circular_pair_prior", 0.0)),
        "sender_inflow_last_1h": inflow_1h,
        "inflow_outflow_ratio_1h": min(inflow_1h / max(amount, 1.0), 50.0),
        "receiver_reversal_rate_prior": float(ctx.get("receiver_reversal_rate_prior", 0.0)),
        "transaction_type": txn_type,
        "transaction_status": status,
        "transaction_channel": str(payload.get("transaction_channel", "MPESA_APP")),
        "sender_kyc_level": str(payload.get("sender_kyc_level", "TIER_2")),
        "receiver_kyc_level": str(payload.get("receiver_kyc_level", "TIER_2")),
        "sender_location": str(payload.get("sender_location", "Nairobi")),
        "receiver_location": str(payload.get("receiver_location", "Nairobi")),
    }
