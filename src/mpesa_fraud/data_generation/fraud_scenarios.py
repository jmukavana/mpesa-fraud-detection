"""Sequence-level fraud and benign-anomaly simulation engine for M-Pesa transactions."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from mpesa_fraud.data_generation.entities import EntityPool
from mpesa_fraud.data_generation.kenya_context import (
    calculate_mpesa_fee_vectorized,
    generate_mpesa_references,
    get_distant_locations,
)

FRAUD_SCENARIO_NAMES: tuple[str, ...] = (
    "account_takeover",
    "sim_swap",
    "rapid_transaction",
    "money_laundering",
    "social_engineering",
    "merchant_fraud",
    "unusual_geo",
    "velocity_attack",
)


def _make_record(
    *,
    txn_id: str,
    txn_ref: str,
    sender_idx: int,
    receiver_id: str,
    receiver_phone: str,
    receiver_device: str,
    receiver_location: str,
    receiver_age: int,
    receiver_kyc: str,
    entities: EntityPool,
    txn_type: str,
    amount: float,
    status: str,
    ts_epoch: float,
    cnt_24h: int,
    cnt_7d: int,
    cnt_30d: int,
    sender_device: str,
    device_ip: str,
    sender_location: str,
    is_international: int,
    is_new_device: int,
    is_new_recipient: int,
    prev_failed: int,
    channel: str,
    is_fraud: int,
    scenario: str,
) -> dict[str, Any]:
    return {
        "transaction_id": txn_id,
        "transaction_reference": txn_ref,
        "sender_phone": str(entities.customer_phones[sender_idx]),
        "receiver_phone": receiver_phone,
        "sender_customer_id": str(entities.customer_ids[sender_idx]),
        "receiver_customer_id": receiver_id,
        "transaction_type": txn_type,
        "transaction_amount": round(float(amount), 2),
        "transaction_fee": 0.0,  # filled vectorized after batch assembly
        "transaction_status": status,
        "transaction_timestamp": float(ts_epoch),
        "sender_account_age_days": int(entities.customer_account_age_days[sender_idx]),
        "receiver_account_age_days": int(receiver_age),
        "sender_transaction_count_24h": int(cnt_24h),
        "sender_transaction_count_7d": int(cnt_7d),
        "sender_transaction_count_30d": int(cnt_30d),
        "sender_average_transaction_amount": float(entities.customer_avg_amount[sender_idx]),
        "sender_device_id": sender_device,
        "receiver_device_id": receiver_device,
        "device_ip": device_ip,
        "sender_location": sender_location,
        "receiver_location": receiver_location,
        "sender_kyc_level": str(entities.customer_kyc_levels[sender_idx]),
        "receiver_kyc_level": receiver_kyc,
        "is_international": int(is_international),
        "is_new_device": int(is_new_device),
        "is_new_recipient": int(is_new_recipient),
        "previous_failed_transactions": int(prev_failed),
        "transaction_channel": channel,
        "is_fraud": int(is_fraud),
        "scenario_label": scenario,
    }


def generate_scenario_sequences(
    *,
    entities: EntityPool,
    target_fraud_txns: int,
    target_benign_anomaly_txns: int,
    scenario_weights: dict[str, float],
    start_dt: datetime,
    end_dt: datetime,
    max_amount_kes: float,
    rng: np.random.Generator,
    id_offset: int,
) -> dict[str, np.ndarray]:
    """Generate customer- and sequence-level fraud scenarios plus benign anomalies."""
    start_ts = start_dt.timestamp()
    end_ts = end_dt.timestamp()
    span_sec = max(end_ts - start_ts - 7200.0, 3600.0)

    records: list[dict[str, Any]] = []
    next_id = id_offset

    # Pre-allocate references generously
    est_total = int((target_fraud_txns + target_benign_anomaly_txns) * 1.35) + 512
    refs = generate_mpesa_references(rng, est_total)
    ref_ptr = 0

    def next_ids() -> tuple[str, str]:
        nonlocal next_id, ref_ptr
        tid = f"TXN_{next_id:010d}"
        next_id += 1
        if ref_ptr >= len(refs):
            ref = f"UF{rng.integers(10_000_000, 99_999_999)}"
        else:
            ref = str(refs[ref_ptr])
            ref_ptr += 1
        return tid, ref

    def cust_recv(idx: int) -> tuple[str, str, str, str, int, str]:
        return (
            str(entities.customer_ids[idx]),
            str(entities.customer_phones[idx]),
            str(entities.customer_devices[idx]),
            str(entities.customer_locations[idx]),
            int(entities.customer_account_age_days[idx]),
            str(entities.customer_kyc_levels[idx]),
        )

    def merch_recv(idx: int) -> tuple[str, str, str, str, int, str]:
        return (
            str(entities.merchant_ids[idx]),
            str(entities.merchant_phones[idx]),
            str(entities.merchant_devices[idx]),
            str(entities.merchant_locations[idx]),
            int(entities.merchant_account_age_days[idx]),
            str(entities.merchant_kyc_levels[idx]),
        )

    nc = entities.num_customers
    nm = entities.num_merchants

    # Allocate exact target fraud transaction counts per scenario
    scenario_counts: dict[str, int] = {}
    assigned = 0
    ordered_scenarios = list(scenario_weights.keys())
    for i, sc in enumerate(ordered_scenarios):
        if i == len(ordered_scenarios) - 1:
            scenario_counts[sc] = max(0, target_fraud_txns - assigned)
        else:
            cnt = int(round(target_fraud_txns * scenario_weights[sc]))
            scenario_counts[sc] = cnt
            assigned += cnt

    # 1. Account Takeover: new device + distant location + burst of high-value transfers
    rem = scenario_counts.get("account_takeover", 0)
    while rem > 0:
        burst = min(rem, int(rng.integers(2, 6)))
        victim = int(rng.integers(0, nc))
        home_loc = str(entities.customer_locations[victim])
        att_loc = str(rng.choice(get_distant_locations(home_loc)))
        att_dev = f"DEV_ATO_{rng.integers(100_000, 999_999)}"
        att_ip = f"197.{rng.integers(10, 240)}.{rng.integers(1, 250)}.{rng.integers(1, 250)}"
        t0 = start_ts + rng.random() * span_sec
        base_avg = float(entities.customer_avg_amount[victim])
        for step in range(burst):
            mule = int(rng.integers(0, nc))
            if mule == victim:
                mule = (mule + 1) % nc
            rid, rph, rdev, rloc, rage, rkyc = cust_recv(mule)
            amt = min(max_amount_kes, base_avg * rng.uniform(3.5, 11.0) + rng.uniform(8000, 35000))
            tid, tref = next_ids()
            records.append(
                _make_record(
                    txn_id=tid, txn_ref=tref, sender_idx=victim,
                    receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                    receiver_location=rloc, receiver_age=rage, receiver_kyc=rkyc,
                    entities=entities,
                    txn_type=str(rng.choice(["Send Money", "Withdraw Cash", "Bank Transfer"], p=[0.5, 0.3, 0.2])),
                    amount=amt, status="COMPLETED",
                    ts_epoch=t0 + step * rng.uniform(35.0, 240.0),
                    cnt_24h=int(rng.integers(4, 14)) + step,
                    cnt_7d=int(rng.integers(8, 25)) + step,
                    cnt_30d=int(rng.integers(15, 50)) + step,
                    sender_device=att_dev, device_ip=att_ip, sender_location=att_loc,
                    is_international=int(rng.random() < 0.25),
                    is_new_device=1, is_new_recipient=1,
                    prev_failed=int(rng.integers(1, 5)),
                    channel=str(rng.choice(["MPESA_APP", "USSD_334"])),
                    is_fraud=1, scenario="account_takeover",
                )
            )
        rem -= burst

    # 2. SIM Swap Fraud: recent SIM/device change + failed checks + rapid cash-out drain
    rem = scenario_counts.get("sim_swap", 0)
    while rem > 0:
        burst = min(rem, int(rng.integers(3, 6)))
        victim = int(rng.integers(0, nc))
        new_dev = f"DEV_SIM_{rng.integers(100_000, 999_999)}"
        new_ip = f"102.{rng.integers(10, 240)}.{rng.integers(1, 250)}.{rng.integers(1, 250)}"
        t0 = start_ts + rng.random() * span_sec
        base_avg = float(entities.customer_avg_amount[victim])
        loc = str(entities.customer_locations[victim])
        if rng.random() < 0.65:
            loc = str(rng.choice(get_distant_locations(loc, min_distance_km=120.0)))
        for step in range(burst):
            mule = int(rng.integers(0, nc))
            if mule == victim:
                mule = (mule + 1) % nc
            rid, rph, rdev, rloc, rage, rkyc = cust_recv(mule)
            amt = min(max_amount_kes, base_avg * rng.uniform(4.0, 12.0) + rng.uniform(10000, 45000))
            tid, tref = next_ids()
            records.append(
                _make_record(
                    txn_id=tid, txn_ref=tref, sender_idx=victim,
                    receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                    receiver_location=rloc, receiver_age=rage, receiver_kyc=rkyc,
                    entities=entities,
                    txn_type=str(rng.choice(["Withdraw Cash", "Send Money", "Bank Transfer"], p=[0.45, 0.40, 0.15])),
                    amount=amt, status="COMPLETED",
                    ts_epoch=t0 + step * rng.uniform(15.0, 120.0),
                    cnt_24h=int(rng.integers(5, 16)) + step,
                    cnt_7d=int(rng.integers(10, 30)) + step,
                    cnt_30d=int(rng.integers(18, 60)) + step,
                    sender_device=new_dev, device_ip=new_ip, sender_location=loc,
                    is_international=0, is_new_device=1, is_new_recipient=1,
                    prev_failed=int(rng.integers(2, 6)),
                    channel=str(rng.choice(["STK_MENU", "USSD_334", "MPESA_APP"])),
                    is_fraud=1, scenario="sim_swap",
                )
            )
        rem -= burst

    # 3. Rapid Transaction Fraud: burst of transactions in seconds to repeated recipients
    rem = scenario_counts.get("rapid_transaction", 0)
    while rem > 0:
        burst = min(rem, int(rng.integers(4, 9)))
        sender = int(rng.integers(0, nc))
        target = int(rng.integers(0, nc))
        if target == sender:
            target = (target + 1) % nc
        rid, rph, rdev, rloc, rage, rkyc = cust_recv(target)
        t0 = start_ts + rng.random() * span_sec
        base_avg = float(entities.customer_avg_amount[sender])
        for step in range(burst):
            amt = min(max_amount_kes, base_avg * rng.uniform(1.5, 4.5) + rng.uniform(1500, 12000))
            tid, tref = next_ids()
            records.append(
                _make_record(
                    txn_id=tid, txn_ref=tref, sender_idx=sender,
                    receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                    receiver_location=rloc, receiver_age=rage, receiver_kyc=rkyc,
                    entities=entities,
                    txn_type=str(rng.choice(["Send Money", "Buy Goods", "PayBill"], p=[0.6, 0.25, 0.15])),
                    amount=amt, status="COMPLETED",
                    ts_epoch=t0 + step * rng.uniform(5.0, 28.0),
                    cnt_24h=int(rng.integers(8, 22)) + step,
                    cnt_7d=int(rng.integers(15, 45)) + step,
                    cnt_30d=int(rng.integers(25, 80)) + step,
                    sender_device=str(entities.customer_devices[sender]),
                    device_ip=str(entities.customer_ips[sender]),
                    sender_location=str(entities.customer_locations[sender]),
                    is_international=0,
                    is_new_device=int(rng.random() < 0.30),
                    is_new_recipient=int(step == 0),
                    prev_failed=int(rng.integers(0, 3)),
                    channel=str(rng.choice(["MPESA_APP", "API_B2C", "STK_MENU"])),
                    is_fraud=1, scenario="rapid_transaction",
                )
            )
        rem -= burst

    # 4. Money Laundering-like Patterns: structured sub-threshold hops + circular A->B->C->A
    rem = scenario_counts.get("money_laundering", 0)
    while rem > 0:
        ring_len = min(rem, int(rng.integers(3, 6)))
        if ring_len < 3:
            ring_len = rem
        ring = rng.choice(nc, size=max(ring_len, 3), replace=False)
        t0 = start_ts + rng.random() * span_sec
        structured_amt = float(rng.uniform(42_000.0, 68_500.0))  # Just below 70k reporting attention band
        for step in range(ring_len):
            s_idx = int(ring[step % len(ring)])
            r_idx = int(ring[(step + 1) % len(ring)])
            rid, rph, rdev, rloc, rage, rkyc = cust_recv(r_idx)
            amt = min(max_amount_kes, structured_amt * rng.uniform(0.95, 1.00))
            tid, tref = next_ids()
            records.append(
                _make_record(
                    txn_id=tid, txn_ref=tref, sender_idx=s_idx,
                    receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                    receiver_location=rloc, receiver_age=rage, receiver_kyc=rkyc,
                    entities=entities,
                    txn_type=str(rng.choice(["Send Money", "Bank Transfer", "Deposit"], p=[0.65, 0.25, 0.10])),
                    amount=amt, status="COMPLETED",
                    ts_epoch=t0 + step * rng.uniform(45.0, 360.0),
                    cnt_24h=int(rng.integers(6, 18)) + step,
                    cnt_7d=int(rng.integers(14, 40)) + step,
                    cnt_30d=int(rng.integers(30, 90)) + step,
                    sender_device=str(entities.customer_devices[s_idx]),
                    device_ip=str(entities.customer_ips[s_idx]),
                    sender_location=str(entities.customer_locations[s_idx]),
                    is_international=int(rng.random() < 0.20),
                    is_new_device=int(rng.random() < 0.25),
                    is_new_recipient=1,
                    prev_failed=int(rng.integers(0, 2)),
                    channel=str(rng.choice(["MPESA_APP", "API_B2C"])),
                    is_fraud=1, scenario="money_laundering",
                )
            )
        rem -= ring_len

    # 5. Social Engineering: victim's own device/location, new recipient, sharp amount deviation
    rem = scenario_counts.get("social_engineering", 0)
    while rem > 0:
        burst = min(rem, int(rng.integers(1, 3)))
        victim = int(rng.integers(0, nc))
        scammer = int(rng.integers(0, nc))
        if scammer == victim:
            scammer = (scammer + 1) % nc
        rid, rph, rdev, rloc, rage, rkyc = cust_recv(scammer)
        t0 = start_ts + rng.random() * span_sec
        base_avg = float(entities.customer_avg_amount[victim])
        for step in range(burst):
            amt = min(max_amount_kes, base_avg * rng.uniform(5.0, 14.0) + rng.uniform(6000, 40000))
            tid, tref = next_ids()
            records.append(
                _make_record(
                    txn_id=tid, txn_ref=tref, sender_idx=victim,
                    receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                    receiver_location=rloc, receiver_age=min(rage, 45), receiver_kyc="TIER_1",
                    entities=entities,
                    txn_type=str(rng.choice(["Send Money", "PayBill"], p=[0.75, 0.25])),
                    amount=amt, status="COMPLETED",
                    ts_epoch=t0 + step * rng.uniform(60.0, 600.0),
                    cnt_24h=int(rng.integers(2, 7)) + step,
                    cnt_7d=int(rng.integers(5, 18)) + step,
                    cnt_30d=int(rng.integers(10, 35)) + step,
                    sender_device=str(entities.customer_devices[victim]),
                    device_ip=str(entities.customer_ips[victim]),
                    sender_location=str(entities.customer_locations[victim]),
                    is_international=0, is_new_device=0, is_new_recipient=1,
                    prev_failed=int(rng.integers(0, 2)),
                    channel=str(rng.choice(["STK_MENU", "MPESA_APP"])),
                    is_fraud=1, scenario="social_engineering",
                )
            )
        rem -= burst

    # 6. Merchant Fraud: abnormal merchant volume + rapid reversals/refunds
    rem = scenario_counts.get("merchant_fraud", 0)
    while rem > 0:
        burst = min(rem, int(rng.integers(3, 7)))
        merch_idx = int(rng.integers(0, nm))
        rid, rph, rdev, rloc, rage, rkyc = merch_recv(merch_idx)
        t0 = start_ts + rng.random() * span_sec
        for step in range(burst):
            sender = int(rng.integers(0, nc))
            is_rev = step % 2 == 1
            amt = min(max_amount_kes, float(rng.uniform(12_000.0, 85_000.0)))
            tid, tref = next_ids()
            records.append(
                _make_record(
                    txn_id=tid, txn_ref=tref, sender_idx=sender,
                    receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                    receiver_location=rloc, receiver_age=rage, receiver_kyc=rkyc,
                    entities=entities,
                    txn_type="Reversal" if is_rev else "Buy Goods",
                    amount=amt, status="REVERSED" if is_rev else "COMPLETED",
                    ts_epoch=t0 + step * rng.uniform(20.0, 180.0),
                    cnt_24h=int(rng.integers(7, 20)) + step,
                    cnt_7d=int(rng.integers(15, 45)) + step,
                    cnt_30d=int(rng.integers(30, 100)) + step,
                    sender_device=str(entities.customer_devices[sender]),
                    device_ip=str(entities.customer_ips[sender]),
                    sender_location=str(entities.customer_locations[sender]),
                    is_international=0, is_new_device=int(rng.random() < 0.2), is_new_recipient=1,
                    prev_failed=int(rng.integers(1, 4)),
                    channel="AGENT_POS",
                    is_fraud=1, scenario="merchant_fraud",
                )
            )
        rem -= burst

    # 7. Unusual Geographical Activity: impossible travel between distant Kenyan cities
    rem = scenario_counts.get("unusual_geo", 0)
    while rem > 0:
        burst = min(rem, 2)
        victim = int(rng.integers(0, nc))
        loc1 = str(entities.customer_locations[victim])
        loc2 = str(rng.choice(get_distant_locations(loc1, min_distance_km=300.0)))
        t0 = start_ts + rng.random() * span_sec
        base_avg = float(entities.customer_avg_amount[victim])
        locs = [loc1, loc2]
        for step in range(burst):
            recv = int(rng.integers(0, nc))
            if recv == victim:
                recv = (recv + 1) % nc
            rid, rph, rdev, rloc, rage, rkyc = cust_recv(recv)
            amt = min(max_amount_kes, base_avg * rng.uniform(2.5, 8.0) + rng.uniform(5000, 25000))
            tid, tref = next_ids()
            records.append(
                _make_record(
                    txn_id=tid, txn_ref=tref, sender_idx=victim,
                    receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                    receiver_location=rloc, receiver_age=rage, receiver_kyc=rkyc,
                    entities=entities,
                    txn_type=str(rng.choice(["Send Money", "Withdraw Cash"])),
                    amount=amt, status="COMPLETED",
                    ts_epoch=t0 + step * rng.uniform(120.0, 480.0),
                    cnt_24h=int(rng.integers(3, 10)) + step,
                    cnt_7d=int(rng.integers(8, 22)) + step,
                    cnt_30d=int(rng.integers(16, 45)) + step,
                    sender_device=(
                        str(entities.customer_devices[victim])
                        if step == 0
                        else f"DEV_GEO_{rng.integers(100_000, 999_999)}"
                    ),
                    device_ip=f"154.{rng.integers(10, 240)}.{rng.integers(1, 250)}.{rng.integers(1, 250)}",
                    sender_location=locs[step % 2],
                    is_international=int(step == 1 and rng.random() < 0.35),
                    is_new_device=int(step == 1),
                    is_new_recipient=1,
                    prev_failed=int(rng.integers(0, 3)),
                    channel="MPESA_APP",
                    is_fraud=1, scenario="unusual_geo",
                )
            )
        rem -= burst

    # 8. Velocity Attack: intense burst of repeated high-value transactions
    rem = scenario_counts.get("velocity_attack", 0)
    while rem > 0:
        burst = min(rem, int(rng.integers(5, 10)))
        sender = int(rng.integers(0, nc))
        t0 = start_ts + rng.random() * span_sec
        base_avg = float(entities.customer_avg_amount[sender])
        for step in range(burst):
            recv = int(rng.integers(0, nc))
            if recv == sender:
                recv = (recv + 1) % nc
            rid, rph, rdev, rloc, rage, rkyc = cust_recv(recv)
            amt = min(max_amount_kes, base_avg * rng.uniform(3.0, 9.0) + rng.uniform(10000, 45000))
            tid, tref = next_ids()
            records.append(
                _make_record(
                    txn_id=tid, txn_ref=tref, sender_idx=sender,
                    receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                    receiver_location=rloc, receiver_age=rage, receiver_kyc=rkyc,
                    entities=entities,
                    txn_type=str(rng.choice(["Send Money", "PayBill", "Withdraw Cash"])),
                    amount=amt, status="COMPLETED",
                    ts_epoch=t0 + step * rng.uniform(8.0, 45.0),
                    cnt_24h=int(rng.integers(12, 30)) + step,
                    cnt_7d=int(rng.integers(20, 60)) + step,
                    cnt_30d=int(rng.integers(35, 110)) + step,
                    sender_device=f"DEV_VEL_{rng.integers(100_000, 999_999)}" if step == 0 else str(entities.customer_devices[sender]),
                    device_ip=str(entities.customer_ips[sender]),
                    sender_location=str(entities.customer_locations[sender]),
                    is_international=0,
                    is_new_device=int(rng.random() < 0.45),
                    is_new_recipient=1,
                    prev_failed=int(rng.integers(2, 7)),
                    channel=str(rng.choice(["API_B2C", "MPESA_APP"])),
                    is_fraud=1, scenario="velocity_attack",
                )
            )
        rem -= burst

    # 9. Benign Unusual Behaviour (is_fraud = 0): legitimate large transfers, phone upgrades, business spikes
    rem = target_benign_anomaly_txns
    biz_indices = np.flatnonzero(entities.customer_is_business)
    while rem > 0:
        subtype = str(rng.choice(["benign_large_txn", "benign_device_travel", "benign_business_burst"]))
        if subtype == "benign_business_burst" and len(biz_indices) > 0:
            burst = min(rem, int(rng.integers(3, 7)))
            sender = int(rng.choice(biz_indices))
            t0 = start_ts + rng.random() * span_sec
            for step in range(burst):
                recv = int(entities.customer_frequent_recipients[sender, step % entities.customer_frequent_recipients.shape[1]])
                rid, rph, rdev, rloc, rage, rkyc = cust_recv(recv)
                amt = min(max_amount_kes, float(entities.customer_avg_amount[sender]) * rng.uniform(1.5, 4.0))
                tid, tref = next_ids()
                records.append(
                    _make_record(
                        txn_id=tid, txn_ref=tref, sender_idx=sender,
                        receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                        receiver_location=rloc, receiver_age=rage, receiver_kyc=rkyc,
                        entities=entities,
                        txn_type=str(rng.choice(["PayBill", "Bank Transfer", "Send Money"])),
                        amount=amt, status="COMPLETED",
                        ts_epoch=t0 + step * rng.uniform(60.0, 400.0),
                        cnt_24h=int(rng.integers(8, 22)) + step,
                        cnt_7d=int(rng.integers(35, 95)) + step,
                        cnt_30d=int(rng.integers(120, 320)) + step,
                        sender_device=str(entities.customer_devices[sender]),
                        device_ip=str(entities.customer_ips[sender]),
                        sender_location=str(entities.customer_locations[sender]),
                        is_international=0, is_new_device=0, is_new_recipient=0,
                        prev_failed=0, channel="MPESA_APP",
                        is_fraud=0, scenario="benign_business_burst",
                    )
                )
            rem -= burst
        elif subtype == "benign_device_travel":
            sender = int(rng.integers(0, nc))
            recv = int(entities.customer_frequent_recipients[sender, 0])
            rid, rph, rdev, rloc, rage, rkyc = cust_recv(recv)
            t0 = start_ts + rng.random() * span_sec
            home = str(entities.customer_locations[sender])
            travel_loc = str(rng.choice(get_distant_locations(home, min_distance_km=120.0)))
            amt = min(max_amount_kes, float(entities.customer_avg_amount[sender]) * rng.uniform(0.7, 2.2))
            tid, tref = next_ids()
            records.append(
                _make_record(
                    txn_id=tid, txn_ref=tref, sender_idx=sender,
                    receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                    receiver_location=rloc, receiver_age=rage, receiver_kyc=rkyc,
                    entities=entities,
                    txn_type=str(rng.choice(["Send Money", "Buy Goods", "PayBill"])),
                    amount=amt, status="COMPLETED", ts_epoch=t0,
                    cnt_24h=int(rng.integers(1, 5)),
                    cnt_7d=int(rng.integers(5, 18)),
                    cnt_30d=int(rng.integers(18, 60)),
                    sender_device=f"DEV_UPG_{rng.integers(100_000, 999_999)}",
                    device_ip=str(entities.customer_ips[sender]),
                    sender_location=travel_loc,
                    is_international=0, is_new_device=1, is_new_recipient=0,
                    prev_failed=0, channel="MPESA_APP",
                    is_fraud=0, scenario="benign_device_travel",
                )
            )
            rem -= 1
        else:
            # Legitimate unusually large payment (e.g., school fees, rent, car/land deposit)
            sender = int(rng.integers(0, nc))
            merch_idx = int(rng.integers(0, nm))
            rid, rph, rdev, rloc, rage, rkyc = merch_recv(merch_idx)
            t0 = start_ts + rng.random() * span_sec
            amt = min(max_amount_kes, float(entities.customer_avg_amount[sender]) * rng.uniform(4.0, 9.0))
            tid, tref = next_ids()
            records.append(
                _make_record(
                    txn_id=tid, txn_ref=tref, sender_idx=sender,
                    receiver_id=rid, receiver_phone=rph, receiver_device=rdev,
                    receiver_location=rloc, receiver_age=rage, receiver_kyc=rkyc,
                    entities=entities,
                    txn_type=str(rng.choice(["PayBill", "Bank Transfer", "Buy Goods"])),
                    amount=amt, status="COMPLETED", ts_epoch=t0,
                    cnt_24h=int(rng.integers(1, 4)),
                    cnt_7d=int(rng.integers(4, 15)),
                    cnt_30d=int(rng.integers(15, 50)),
                    sender_device=str(entities.customer_devices[sender]),
                    device_ip=str(entities.customer_ips[sender]),
                    sender_location=str(entities.customer_locations[sender]),
                    is_international=0, is_new_device=0, is_new_recipient=int(rng.random() < 0.4),
                    prev_failed=0, channel="STK_MENU",
                    is_fraud=0, scenario="benign_large_txn",
                )
            )
            rem -= 1

    if not records:
        return {}

    cols: dict[str, np.ndarray] = {}
    for key in records[0]:
        cols[key] = np.array([rec[key] for rec in records], dtype=object if isinstance(records[0][key], str) else None)
    cols["transaction_fee"] = calculate_mpesa_fee_vectorized(
        cols["transaction_amount"].astype(np.float64),
        cols["transaction_type"],
    )
    return cols
