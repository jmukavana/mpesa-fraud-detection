"""Synthetic customer and merchant entity pool generation using Faker and NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from faker import Faker

from mpesa_fraud.data_generation.kenya_context import (
    KYC_LEVELS,
    KYC_WEIGHTS,
    LOCATION_NAMES,
    LOCATION_WEIGHTS,
    generate_kenyan_phones,
)


@dataclass
class EntityPool:
    """Vectorized in-memory registry of synthetic Kenyan M-Pesa customers and merchants."""

    customer_ids: np.ndarray
    customer_phones: np.ndarray
    customer_locations: np.ndarray
    customer_devices: np.ndarray
    customer_ips: np.ndarray
    customer_account_age_days: np.ndarray
    customer_kyc_levels: np.ndarray
    customer_avg_amount: np.ndarray
    customer_daily_rate: np.ndarray
    customer_is_business: np.ndarray
    customer_frequent_recipients: np.ndarray  # shape (num_customers, k_fav)

    merchant_ids: np.ndarray
    merchant_phones: np.ndarray
    merchant_locations: np.ndarray
    merchant_devices: np.ndarray
    merchant_account_age_days: np.ndarray
    merchant_kyc_levels: np.ndarray

    @property
    def num_customers(self) -> int:
        return len(self.customer_ids)

    @property
    def num_merchants(self) -> int:
        return len(self.merchant_ids)


def build_entity_pool(
    num_customers: int,
    num_merchants: int,
    seed: int,
    k_frequent_recipients: int = 5,
) -> EntityPool:
    """Build reproducible synthetic customer and merchant profiles using Faker + NumPy."""
    rng = np.random.default_rng(seed)
    fake = Faker()
    fake.seed_instance(seed)

    # Pre-generate a realistic pool of Kenyan mobile carrier CGNAT / ISP IPv4 addresses via Faker
    ip_pool_size = min(max(num_customers // 10, 500), 10_000)
    ip_pool = np.array([fake.ipv4_public() for _ in range(ip_pool_size)], dtype=object)

    customer_ids = np.array([f"CUST_{i:07d}" for i in range(1, num_customers + 1)], dtype=object)
    customer_phones = generate_kenyan_phones(rng, num_customers)
    customer_locations = rng.choice(LOCATION_NAMES, size=num_customers, p=LOCATION_WEIGHTS)
    customer_devices = np.array(
        [f"DEV_{rng.integers(100_000_000, 999_999_999):09d}" for _ in range(num_customers)],
        dtype=object,
    )
    customer_ips = rng.choice(ip_pool, size=num_customers)

    # Account age in days: mix of new (1-30d) and mature (30-3000d) Kenyan M-Pesa users
    customer_account_age_days = np.clip(
        rng.gamma(shape=2.2, scale=320.0, size=num_customers).astype(np.int32),
        1,
        3650,
    )
    customer_kyc_levels = rng.choice(KYC_LEVELS, size=num_customers, p=KYC_WEIGHTS)

    # ~4% are legitimate business / high-volume accounts
    customer_is_business = rng.random(num_customers) < 0.04
    base_avg = np.exp(rng.normal(loc=np.log(2200.0), scale=0.85, size=num_customers))
    base_avg = np.where(customer_is_business, base_avg * rng.uniform(3.0, 8.0, num_customers), base_avg)
    customer_avg_amount = np.round(np.clip(base_avg, 100.0, 85_000.0), 2)

    base_daily_rate = rng.gamma(shape=1.5, scale=0.9, size=num_customers)
    base_daily_rate = np.where(customer_is_business, base_daily_rate * 4.5, base_daily_rate)
    customer_daily_rate = np.clip(base_daily_rate, 0.1, 25.0)

    # Each customer has k frequent recipient indices (self-loops avoided)
    k = min(k_frequent_recipients, max(1, num_customers - 1))
    fav_recipients = rng.integers(0, num_customers, size=(num_customers, k), dtype=np.int32)
    self_idx = np.arange(num_customers, dtype=np.int32)[:, None]
    fav_recipients = np.where(fav_recipients == self_idx, (fav_recipients + 1) % num_customers, fav_recipients)

    merchant_ids = np.array([f"MERCH_{i:06d}" for i in range(1, num_merchants + 1)], dtype=object)
    merchant_phones = generate_kenyan_phones(rng, num_merchants)
    merchant_locations = rng.choice(LOCATION_NAMES, size=num_merchants, p=LOCATION_WEIGHTS)
    merchant_devices = np.array(
        [f"POS_{rng.integers(100_000_000, 999_999_999):09d}" for _ in range(num_merchants)],
        dtype=object,
    )
    merchant_account_age_days = np.clip(
        rng.gamma(shape=3.0, scale=400.0, size=num_merchants).astype(np.int32),
        15,
        3650,
    )
    merchant_kyc_levels = rng.choice(["TIER_2", "TIER_3"], size=num_merchants, p=[0.35, 0.65])

    return EntityPool(
        customer_ids=customer_ids,
        customer_phones=customer_phones,
        customer_locations=customer_locations,
        customer_devices=customer_devices,
        customer_ips=customer_ips,
        customer_account_age_days=customer_account_age_days,
        customer_kyc_levels=customer_kyc_levels,
        customer_avg_amount=customer_avg_amount,
        customer_daily_rate=customer_daily_rate,
        customer_is_business=customer_is_business,
        customer_frequent_recipients=fav_recipients,
        merchant_ids=merchant_ids,
        merchant_phones=merchant_phones,
        merchant_locations=merchant_locations,
        merchant_devices=merchant_devices,
        merchant_account_age_days=merchant_account_age_days,
        merchant_kyc_levels=merchant_kyc_levels,
    )
