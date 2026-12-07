"""Kenyan M-Pesa domain constants, geography, phone formats, and tariff schedule."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KenyanLocation:
    """Kenyan county/town with geographic coordinates and population transaction weight."""

    name: str
    county: str
    lat: float
    lon: float
    weight: float


KENYAN_LOCATIONS: tuple[KenyanLocation, ...] = (
    KenyanLocation("Nairobi", "Nairobi", -1.2921, 36.8219, 0.30),
    KenyanLocation("Mombasa", "Mombasa", -4.0435, 39.6682, 0.11),
    KenyanLocation("Kisumu", "Kisumu", -0.0917, 34.7680, 0.08),
    KenyanLocation("Nakuru", "Nakuru", -0.3031, 36.0800, 0.07),
    KenyanLocation("Eldoret", "Uasin Gishu", 0.5143, 35.2698, 0.06),
    KenyanLocation("Thika", "Kiambu", -1.0332, 37.0693, 0.05),
    KenyanLocation("Machakos", "Machakos", -1.5177, 37.2634, 0.04),
    KenyanLocation("Nyeri", "Nyeri", -0.4167, 36.9500, 0.04),
    KenyanLocation("Meru", "Meru", 0.0470, 37.6559, 0.035),
    KenyanLocation("Kisii", "Kisii", -0.6817, 34.7667, 0.035),
    KenyanLocation("Kakamega", "Kakamega", 0.2827, 34.7519, 0.03),
    KenyanLocation("Malindi", "Kilifi", -3.2192, 40.1169, 0.025),
    KenyanLocation("Kitale", "Trans Nzoia", 1.0157, 35.0062, 0.025),
    KenyanLocation("Naivasha", "Nakuru", -0.7172, 36.4310, 0.025),
    KenyanLocation("Kericho", "Kericho", -0.3677, 35.2831, 0.02),
    KenyanLocation("Garissa", "Garissa", -0.4536, 39.6401, 0.015),
    KenyanLocation("Embu", "Embu", -0.5389, 37.4583, 0.015),
    KenyanLocation("Bungoma", "Bungoma", 0.5635, 34.5606, 0.015),
    KenyanLocation("Nanyuki", "Laikipia", 0.0167, 37.0728, 0.01),
)

LOCATION_COORDS: dict[str, tuple[float, float]] = {
    loc.name: (loc.lat, loc.lon) for loc in KENYAN_LOCATIONS
}
LOCATION_NAMES: list[str] = [loc.name for loc in KENYAN_LOCATIONS]
LOCATION_WEIGHTS: np.ndarray = np.array([loc.weight for loc in KENYAN_LOCATIONS], dtype=np.float64)
LOCATION_WEIGHTS = LOCATION_WEIGHTS / LOCATION_WEIGHTS.sum()

# Safaricom / Kenyan mobile prefixes (used in both +254 and local 07xx/01xx formats)
KENYAN_PREFIXES: tuple[str, ...] = (
    "700", "701", "702", "703", "704", "705", "706", "707", "708",
    "710", "711", "712", "713", "714", "715", "716", "717", "718", "719",
    "720", "721", "722", "723", "724", "725", "726", "727", "728", "729",
    "740", "741", "742", "743", "745", "746", "748",
    "790", "791", "792", "793", "794", "795", "796", "797", "798", "799",
    "110", "111", "112", "113", "114", "115",
)

TRANSACTION_CHANNELS: tuple[str, ...] = (
    "MPESA_APP",
    "STK_MENU",
    "USSD_334",
    "AGENT_POS",
    "API_B2C",
)
CHANNEL_WEIGHTS: np.ndarray = np.array([0.42, 0.30, 0.14, 0.10, 0.04], dtype=np.float64)

KYC_LEVELS: tuple[str, ...] = ("TIER_1", "TIER_2", "TIER_3")
KYC_WEIGHTS: np.ndarray = np.array([0.15, 0.65, 0.20], dtype=np.float64)

TRANSACTION_STATUSES: tuple[str, ...] = ("COMPLETED", "FAILED", "REVERSED")

# Realistic hourly activity curve (East Africa Time, UTC+3)
HOURLY_ACTIVITY_WEIGHTS: np.ndarray = np.array(
    [
        0.008, 0.005, 0.004, 0.004, 0.007, 0.015,
        0.032, 0.052, 0.068, 0.074, 0.076, 0.075,
        0.074, 0.070, 0.066, 0.064, 0.065, 0.066,
        0.058, 0.045, 0.032, 0.020, 0.012, 0.008,
    ],
    dtype=np.float64,
)
HOURLY_ACTIVITY_WEIGHTS = HOURLY_ACTIVITY_WEIGHTS / HOURLY_ACTIVITY_WEIGHTS.sum()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two coordinates."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


def get_distant_locations(origin: str, min_distance_km: float = 280.0) -> list[str]:
    """Return Kenyan towns at least `min_distance_km` away from `origin`."""
    lat1, lon1 = LOCATION_COORDS[origin]
    distant = [
        name
        for name, (lat2, lon2) in LOCATION_COORDS.items()
        if name != origin and haversine_km(lat1, lon1, lat2, lon2) >= min_distance_km
    ]
    return distant or [n for n in LOCATION_NAMES if n != origin]


def calculate_mpesa_fee_vectorized(
    amounts: np.ndarray,
    txn_types: np.ndarray,
) -> np.ndarray:
    """Compute realistic Kenyan M-Pesa KES fees by transaction type and amount band."""
    fees = np.zeros_like(amounts, dtype=np.float64)

    # Tiered fee bands (KES) approximating M-Pesa Send Money / PayBill / Bank Transfer
    send_mask = np.isin(txn_types, ["Send Money", "PayBill"])
    if np.any(send_mask):
        a = amounts[send_mask]
        f = np.select(
            [a <= 100, a <= 500, a <= 1000, a <= 2500, a <= 5000, a <= 10000, a <= 20000, a <= 50000],
            [0.0, 7.0, 13.0, 33.0, 57.0, 90.0, 100.0, 108.0],
            default=108.0,
        )
        fees[send_mask] = f

    withdraw_mask = txn_types == "Withdraw Cash"
    if np.any(withdraw_mask):
        a = amounts[withdraw_mask]
        f = np.select(
            [a <= 100, a <= 500, a <= 1000, a <= 2500, a <= 5000, a <= 10000, a <= 20000, a <= 50000],
            [11.0, 29.0, 29.0, 29.0, 69.0, 115.0, 185.0, 278.0],
            default=309.0,
        )
        fees[withdraw_mask] = f

    bank_mask = txn_types == "Bank Transfer"
    if np.any(bank_mask):
        a = amounts[bank_mask]
        fees[bank_mask] = np.clip(np.round(a * 0.005 + 30.0, 2), 30.0, 197.0)

    buy_goods_mask = txn_types == "Buy Goods"
    if np.any(buy_goods_mask):
        # Buy Goods (Lipa na M-Pesa Till) is mostly free for customers, small merchant-fee noise
        fees[buy_goods_mask] = 0.0

    return np.round(fees, 2)


def generate_kenyan_phones(rng: np.random.Generator, count: int) -> np.ndarray:
    """Generate realistic synthetic Kenyan phone numbers in +254 and 07xx/01xx formats."""
    prefixes = rng.choice(KENYAN_PREFIXES, size=count)
    suffixes = rng.integers(100_000, 999_999, size=count)
    use_intl = rng.random(count) < 0.70
    phones = [
        f"+254{p}{s}" if intl else f"0{p}{s}"
        for p, s, intl in zip(prefixes, suffixes, use_intl, strict=True)
    ]
    return np.array(phones, dtype=object)


def generate_mpesa_references(rng: np.random.Generator, count: int) -> np.ndarray:
    """Generate realistic 10-character uppercase alphanumeric M-Pesa transaction references."""
    alphabet = np.array(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"))
    # First two characters represent year/month code (e.g. UA, UB, UC)
    prefixes = rng.choice(["UA", "UB", "UC"], size=count)
    chars = alphabet[rng.integers(0, len(alphabet), size=(count, 8))]
    tails = ["".join(row) for row in chars]
    return np.array([f"{p}{t}" for p, t in zip(prefixes, tails, strict=True)], dtype=object)
