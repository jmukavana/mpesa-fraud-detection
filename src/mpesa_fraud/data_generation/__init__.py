"""Synthetic Kenyan M-Pesa transaction generator and fraud scenario engine."""

from mpesa_fraud.data_generation.entities import EntityPool, build_entity_pool
from mpesa_fraud.data_generation.fraud_scenarios import FRAUD_SCENARIO_NAMES
from mpesa_fraud.data_generation.generator import (
    TRANSACTION_COLUMNS,
    GenerationResult,
    MpesaTransactionGenerator,
)
from mpesa_fraud.data_generation.kenya_context import (
    KENYAN_LOCATIONS,
    LOCATION_COORDS,
    calculate_mpesa_fee_vectorized,
    haversine_km,
)

__all__ = [
    "EntityPool",
    "FRAUD_SCENARIO_NAMES",
    "GenerationResult",
    "KENYAN_LOCATIONS",
    "LOCATION_COORDS",
    "MpesaTransactionGenerator",
    "TRANSACTION_COLUMNS",
    "build_entity_pool",
    "calculate_mpesa_fee_vectorized",
    "haversine_km",
]
