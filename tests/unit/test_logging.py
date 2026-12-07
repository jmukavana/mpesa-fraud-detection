"""Unit tests for PII-safe structured logging."""

from __future__ import annotations

import pytest

from mpesa_fraud.utils.logging import mask_sensitive_text, redact_sensitive_fields


@pytest.mark.unit
def test_mask_kenyan_phone_numbers_and_ips() -> None:
    text = "Transfer from +254712345678 to 0798765432 via 192.168.1.44 (alt 0112345678)"
    masked = mask_sensitive_text(text)
    assert "+254712345678" not in masked
    assert "0798765432" not in masked
    assert "0112345678" not in masked
    assert "192.168.1.44" not in masked
    assert masked.count("[REDACTED_PHONE]") == 3
    assert masked.count("[REDACTED_IP]") == 1


@pytest.mark.unit
def test_redact_sensitive_event_keys() -> None:
    event = {
        "event": "prediction_scored",
        "transaction_id": "TXN001",
        "sender_phone": "+254722000111",
        "device_ip": "10.0.0.5",
        "api_key": "super-secret",
        "amount_kes": 5000.0,
    }
    redacted = redact_sensitive_fields(None, "info", dict(event))
    assert redacted["transaction_id"] == "TXN001"
    assert redacted["amount_kes"] == 5000.0
    assert redacted["sender_phone"] == "[REDACTED]"
    assert redacted["device_ip"] == "[REDACTED]"
    assert redacted["api_key"] == "[REDACTED]"
