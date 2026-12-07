"""Structured logging with automatic PII and sensitive-field redaction."""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "sender_phone",
        "receiver_phone",
        "phone",
        "phone_number",
        "msisdn",
        "device_ip",
        "ip_address",
        "api_key",
        "authorization",
        "password",
        "secret",
        "token",
        "database_url",
    }
)

# Kenyan phone numbers (+2547XXXXXXXX, +2541XXXXXXXX, 07XXXXXXXX, 01XXXXXXXX) and IPv4 addresses
_KE_PHONE_RE = re.compile(r"(?:\+?254|0)[17]\d{8}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def mask_sensitive_text(value: str) -> str:
    """Redact Kenyan phone numbers and IPv4 addresses embedded inside free-text strings."""
    masked = _KE_PHONE_RE.sub("[REDACTED_PHONE]", value)
    masked = _IPV4_RE.sub("[REDACTED_IP]", masked)
    return masked


def _redact_value(key: str, value: Any) -> Any:
    if key.lower() in SENSITIVE_KEYS:
        return "[REDACTED]"
    if isinstance(value, str):
        return mask_sensitive_text(value)
    if isinstance(value, dict):
        return {k: _redact_value(str(k), v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value("", item) for item in value]
    return value


def redact_sensitive_fields(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Structlog processor preventing leakage of phone numbers, IPs, and credentials."""
    for key in list(event_dict.keys()):
        event_dict[key] = _redact_value(str(key), event_dict[key])
    return event_dict


def configure_logging(level: str = "INFO", log_format: str = "console") -> None:
    """Configure stdlib and structlog for structured, PII-safe logging."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        redact_sensitive_fields,
    ]

    if log_format.lower() == "json":
        renderer: Any = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())

    logging.basicConfig(
        format="%(message)s",
        level=numeric_level,
        force=True,
    )

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound structured logger tagged with the module name."""
    return structlog.get_logger(module=name)
