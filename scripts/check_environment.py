"""Standalone environment verification script (run with `uv run python scripts/check_environment.py`)."""

from __future__ import annotations

import json
import sys

from mpesa_fraud.config import load_platform_config
from mpesa_fraud.utils.hardware import detect_hardware
from mpesa_fraud.utils.logging import configure_logging


def main() -> int:
    configure_logging()
    cfg = load_platform_config()
    report = detect_hardware(
        requested_device=cfg.model.hardware.device,
        min_free_vram_mb=cfg.model.hardware.min_free_vram_mb,
        requested_amp=cfg.training.pytorch.use_amp,
    )
    print(json.dumps(report.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
