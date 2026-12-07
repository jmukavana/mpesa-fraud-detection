# Multi-stage Docker image managed exclusively via uv
# Build CPU image:  docker build --build-arg TORCH_EXTRA=cpu -t mpesa-fraud-api:cpu .
# Build CUDA image: docker build --build-arg TORCH_EXTRA=cu126 -t mpesa-fraud-api:gpu .

FROM python:3.12-slim AS builder

ARG TORCH_EXTRA=cpu

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock .python-version README.md ./
COPY src ./src
COPY configs ./configs

RUN uv sync --frozen --no-dev --extra ${TORCH_EXTRA}

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/configs /app/configs
COPY scripts ./scripts

RUN mkdir -p data/raw data/validated data/processed data/features data/predictions models reports mlruns

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/fraud/health || exit 1

CMD ["uvicorn", "mpesa_fraud.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
