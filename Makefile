.PHONY: sync-gpu sync-cpu check-env validate-config generate prepare eda train serve stream drift test test-unit test-gpu lint format docker-up docker-down

sync-gpu:
	uv sync --extra cu126 --dev

sync-cpu:
	uv sync --extra cpu --dev

check-env:
	uv run --no-sync mpesa-fraud check-env

validate-config:
	uv run --no-sync mpesa-fraud validate-config

generate:
	uv run --no-sync mpesa-fraud generate-data

prepare:
	uv run --no-sync mpesa-fraud prepare-data

eda:
	uv run --no-sync mpesa-fraud run-eda

train:
	uv run --no-sync mpesa-fraud train

serve:
	uv run --no-sync mpesa-fraud serve --host 0.0.0.0 --port 8000

stream:
	uv run --no-sync mpesa-fraud simulate-stream --num-events 300 --in-process

drift:
	uv run --no-sync mpesa-fraud monitor-drift

test:
	uv run --no-sync pytest -v

test-unit:
	uv run --no-sync pytest -m unit -v

test-gpu:
	uv run --no-sync pytest -m gpu -v

lint:
	uv run --no-sync ruff check src tests scripts

format:
	uv run --no-sync ruff format src tests scripts

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
