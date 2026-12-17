.PHONY: install frontend-install frontend-build frontend-dev lint format test index eval run docker-up docker-down docker-index

PYTHON ?= python3
PIP ?= pip

install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

frontend-install:
	npm --prefix frontend ci

frontend-build:
	npm --prefix frontend run build

frontend-dev:
	npm --prefix frontend run dev

lint:
	ruff check src tests

format:
	ruff format src tests

test:
	pytest

index:
	$(PYTHON) src/build_index.py

eval:
	$(PYTHON) src/evaluate.py

run:
	uvicorn src.api:app --reload --port 8000

docker-up:
	docker compose up --build

docker-down:
	docker compose down

docker-index:
	docker compose --profile indexing run --rm build-index
