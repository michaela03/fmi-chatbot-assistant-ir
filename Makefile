.PHONY: install lint format test index eval run docker-up docker-down docker-index

PYTHON ?= python3
PIP ?= pip

install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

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
	streamlit run src/app.py

docker-up:
	docker compose up --build

docker-down:
	docker compose down

docker-index:
	docker compose --profile indexing run --rm build-index
