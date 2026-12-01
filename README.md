# fmi-chatbot-assistant

[![CI](https://github.com/michaela03/fmi-chatbot-assistant-ir/actions/workflows/ci.yml/badge.svg)](https://github.com/michaela03/fmi-chatbot-assistant-ir/actions/workflows/ci.yml)

An intelligent administrative assistant for the Faculty of Mathematics and Informatics (FMI) and Sofia University "St. Kliment Ohridski", powered by Two-Way Hybrid Retrieval-Augmented Generation (Hybrid RAG): **Okapi BM25 + FAISS Dense Embeddings + Reciprocal Rank Fusion (RRF) + Cross-Encoder Re-ranking + Grounded LLM Generation**.

Developed for the Information Retrieval (IR) course at FMI, Sofia University.

## Project Structure

```text
fmi-chatbot-assistant/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── raw_regulations/           # Source PDFs (PODSU, PUDSU, scholarships, housing)
│   │   └── .gitkeep
│   ├── processed/                 # Generated indexes and metadata
│   │   └── .gitkeep
│   └── evaluation/
│       └── ground_truth_40.json   # 40 annotated benchmark test cases
├── presentation/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── config.py                  # Centralized paths and environment settings
│   ├── parser.py                  # Hierarchical legal PDF parser (Ch/Sec/Art/Para)
│   ├── build_index.py             # Pipeline script to build & persist BM25 + FAISS
│   ├── retriever.py               # BM25 + FAISS + Reciprocal Rank Fusion (RRF)
│   ├── reranker.py                # Cross-Encoder neural re-ranking
│   ├── generator.py               # Grounded LLM response generation with strict citation
│   ├── evaluate.py                # Quantitative IR benchmark (Recall@3, MRR, NDCG@5)
│   ├── query.py                   # CLI tool to test queries and retrieval
│   └── app.py                     # Streamlit web application
└── tests/
    ├── __init__.py
    └── test_retrieval.py          # Unit & smoke tests for parsers and indexers
```

## Setup

1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

3. **Add source regulation PDFs:**
   Place official Sofia University / FMI regulation PDFs (e.g., `PODSU.pdf`, `PUDSU.pdf`, scholarship and dormitory rules) into `data/raw_regulations/`.

## Usage

### 1. Build BM25 and FAISS Indexes
```bash
python src/build_index.py --input-dir data/raw_regulations --output-dir data/processed
```

### 2. Query from CLI
```bash
python src/query.py "Колко изпита мога да влача за записване в трети курс?" --mode full
```

### 3. Run Quantitative IR Evaluation
```bash
python src/evaluate.py --ground-truth data/evaluation/ground_truth_40.json --index-dir data/processed
```

### 4. Launch Streamlit Web Application
```bash
streamlit run src/app.py
```

### 5. Run Tests
```bash
pytest
```

## Docker

Build and start the Streamlit app with Docker Compose:
```bash
docker compose up --build
```

The application will be available at `http://localhost:8501`.

To build the BM25 and FAISS indexes inside Docker:
```bash
docker compose --profile indexing run --rm build-index
```

## CI/CD

GitHub Actions (`.github/workflows/ci.yml`) runs automatically on every Pull Request and push to `main`:
- `lint-and-test`: `ruff` linting, syntax check, `pytest`, and CLI smoke checks.
- `docker-build`: verifies that the `Dockerfile` builds cleanly.

## Developer Shortcuts (`Makefile`)

```bash
make lint          # Run ruff checks
make format        # Auto-format code with ruff
make test          # Run pytest suite
make index         # Build BM25 and FAISS indexes
make eval          # Run IR benchmark
make run           # Launch Streamlit locally
make docker-up     # Build and start via Docker Compose
```


