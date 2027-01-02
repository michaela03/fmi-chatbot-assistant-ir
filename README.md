# fmi-chatbot-assistant

[![CI](https://github.com/michaela03/fmi-chatbot-assistant-ir/actions/workflows/ci.yml/badge.svg)](https://github.com/michaela03/fmi-chatbot-assistant-ir/actions/workflows/ci.yml)

An administrative AI assistant for the Faculty of Mathematics and Informatics (FMI) and Sofia University "St. Kliment Ohridski", built for the Information Retrieval (IR) course.

It uses a **Two-Way Hybrid Retrieval-Augmented Generation (Hybrid RAG)** pipeline over official university regulations (PODSU, PUDSU, scholarship rules, student housing regulations):

```text
PDF Regulations
  -> Hierarchical Legal Parser (Document -> Chapter -> Section -> Article -> Paragraph)
  -> Dual-Channel Retrieval:
       [1] Sparse Lexical Search (Okapi BM25)
       [2] Dense Semantic Search (SentenceTransformers + FAISS)
  -> Reciprocal Rank Fusion (RRF) -> Top-10 candidates
  -> Second-Stage Cross-Encoder Re-ranking -> Top-3 provisions
  -> Grounded LLM Generation with Mandatory Statutory Citations
  -> FastAPI Backend + React Web UI (FMI Theme)
```

---

## Project Board & Team Onboarding

If you are joining this repository to work on a task, follow this workflow:

- **Kanban Board:** [FMI Chatbot Assistant (IR) Project](https://github.com/users/michaela03/projects/9)
- **All Issues:** [GitHub Issues](https://github.com/michaela03/fmi-chatbot-assistant-ir/issues)
- **Milestones:** [Project Phases](https://github.com/michaela03/fmi-chatbot-assistant-ir/milestones)

### How to Pick Up & Deliver a Ticket

1. **Pick a ticket:** Open the **Unassigned Queue** or **Kanban Board** view in the GitHub Project, assign yourself to a ticket from `Ready` (or `Backlog` once dependencies are met), and move it to `In Progress`.
2. **Sync `main` and create a feature branch:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/t03-legal-parser
   ```
   Use prefixes matching the task: `feat/`, `fix/`, `data/`, `test/`, `docs/`, `chore/`.
3. **Implement and verify locally:**
   ```bash
   make lint
   make test
   ```
4. **Commit using Conventional Commits:**
   ```bash
   git commit -m "feat: implement hierarchical article parser (#3)"
   ```
   Examples: `feat:`, `fix:`, `test:`, `docs:`, `chore:`.
5. **Open a Pull Request into `main`:**
   - Fill out the PR template and include `Closes #<issue_number>` in the description.
   - Move the board card to `In Review`.
   - `main` is protected: both GitHub Actions checks (`lint-and-test` and `docker-build`) and **1 teammate approval** are required before merging.

---

## Project Structure

```text
fmi-chatbot-assistant-ir/
├── .github/
│   ├── pull_request_template.md
│   └── workflows/
│       └── ci.yml                 # Automated ruff, pytest, CLI, and Docker build checks
├── data/
│   ├── raw_regulations/           # Source PDFs (PODSU, PUDSU, scholarships, housing)
│   │   └── .gitkeep
│   ├── processed/                 # Local generated indexes (gitignored)
│   │   └── .gitkeep
│   └── evaluation/
│       └── ground_truth_40.json   # 40 annotated benchmark queries
├── frontend/                      # FMI React + Vite + TypeScript web UI
│   ├── index.html
│   ├── package.json
│   └── src/
├── presentation/                  # Final IR course slides, charts, and demo screenshots
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── api.py                     # FastAPI backend serving Hybrid RAG API & React build
│   ├── config.py                  # Centralized paths and environment settings
│   ├── parser.py                  # Hierarchical legal PDF parser (Ch/Sec/Art/Para)
│   ├── build_index.py             # CLI pipeline to build & persist BM25 + FAISS
│   ├── retriever.py               # BM25 + FAISS + Reciprocal Rank Fusion (RRF)
│   ├── reranker.py                # Cross-Encoder second-stage re-ranking
│   ├── generator.py               # Grounded LLM generation with strict citations
│   ├── evaluate.py                # Quantitative IR benchmark (Recall@3, MRR, NDCG@5)
│   └── query.py                   # CLI tool to test queries and retrieval modes
├── tests/
│   ├── __init__.py
│   └── test_retrieval.py          # Automated unit and smoke tests
├── .dockerignore
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── Dockerfile
├── LICENSE
├── Makefile
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/michaela03/fmi-chatbot-assistant-ir.git
   cd fmi-chatbot-assistant-ir
   ```

2. **Create and activate a virtual environment (Python 3.10+ recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   make install
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and set your `OPENAI_API_KEY` (never commit `.env`).

4. **(Optional) Install pre-commit hooks** to run `ruff` and file checks automatically before each commit:
   ```bash
   pip install pre-commit
   pre-commit install
   ```

5. **Add regulation PDFs:**
   Place official Sofia University / FMI regulation PDFs (`PODSU.pdf`, `PUDSU.pdf`, `STIPENDII.pdf`, `OBSHTEZHITIYA.pdf`) into `data/raw_regulations/`.

---
```
## Corpus Catalog

Official Sofia University "St. Kliment Ohridski" and FMI regulations stored in `data/raw_regulations/`:

| Document ID / File | Official Title | Version / Adoption Date | Source URL |
| :--- | :--- | :--- | :--- |
| `PODSU.pdf` | Правилник за образователните дейности в СУ „Св. Климент Охридски“ | Adopted 21.06.2017, amended 28.04.2021 | [uni-sofia.bg](https://www.uni-sofia.bg/index.php/bul/content/download/136363/1004643/version/8/file/PRAVILNIK_education-28.04.2021.pdf) |
| `PUDSU.pdf` | Правилник за устройството и дейността на СУ „Св. Климент Охридски“ | *[попълни дата/версия от стр. 1]* | *[постави линка]* |
| `STIPENDII.pdf` | Правила за отпускане на стипендии | *[попълни дата/версия от стр. 1]* | *[постави линка]* |
| `OBSHTEZHITIYA.pdf` | Правилник за ползване на студентските общежития | *[попълни дата/версия от стр. 1]* | *[постави линка]* |
| `ECTS_KREDITI.pdf` | Процедура за присъждане и трансфер на кредити (ECTS) | *[попълни дата/версия от стр. 1]* | *[постави линка]* |

```
## Usage & Developer Commands

You can use the `Makefile` shortcuts or invoke scripts directly:

```bash
make lint              # Run ruff linter
make format            # Auto-format code with ruff
make test              # Run pytest suite
make index             # Build BM25 and FAISS indexes (src/build_index.py)
make eval              # Run 4-stage IR benchmark (src/evaluate.py)
make frontend-install  # Install React frontend dependencies
make frontend-build    # Build React production bundle into frontend/dist
make frontend-dev      # Run Vite dev server (http://localhost:5173)
make run               # Launch FastAPI backend + built React UI (http://localhost:8000)
```

Direct CLI examples:
```bash
python src/build_index.py --input-dir data/raw_regulations --output-dir data/processed
python src/query.py "Колко изпита мога да влача за записване в трети курс?" --mode full
python src/evaluate.py --ground-truth data/evaluation/ground_truth_40.json --index-dir data/processed
uvicorn src.api:app --reload --port 8000
```

---

## Docker

Build and start the React + FastAPI web application:
```bash
make docker-up
# or: docker compose up --build
```
The app will be available at `http://localhost:8000`.

Build BM25 and FAISS indexes inside Docker:
```bash
make docker-index
# or: docker compose --profile indexing run --rm build-index
```

Stop containers:
```bash
make docker-down
```

---

## CI/CD & Branch Protection

GitHub Actions (`.github/workflows/ci.yml`) runs automatically on every Pull Request and push to `main`:
- **`lint-and-test`:** `ruff check`, `py_compile`, `pytest`, and CLI `--help` smoke checks.
- **`frontend-build`:** Node 22 `npm ci` + TypeScript & Vite production build (`frontend/`).
- **`docker-build`:** verifies that the multi-stage React + FastAPI `Dockerfile` builds cleanly.


## Index Statistics (Issue #5)

### Source Documents

The index is built from 5 PDF documents:

- `ECTS_KREDITI`
- `OBSHTEZHITIYA`
- `PODSU`
- `PUDSU`
- `STIPENDII`

### Chunking Statistics

| Metric | Value |
| :--- | ---: |
| Total Chunks | 939 |
| Empty Chunks | 0 |
| Average Chunk Length (chars) | 318.1 |
| Maximum Chunk Length (chars) | 4,329 |
| Average Chunk Length (tokens) | 28.7 |
| Maximum Chunk Length (tokens) | 534 |

### Embedding & Vector Index Configuration

| Parameter | Value |
| :--- | :--- |
| Embedding Model | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Vector Dimension | 384 |
| Index Type | `faiss.IndexFlatIP` |
| Similarity Metric | Inner Product |
| Vector Normalization | L2 |

### Index Performance

| Metric | Value |
| :--- | ---: |
| Index Build Time | 67.58 s |
| Non-empty Chunks | 100% |

### Summary

The indexing pipeline successfully processed all 5 source PDF
documents, generating 939 non-empty chunks.

The system uses a multilingual sentence-transformer model to
generate 384-dimensional embeddings, stored in a FAISS index
with L2 normalization for cosine similarity-based retrieval.

The index was successfully built in **67.58 seconds**, with
zero empty chunks detected.


## Quantitative IR Benchmark (Target Metrics)

Final evaluation results over `data/evaluation/ground_truth_40.json` will be recorded here upon completing Issue #13:

| Configuration | Recall@3 | MRR | NDCG@5 |
| :--- | :---: | :---: | :---: |
| 1. BM25 Baseline | TBD | TBD | TBD |
| 2. Dense FAISS Baseline | TBD | TBD | TBD |
| 3. Hybrid RAG (BM25 + FAISS + RRF) | TBD | TBD | TBD |
| 4. Full Pipeline (Hybrid + Cross-Encoder) | 0.7500 | 0.7196 | 0.6908 |

---

## License

Licensed under the [MIT License](LICENSE).
