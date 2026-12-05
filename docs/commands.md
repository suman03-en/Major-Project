# Project Commands Reference

All commands for running, developing, testing, and maintaining the **Nepali Legal RAG** system.

---

## 1. Local Python 3.12 Environment (`uv`)

Create or recreate `.venv` with CPU-only PyTorch, FastAPI, Uvicorn, and `ruff` (no CUDA downloads required):

```powershell
uv venv .venv --python 3.12
uv pip install -r requirements-dev.txt --index-strategy unsafe-best-match
```

Run the **FastAPI Web UI** locally:

```powershell
.\.venv\Scripts\uvicorn.exe web.main:app --reload
```

Run the **Interactive Agent CLI** or **Numbered Menu**:

```powershell
.\.venv\Scripts\python.exe -m src.cli.rag_chat
.\.venv\Scripts\python.exe -m src.cli.menu
```

---

## 2. Docker Compose (Default CPU Stack)

Starts **Qdrant** (`:6333`), **Neo4j** (`:7474` / `:7687`), and the slim CPU-only **`rag`** container (`:8000`) without requiring NVIDIA Container Toolkit:

```powershell
# Build and start in background
docker compose up -d --build

# Start in foreground (see logs live)
docker compose up --build

# View logs / stop services
docker compose logs -f rag
docker compose down
```

Start the **Web UI inside the `rag` container**:

```powershell
docker compose exec rag uvicorn web.main:app --host 0.0.0.0 --port 8000
```

Run **interactive CLI menus** inside `rag` (requires `-it`):

```powershell
docker compose exec -it rag python -m src.cli.menu
docker compose exec -it rag python -m src.cli.rag_chat
docker compose exec -it rag python -m src.cli.search
docker compose exec -it rag python -m src.cli.query_graph
```

---

## 3. GPU PDF Extraction (`--profile gpu`)

Uses [`Dockerfile.gpu`](../Dockerfile.gpu) (`nvidia/cuda:12.1.0-runtime-ubuntu22.04` + `torch==2.5.1+cu121` + Surya OCR). Shares `./src`, `./input_pdfs`, `./extracted_texts`, `./extracted_jsons`, and `./ner_outputs` with the default stack (so Python edits under `src/` apply immediately without rebuilding `ocr`):

```powershell
# Build GPU OCR image (cached CUDA layer after first build)
docker compose --profile gpu build ocr

# Extract all PDFs in input_pdfs/ (auto-routes + garbled-text OCR fallback)
docker compose --profile gpu run --rm ocr python -m src.cli.pdf_extractor

# Force 300 DPI Surya OCR on every page (saves raw text to extracted_texts/ + JSON to extracted_jsons/)
docker compose --profile gpu run --rm ocr python -m src.cli.pdf_extractor --force-ocr

# Re-parse saved extracted_texts/*.txt -> JSON without re-running GPU OCR (< 1s)
python -m src.cli.pdf_extractor --from-text

# Optional: run targeted LLM boundary repair on any flagged missing-section windows
python -m src.cli.pdf_extractor --from-text --llm-repair

# Interactive menu on GPU
docker compose --profile gpu run --rm -it ocr python -m src.cli.menu
```

---

## 4. Pipeline Ingestion & Evaluation CLIs

Run inside Docker (`docker compose exec rag ...`) or locally (`.\.venv\Scripts\python.exe ...`):

```powershell
# 1. Extract & clean PDFs -> extracted_jsons/
python -m src.cli.pdf_extractor --force-ocr

# 2. Embed Provisions (BGE-M3 dense + sparse) & upsert into Qdrant
python -m src.cli.ingest

# 3. Extract procedural entities (NER) from JSON -> ner_outputs/
python -m src.cli.extract_ner -i extracted_jsons/company_act_2063_dataset.json

# 4. Ingest NER Procedures into Neo4j
python -m src.cli.ingest_graph

# 5. Test raw hybrid retrieval + reranker
python -m src.cli.search

# 6. Test Neo4j procedural graph queries
python -m src.cli.query_graph

# 7. Evaluate retrieval metrics (MRR, NDCG) & end-to-end Legal QA citations
python -m src.evaluation.evaluate_bge_m3
python -m src.evaluation.evaluate_legal_qa
```

---

## 5. Testing, Linting & Validation

```powershell
# Run full unit + Web API test suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Run a single test file
.\.venv\Scripts\python.exe -m unittest tests.test_agent -v

# Run Ruff linter across src/, web/, and tests/
.\.venv\Scripts\ruff.exe check src/ web/ tests/

# Validate Docker Compose configs (default CPU and GPU profile)
docker compose config -q
docker compose --profile gpu config -q
```

---

## 6. Git & GitHub CLI Helpers

> Note: `tests/` is listed in `.gitignore`, so new test files must be staged with `git add -f`.

```powershell
# Stage new/modified test files
git add -f tests/test_*.py

# Check PR CI status
gh pr checks <pr-number> --watch --interval 5
```
