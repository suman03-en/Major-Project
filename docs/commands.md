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
python -m src.evaluation.evaluate_bge_m3 --model BAAI/bge-m3 --skip-reranker --output outputs/eval_baseline.json
python -m src.evaluation.evaluate_bge_m3 --model models/bge-m3-nepali-legal --baseline outputs/eval_baseline.json --output outputs/eval_tuned.json
python -m src.evaluation.evaluate_legal_qa
```

---

## 5. BGE-M3 Contrastive Dataset Prep & Colab LoRA Fine-Tuning

```powershell
# 1. Build Section-grouped FlagEmbedding M3 splits with legal hard negatives
python -m src.cli.prepare_training_data --input data/positive_pairs.jsonl --output-dir data/training/bge_m3

# 2. Validate preset & FlagEmbedding M3 LoRA config without downloading BAAI/bge-m3
python -m src.training.m3_lora_trainer --preset free_pilot --train-data data/training/bge_m3/pilot_train.jsonl --dry-run

# 3. Run Colab Free pilot or Colab Pro full LoRA training (auto-merges to <output-dir>/merged)
python -m src.training.m3_lora_trainer --preset free_pilot --train-data data/training/bge_m3/pilot_train.jsonl --output-dir outputs/pilot_adapter --merged-output-dir outputs/pilot_merged
python -m src.training.m3_lora_trainer --preset pro_full --train-data data/training/bge_m3/train.jsonl --output-dir outputs/pro_adapter --merged-output-dir outputs/pro_merged

# 4. Merge an existing adapter checkpoint without retraining
python -m src.training.m3_lora_trainer --merge-only --adapter-dir outputs/pro_adapter --output-dir outputs/pro_merged

# 5. Drop merged checkpoint into local .env (EMBEDDING_MODEL=models/bge-m3-nepali-legal) and rebuild Qdrant
python -m src.cli.ingest --recreate
```

Interactive Colab workflow notebook: [`notebooks/bge_m3_colab_training.ipynb`](../notebooks/bge_m3_colab_training.ipynb).

---

## 6. Testing, Linting & Validation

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

## 7. Git & GitHub CLI Helpers

> Note: `tests/` is listed in `.gitignore`, so new test files must be staged with `git add -f`.

```powershell
# Stage new/modified test files
git add -f tests/test_*.py

# Check PR CI status
gh pr checks <pr-number> --watch --interval 5
```
