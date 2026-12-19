# Project Commands Reference

All commands for running, developing, testing, and maintaining **BizGuide: A Knowledge-Driven Business Registration Navigation and Agentic Platform Using RAG and LLM**.

---

## 1. Local Python 3.12 Environment (`uv`)

Create or recreate `.venv` with CPU-only PyTorch, FastAPI, Uvicorn, and `ruff` (no CUDA downloads required):

```powershell
uv venv .venv --python 3.12
uv pip install -r requirements-dev.txt --index-strategy unsafe-best-match
```

Run the **BizGuide FastAPI Web UI** locally (`http://localhost:8000`):

```powershell
.\.venv\Scripts\uvicorn.exe web.main:app --reload
```

Run the **Numbered Interactive Menu** or **Interactive Agent CLI**:

```powershell
.\.venv\Scripts\python.exe -m src.cli.menu
.\.venv\Scripts\python.exe -m src.cli.rag_chat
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

Start the **Web UI inside the `rag` container** (CPU default, `ENABLE_RERANK=false`):

```powershell
docker compose exec rag uvicorn web.main:app --host 0.0.0.0 --port 8000
```

On an **NVIDIA GPU PC**, layer [`compose.gpu.yaml`](../compose.gpu.yaml) to run `rag` with CUDA (`Dockerfile.gpu`) and `ENABLE_RERANK=true` while teammates keep the CPU default:

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
docker compose -f compose.yaml -f compose.gpu.yaml exec rag uvicorn web.main:app --host 0.0.0.0 --port 8000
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

# Extract all PDFs in input_pdfs/ (3-way router + garbled-text Surya OCR fallback)
docker compose --profile gpu run --rm ocr python -m src.cli.pdf_extractor

# Force 300 DPI Surya OCR on every page (saves raw text to extracted_texts/ + JSON to extracted_jsons/)
docker compose --profile gpu run --rm ocr python -m src.cli.pdf_extractor --force-ocr

# Extract only specific Act(s) or overwrite existing outputs
docker compose --profile gpu run --rm ocr python -m src.cli.pdf_extractor --act company_act_2063 --reextract

# Re-parse saved extracted_texts/*.txt -> JSON without re-running GPU OCR (< 1s)
python -m src.cli.pdf_extractor --from-text

# Optional: control front-matter metadata extraction & boundary repair
python -m src.cli.pdf_extractor --from-text --metadata-pages 3 --refresh-metadata
python -m src.cli.pdf_extractor --from-text --no-llm-metadata
python -m src.cli.pdf_extractor --from-text --llm-repair

# Interactive menu on GPU
docker compose --profile gpu run --rm -it ocr python -m src.cli.menu
```

---

## 4. Pipeline Ingestion, NER, Search & Evaluation CLIs

Run inside Docker (`docker compose exec rag ...`) or locally (`.\.venv\Scripts\python.exe ...`):

### Qdrant Ingestion (`src.cli.ingest`)
```powershell
# Embed & upsert changed *_dataset.json Acts (uses .ingest_manifest.json SHA-256 cache)
python -m src.cli.ingest

# Force re-embed unchanged datasets or drop & recreate collection
python -m src.cli.ingest --force
python -m src.cli.ingest --recreate
python -m src.cli.ingest --qdrant-url http://localhost:6333
```

### NER Extraction (`src.cli.extract_ner`)
```powershell
# Preview ClauseFilter statistics without making any LLM calls
python -m src.cli.extract_ner -i extracted_jsons/company_act_2063_dataset.json --filter-only

# Auto-select local Ollama if running, else configured OpenAI-compatible API LLM
python -m src.cli.extract_ner -i extracted_jsons/company_act_2063_dataset.json

# Force OpenAI-compatible API LLM (uses LLM_NER_MODEL or LLM_MODEL unless --llm-model is passed)
python -m src.cli.extract_ner -i extracted_jsons/company_act_2063_dataset.json --provider llm --llm-model gemini-3.5-flash-lite --delay 1.0

# Force local Ollama (defaults to OLLAMA_MODEL / OLLAMA_HOST)
python -m src.cli.extract_ner -i extracted_jsons/company_act_2063_dataset.json --provider ollama --ollama-model qwen2.5:3b --ollama-host http://localhost:11434

# Enable contiguous sub-clause context windowing, custom output path, or test batch limit
python -m src.cli.extract_ner -i extracted_jsons/company_act_2063_dataset.json --provider llm --use-windowing --batch-size 20 -o ner_outputs/sample_ner.json
```

### Neo4j Graph Ingestion & Query (`src.cli.ingest_graph`, `src.cli.query_graph`)
```powershell
# Ingest all NER JSON outputs from ner_outputs/ into Neo4j
python -m src.cli.ingest_graph

# Clear graph first or ingest a specific file
python -m src.cli.ingest_graph --clear
python -m src.cli.ingest_graph -i ner_outputs/ner_results_company_act_2063_dataset.json

# Query Neo4j Procedures interactively or one-shot (processes, steps <name>, docs <name>, offices <name>, stats, cypher <query>)
python -m src.cli.query_graph
python -m src.cli.query_graph --query "processes"
```

### Vector Search & Agentic RAG Chat (`src.cli.search`, `src.cli.rag_chat`)
```powershell
# Raw hybrid search + optional cross-encoder reranking
python -m src.cli.search
python -m src.cli.search -q "कम्पनी दर्ता" --type hybrid --top-k 10 --act company_act_2063_dataset
python -m src.cli.search -q "दफा ४३" --no-rerank

# Interactive or one-shot Agentic RAG Chat
python -m src.cli.rag_chat
python -m src.cli.rag_chat -q "कम्पनी दर्ता कसरी गर्ने?" --rerank --show-context
python -m src.cli.rag_chat -q "दफा १६६ मा के व्यवस्था छ?" --no-graph --top-k 10 --type hybrid
```

### Retrieval & Legal QA Evaluation (`src.evaluation`)
```powershell
# Evaluate BGE-M3 retrieval (Dense, Sparse, Hybrid, optional Reranker)
python -m src.evaluation.evaluate_bge_m3
python -m src.evaluation.evaluate_bge_m3 --model BAAI/bge-m3 --skip-reranker --output outputs/eval_baseline.json
python -m src.evaluation.evaluate_bge_m3 --model models/bge-m3-nepali-legal --baseline outputs/eval_baseline.json --output outputs/eval_tuned.json

# Evaluate end-to-end Legal QA Section/Subsection Citation grounding
python -m src.evaluation.evaluate_legal_qa
```

---

## 5. Configuration Reference (`.env` / `src/config.py`)

| Variable | Role | Default |
|---|---|---|
| `LLM_BASE_URL` | OpenAI-compatible base URL (e.g. Groq, Gemini, OpenRouter, Ollama `/v1`) | `""` |
| `LLM_API_KEY` | Bearer API key for `LLM_BASE_URL` | `""` |
| `LLM_MODEL` | Primary chat / synthesis LLM model | `""` |
| `LLM_HELPER_MODEL` | Optional lighter/separate-TPM model for query translation & retrieval planning | `""` |
| `LLM_NER_MODEL` | Optional dedicated model for batch NER extraction (falls back to `LLM_MODEL`) | `""` |
| `LLM_FALLBACKS` | Optional JSON array of `{"base_url","api_key","model"}` failover endpoints | `""` |
| `LLM_TIMEOUT_SECONDS` | HTTP request timeout in seconds for LLM calls | `90` |
| `LLM_MAX_RETRIES`, `LLM_RETRY_BASE_SECONDS`, `LLM_RETRY_MAX_WAIT_SECONDS` | Rate-limit / transient retry and backoff settings | `4`, `2.0`, `60.0` |
| `OLLAMA_HOST`, `OLLAMA_MODEL` | Local Ollama endpoint and model for `extract_ner --provider auto/ollama` | `http://localhost:11434`, `qwen2.5:3b` |
| `EMBEDDING_MODEL` | HuggingFace repo ID or local merged checkpoint directory | `BAAI/bge-m3` |
| `QDRANT_URL`, `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` | Qdrant and Neo4j connection settings | `http://localhost:6333`, `bolt://localhost:7687`, `neo4j`, `neo4j_pass` |
| `ENABLE_RERANK`, `USE_GRAPH` | Enable cross-encoder reranking and Neo4j graph lookup in `web/main.py` | `False`, `False` (`compose.gpu.yaml` sets `ENABLE_RERANK=true`) |
| `ENABLE_QUERY_TRANSFORM`, `ENABLE_CLAIM_VERIFICATION` | Toggle `QueryTransformer` and `VerificationLayer` | `True`, `True` |
| `AGENT_MAX_LOOPS`, `AGENT_MAX_PROVISIONS`, `MAX_CONTEXT_TOKENS`, `MAX_SIBLINGS_PER_SECTION`, `MIN_RELEVANCE_SCORE` | Bounded retrieval & context budget controls | `2`, `8`, `3500`, `3`, `0.28` |

---

## 6. BGE-M3 Contrastive Dataset Prep & Colab LoRA Fine-Tuning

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

# 5. Set EMBEDDING_MODEL=models/bge-m3-nepali-legal in .env and rebuild Qdrant
python -m src.cli.ingest --recreate
```

Interactive Colab workflow notebook: [`notebooks/bge_m3_colab_training.ipynb`](../notebooks/bge_m3_colab_training.ipynb).

---

## 7. Testing, Linting & Validation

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

## 8. Git & GitHub CLI Helpers

> Note: `tests/` is listed in `.gitignore`, so new test files must be staged with `git add -f`.

```powershell
# Stage new/modified test files
git add -f tests/test_*.py

# Check PR CI status
gh pr checks <pr-number> --watch --interval 5
```
