# BizGuide: A Knowledge-Driven Business Registration Navigation and Agentic Platform Using RAG and LLM

A grounded legal and business-registration assistant for Nepal that combines statutory **Provision** retrieval with **Procedure** knowledge-graph navigation.

---

## Key Capabilities

1. **PDF Extraction & Two-Stage Formatting**: Extracts digital Unicode, legacy-font (Preeti, Kantipur, Kalimati, Fontasy, Sagarmatha), and scanned Nepali **Acts** using PyMuPDF 3-way page routing + **300 DPI Surya OCR** (with automatic garbled-text OCR fallback and `--force-ocr`). Saves intermediate paged text (`extracted_texts/`) and structures **Provisions** hierarchically (`Act → Chapter → Section → Sub-section → Clause → Provisos/Explanations`) into `extracted_jsons/`.
2. **Hybrid Vector Search & Reranking**: Embeds **Provisions** using `BAAI/bge-m3` (1024-dim Dense vectors + Sparse lexical weights, or a fine-tuned checkpoint via `EMBEDDING_MODEL`) and stores them in **Qdrant** (`nepali_legal_chunks`) with Reciprocal Rank Fusion (RRF) and optional `BAAI/bge-reranker-v2-m3` cross-encoder reranking.
3. **Procedural Knowledge Graph**: Extracts step-by-step **Procedures** (`Process → Step` linking offices, required documents, fees, durations, and source Provisions) via NER (`ClauseFilter` + `NERExtractor`) and ingests them into **Neo4j**.
4. **Agentic RAG & Deterministic Verification**: `LegalAgent` combines `QueryTransformer` (**Query Shapes**: `SIMPLE`, `BROAD`, `MULTI_PART`), bounded `IterativeRetriever` (`search_clauses`, `fetch_section`, `search_graph`), a provider-agnostic OpenAI-compatible LLM client (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_HELPER_MODEL`, `LLM_FALLBACKS`), and deterministic `VerificationLayer` grounding for deduplicated **Citations**.
5. **BizGuide Web UI (`web/`)**: FastAPI + SSE streaming chat interface backed by `SQLiteSessionStore` (`data/chat_history.db`), featuring date-grouped **Conversations** with search filter, inline rename, `<dialog>` delete confirmation, Dark/Light themes, **Procedure** progress cards, clickable **Citation** chips, and the two-tab **Citations & Procedure Inspector** drawer.

---

## Official Documentation

For the full architecture, command reference, and pipeline details, see the official docs:

- **[Documentation Index](docs/index.md)**
- **[Commands Reference](docs/commands.md)**
- **[Workflows & Data Flow](docs/workflows.md)**

---

## Docker Setup (Recommended)

`compose.yaml` decouples **CPU-only web/RAG serving** (default `rag` service + `qdrant` + `neo4j`) from **GPU-accelerated Surya OCR** (on-demand `--profile gpu` `ocr` service):

### 1. Default CPU Stack (Web App + Qdrant + Neo4j)
Start Qdrant (`:6333`), Neo4j (`:7474` / `:7687`), and the slim CPU-only `rag` container (`:8000`, using `requirements-dev.txt`, with `ENABLE_RERANK=false` by default):
```bash
docker compose up -d --build
```

Start the **BizGuide Web UI** inside the `rag` container:
```bash
docker compose exec rag uvicorn web.main:app --host 0.0.0.0 --port 8000
```

### 2. Optional GPU Reranker Stack (`compose.gpu.yaml`)
On machines with an NVIDIA GPU + NVIDIA Container Toolkit, layer [`compose.gpu.yaml`](compose.gpu.yaml) to build `rag` with CUDA (`Dockerfile.gpu`), reserve 1 GPU, and enable `CrossEncoderReranker` (`ENABLE_RERANK=true`):
```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
docker compose -f compose.yaml -f compose.gpu.yaml exec rag uvicorn web.main:app --host 0.0.0.0 --port 8000
```

### 3. On-Demand GPU Extraction (Surya OCR)
When extracting scanned Nepali PDFs on an NVIDIA GPU, use the `gpu` profile (`Dockerfile.gpu` + `requirements.txt` with `torch==2.5.1+cu121`):
```bash
docker compose --profile gpu run --rm ocr python -m src.cli.pdf_extractor
```
Extracted `.txt` files and `*_dataset.json` outputs are written to `./extracted_texts/` and `./extracted_jsons/`, which are shared with the `rag` container.

### 4. Interactive Menu & Pipeline CLIs
Use `-it` when running interactive CLI menus inside `rag`:
```bash
# Numbered interactive launcher for all pipeline & chat operations:
docker compose exec -it rag python -m src.cli.menu

# Agentic RAG Chat CLI:
docker compose exec -it rag python -m src.cli.rag_chat

# Raw Vector Search CLI:
docker compose exec -it rag python -m src.cli.search

# Neo4j Knowledge Graph Query CLI:
docker compose exec -it rag python -m src.cli.query_graph
```

Run pipeline ingestion commands inside `rag`:
```bash
# Embed & upsert Provisions into Qdrant:
docker compose exec rag python -m src.cli.ingest

# NER extraction (provider: auto, ollama, or llm):
docker compose exec rag python -m src.cli.extract_ner -i extracted_jsons/company_act_2063_dataset.json --provider llm

# Ingest NER Procedures into Neo4j:
docker compose exec rag python -m src.cli.ingest_graph
```

---

## Local Installation Setup (CPU Dev Environment)

For local development, unit tests, `ruff` linting, and running the FastAPI Web UI without Docker, use **Python 3.12** with `requirements-dev.txt` (CPU-only PyTorch; Python 3.13 is avoided because `transformers==4.44.2` / `tokenizers` lacks prebuilt 3.13 wheels):

1. Create a Python 3.12 virtual environment and install dependencies using [`uv`](https://docs.astral.sh/uv/):
   ```powershell
   uv venv .venv --python 3.12
   uv pip install -r requirements-dev.txt --index-strategy unsafe-best-match
   ```
   *(Note: `--index-strategy unsafe-best-match` lets `uv` resolve packages across both PyPI and PyTorch's CPU wheel index.)*

2. Copy `.env.example` to `.env` and configure your provider-agnostic OpenAI-compatible LLM endpoint and databases:
   - **Primary & Helper LLMs**: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, optional `LLM_HELPER_MODEL`, optional `LLM_NER_MODEL`, optional `LLM_FALLBACKS` JSON array, and `LLM_TIMEOUT_SECONDS`.
   - **Optional Local Ollama (for NER)**: `OLLAMA_HOST` (default `http://localhost:11434`), `OLLAMA_MODEL` (default `qwen2.5:3b`).
   - **Databases & Runtime**: `QDRANT_URL`, `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `EMBEDDING_MODEL`, `ENABLE_RERANK`, `USE_GRAPH`.

3. Run tests, linter, interactive menu, or the local Web UI:
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   .\.venv\Scripts\ruff.exe check src/ web/ tests/
   .\.venv\Scripts\python.exe -m src.cli.menu
   .\.venv\Scripts\uvicorn.exe web.main:app --reload
   ```
