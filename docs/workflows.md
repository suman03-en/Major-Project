# Workflows & Data Flow

This document outlines the four end-to-end pipelines of **BizGuide: A Knowledge-Driven Business Registration Navigation and Agentic Platform Using RAG and LLM** and how data flows from raw PDF **Acts** to grounded answers, **Citations**, and **Procedures**.

---

## 1. PDF Extraction & Structuring Pipeline
**Goal:** Convert digital, legacy-font, and scanned Nepali legal PDF **Acts** into validated, hierarchical JSON **Provisions**.

**Flow (`src/cli/pdf_extractor.py`):**
1. **Input**: PDF **Acts** placed in `input_pdfs/` (or existing paged `.txt` files in `extracted_texts/` via `--from-text`).
2. **3-Way Page Routing (`src/extraction/extractor.py`)**: `PdfExtractor` inspects each page and routes it to:
   - `unicode`: Direct PyMuPDF text extraction for clean Unicode PDFs.
   - `legacy`: Span-level Preeti/Kantipur/Kalimati/Fontasy/Sagarmatha font conversion to Devanagari Unicode.
   - `ocr`: **300 DPI Surya OCR** (cropped top header strip, row-sorted lines, GPU-accelerated via `--profile gpu`).
   Pages classified as `unicode` or `legacy` that fail `is_garbled_nepali_text()` automatically fall back to Surya OCR; `--force-ocr` runs Surya OCR on every page. Raw paged text (`=== PAGE N ===`) is saved to `extracted_texts/<act_slug>.txt` for fast `--from-text` re-parsing.
3. **Cleaning (`src/extraction/cleaner.py`)**: `TextCleaner` normalizes Unicode and applies Devanagari morphological/diacritic OCR rules.
4. **Act Metadata Extraction (`src/extraction/metadata_extractor.py`)**: Slices up to `--metadata-pages` (default `3`) of front-matter text and calls `create_llm_client()` to populate a Pydantic-validated `ActMetadata` schema (cached to `extracted_texts/<act_slug>.meta.json`; skipped with `--no-llm-metadata` or refreshed with `--refresh-metadata`), falling back to `extract_metadata_from_text()` heuristics offline.
5. **Hierarchy Formatting & Validation (`src/extraction/formatter.py`, `src/extraction/validator.py`)**: `RegexFormatter` parses Nepali statutory hierarchy (`परिच्छेद`, `दफा`, `उपदफा`, `खण्ड`, `तर`, `स्पष्टीकरण`) into self-contained **Provisions** (`act_slug`, `act_title`, `citation`, `page`, `hierarchy`, `status`). `validate_dataset()` checks Section continuity, and opt-in `--llm-repair` repairs flagged missing-Section boundaries.
6. **Output**: Structured JSON written to `extracted_jsons/<act_slug>_dataset.json`.

---

## 2. Ingestion & Embedding Pipeline
**Goal:** Encode structured **Provisions** into multi-vector representations and upsert them into Qdrant.

**Flow (`src/cli/ingest.py`):**
1. **Input & Idempotency**: Reads `*_dataset.json` files from `extracted_jsons/`. Computes SHA-256 hashes against `extracted_jsons/.ingest_manifest.json` to skip unchanged **Acts** unless `--force` or `--recreate` is passed.
2. **Hierarchy Context Enrichment (`src/embedding/embedder.py`)**: `LegalChunkEmbedder.build_embedding_texts()` prepends each **Provision** with its Act title, Chapter, **Section**, and Sub-section path before encoding.
3. **Multi-Vector Embedding (`src/embedding/embedder.py`)**: Passes enriched text through `EMBEDDING_MODEL` (default `BAAI/bge-m3`, or a fine-tuned merged checkpoint) to produce:
   - A 1024-dimensional **Dense** vector (semantic similarity).
   - **Sparse** lexical weights (exact Nepali/legal term matching).
4. **Qdrant Upsert (`src/embedding/vector_store.py`)**: `QdrantVectorStore` upserts Dense + Sparse vectors and **Provision** payloads into the `nepali_legal_chunks` collection.

---

## 3. Agentic RAG, Hybrid Search & Verification Pipeline
**Goal:** Transform user queries, retrieve grounded **Provisions** and **Procedures**, synthesize streaming answers, verify **Citations**, and persist **Conversations**.

**Flow (`src/agent/agent.py`, `src/rag/rag_pipeline.py`, `web/main.py`):**
1. **Intent & Query Transformation**:
   - `IntentClassifier` (`src/agent/intent_classifier.py`) routes greetings, out-of-scope queries, `PROCEDURAL`, `LEGAL_FACT`, `DOCUMENT_PREP`, and follow-ups (with conversation rewrite for multi-turn continuity).
   - `QueryTransformer` (`src/agent/query_transformer.py`) classifies **Query Shape** (`SIMPLE`, `BROAD`, `MULTI_PART` via a pluggable `QueryTypeClassifier` seam) and translates/expands/decomposes the query into 1–3 focused Nepali Devanagari search queries using `LLM_HELPER_MODEL` (falling back to `LLM_MODEL`).
2. **Bounded Iterative Retrieval (`src/agent/iterative_retriever.py`)**:
   - Runs up to `AGENT_MAX_LOOPS` (default `2`) retrieval rounds bounded by `AGENT_MAX_PROVISIONS` (default `8`), combining:
     - `search_clauses`: Qdrant Dense + Sparse Prefetch with Reciprocal Rank Fusion (RRF) and optional `CrossEncoderReranker` (`BAAI/bge-reranker-v2-m3` when `ENABLE_RERANK=true`).
     - `fetch_section`: Direct **Section** lookup when a query or cross-reference names `दफा <num>` / `Section <num>`.
     - `search_graph`: Neo4j **Procedure** lookup (`Process → Step`) when `USE_GRAPH=true`.
   - `ProcedureNavigator` (`src/agent/procedure_navigator.py`) tracks active step-by-step **Procedure** progress across turns.
3. **Budgeted Context Assembly & Provider-Agnostic LLM Generation (`src/llm/llm_client.py`)**:
   - `RAGPipeline` trims context to `MAX_CONTEXT_TOKENS` (default `3500`), caps siblings via `MAX_SIBLINGS_PER_SECTION`, and filters low-scoring hits via `MIN_RELEVANCE_SCORE`.
   - `StandardLLMClient` (and `FallbackLLMClient` when `LLM_FALLBACKS` is configured) streams tokens from any OpenAI-compatible `POST <LLM_BASE_URL>/chat/completions` endpoint with `LLM_TIMEOUT_SECONDS` and rate-limit exponential backoff.
4. **Deterministic Verification (`src/rag/verifier.py`)**: `VerificationLayer` checks **Provision** temporal status (`status != "active"`), verifies **Section** and **Act** grounding, and attaches deduplicated **Citations** (`Act, Section/Subsection`) filtered to only the **Provisions** actually cited in the answer.
5. **Persistence & BizGuide Web UI (`src/agent/session_store.py`, `web/main.py`)**:
   - Turns, **Citations**, thinking steps, and active **Procedure** state are persisted as **Conversations** in `SQLiteSessionStore` (`data/chat_history.db`).
   - `web/main.py` streams SSE events (`step`, `token`, `final`, `error`) via `POST /query/stream` and exposes `/conversations` CRUD endpoints to the modular Web UI (`web/templates/`, `web/static/`), rendering live thinking steps, **Procedure** progress cards, clickable **Citation** chips, the two-tab **Citations & Procedure Inspector** drawer, a date-grouped **Conversation** sidebar with search filter, inline rename, `<dialog>` delete confirmation, and Dark/Light themes.

---

## 4. Named Entity Recognition (NER) & Neo4j Knowledge Graph Pipeline
**Goal:** Extract structured administrative **Procedures** (steps, offices, required documents, fees, durations, prerequisites) from statutory **Provisions** and load them into Neo4j.

**Flow (`src/cli/extract_ner.py`, `src/cli/ingest_graph.py`):**
1. **Input**: Structured `*_dataset.json` files in `extracted_jsons/`.
2. **Pre-Filtering (`src/knowledge_base/ner_filter.py`)**: `ClauseFilter` scores every **Provision** using Nepali keyword groups (`office`, `document`, `process`, `fee`, `duration`) and procedural verb detection (`पर्नेछ`, `गर्नेछ`, etc.), skipping non-procedural clauses (`--filter-only` previews stats with zero LLM calls). Optional `--use-windowing` merges contiguous sub-clauses before extraction, and `--batch-size N` caps the number of **Provisions** processed.
3. **Dual-Provider LLM Extraction (`src/knowledge_base/ner_extractor.py`)**: `NERExtractor` supports `--provider {auto,ollama,llm}`:
   - `ollama`: Local Ollama (`OLLAMA_HOST`, `OLLAMA_MODEL`, default `qwen2.5:3b`) with JSON format mode and `0.0s` default `--delay`.
   - `llm`: Dedicated OpenAI-compatible client via `create_ner_llm_client()` (`LLM_NER_MODEL` or fallback to `LLM_MODEL` / `--llm-model`) with `1.0s` default `--delay`.
   - `auto` (default): Uses local Ollama if reachable, otherwise falls back to the configured API LLM.
4. **Schema Validation & Output (`src/knowledge_base/schemas.py`)**: Outputs are validated against Pydantic schemas (`NERPipelineResult`, `ExtractedEntity`, `ProcessStep`, `OfficeEntity`, `PriceFee`) and saved to `ner_outputs/`.
5. **Graph Ingestion (`src/cli/ingest_graph.py`, `src/knowledge_base/graph_store.py`)**: `Neo4jGraphStore` ingests `ner_outputs/*.json` (`--clear` to reset first) into **Procedures** (`Process → Step` relationships linking offices, required documents, fees, durations, prerequisites, and source **Provisions**), inspectable via `python -m src.cli.query_graph`.
