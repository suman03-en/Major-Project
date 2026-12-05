# Nepali Legal RAG Pipeline

Welcome to the documentation for the **Nepali Legal Document RAG Pipeline**. This project processes Nepali legal documents (specifically in the business registration and corporate law domain), extracts and structures statutory provisions hierarchically, and powers a grounded, multi-turn conversational legal assistant backed by Hybrid Vector Search, a Neo4j Procedural Knowledge Graph, and deterministic verification.

## Overview

The system handles the complexities of Nepali legal texts in Devanagari, Romanized Nepali, and English. It preserves statutory hierarchy (`Act → Chapter → Section → Sub-section → Clause → Proviso/Explanation`) so retrieved provisions carry exact citations and context.

### Core Capabilities
1. **PDF Extraction & Formatting**: Extracts digital Unicode, legacy-font, and scanned Nepali PDFs using PyMuPDF + **300 DPI Surya OCR** (with automatic garbled-text OCR fallback and `--force-ocr`), cleaning and structuring them into hierarchical JSON.
2. **Context-Aware Hybrid Search**: Embeds Provisions with `BAAI/bge-m3` (1024-dim Dense + Sparse lexical weights) in **Qdrant** with RRF fusion, optional `BAAI/bge-reranker-v2-m3` reranking, and automatic exact-section lookup (`fetch_section`).
3. **Procedural Knowledge Graph**: Uses **Neo4j** to store administrative **Procedures** (steps, required documents, offices, fees, and timelines) matched with Nepali stem/prefix overlap.
4. **Query Transformation & Agentic Retrieval**: Pluggable `QueryTransformer` (`SIMPLE`, `BROAD` multi-query, `MULTI_PART` decomposition) with a `QueryTypeClassifier` seam for future mBERT integration, paired with bounded `IterativeRetriever` and deterministic `VerificationLayer`.
5. **Persistent Chat & Web UI**: FastAPI SSE streaming UI (`web/`) with `SQLiteSessionStore` multi-turn continuity, live thinking steps, and clickable inline-cited `Sources`.

### Tech Stack
- **OCR Engine**: PyMuPDF + **Surya OCR** (GPU-accelerated via optional `--profile gpu`)
- **Embeddings & Reranker**: `BAAI/bge-m3` (Dense + Sparse) and `BAAI/bge-reranker-v2-m3`
- **Vector Database**: Qdrant
- **Knowledge Graph**: Neo4j 5 Community
- **LLM Client**: Provider-agnostic OpenAI-compatible HTTP client (Groq, Google Gemini, Ollama) with `LLM_HELPER_MODEL` split and `LLM_FALLBACKS` failover
- **Web & Persistence**: FastAPI, Jinja2, modular ES-module JS/CSS, SQLite (`data/chat_history.db`)
- **Tooling & CI**: `uv`, `ruff`, `unittest`, GitHub Actions

## Documentation Structure

1. [**Commands Reference**](commands.md): All Docker (CPU & GPU OCR), local `.venv`, pipeline CLI, test, and lint commands in one place.
2. [**Workflows**](workflows.md): End-to-end data flow from PDFs to grounded answers.
3. **Module Deep Dives**:
   - [Extraction Pipeline](modules/extraction.md): How PDFs become hierarchical JSON.
   - [Embedding Pipeline](modules/embedding.md): How JSON becomes Dense + Sparse vectors in Qdrant.
   - [Knowledge Base & NER](modules/knowledge_base.md): How Procedures are extracted and stored in Neo4j.
   - [Agent, RAG, LLM & Web UI](modules/agent_and_rag.md): Query transformation, verification, SQLite continuity, and web UI.
   - [CLI Orchestration](modules/cli.md): CLI scripts in `src/cli/`.
   - [Evaluation Module](modules/evaluation.md): Retrieval accuracy benchmarks (MRR, NDCG).
4. **Architecture Decisions (ADRs)**:
   - [ADR 0001](adr/0001-iterative-rag-retrieval-loop.md): Bounded Iterative RAG Retrieval Loop.
   - [ADR 0002](adr/0002-tiered-tpm-budget-and-backoff.md): Tiered TPM Budget and Rate-Limit Backoff.
