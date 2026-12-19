# BizGuide Documentation

Welcome to the documentation for **BizGuide: A Knowledge-Driven Business Registration Navigation and Agentic Platform Using RAG and LLM**. This project processes Nepali legal **Acts** (specifically in the business registration and corporate law domain), structures statutory **Provisions** hierarchically, and powers a grounded, multi-turn conversational legal assistant backed by Hybrid Vector Search, a Neo4j Procedural Knowledge Graph, and deterministic verification.

## Overview

The system handles Nepali legal texts in Devanagari, Romanized Nepali, and English. It preserves statutory hierarchy (`Act → Chapter → Section → Sub-section → Clause → Proviso/Explanation`) so retrieved **Provisions** carry exact **Citations** and temporal status.

### Core Capabilities
1. **PDF Extraction & Two-Stage Formatting**: Extracts digital Unicode, legacy-font (Preeti, Kantipur, Kalimati, Fontasy, Sagarmatha), and scanned Nepali **Acts** using PyMuPDF 3-way page routing + **300 DPI Surya OCR** (with automatic garbled-text OCR fallback and `--force-ocr`), saving intermediate `=== PAGE N ===` text (`extracted_texts/`), extracting front-matter Act metadata (LLM with cached `.meta.json` sidecar or regex fallback), and validating structured **Provisions** (`extracted_jsons/`).
2. **Context-Aware Hybrid Search**: Embeds **Provisions** with `BAAI/bge-m3` (1024-dim Dense + Sparse lexical weights, or a custom `EMBEDDING_MODEL` checkpoint) in **Qdrant** (`nepali_legal_chunks`) with RRF fusion, optional `BAAI/bge-reranker-v2-m3` reranking, and exact **Section** lookup (`fetch_section`).
3. **Procedural Knowledge Graph**: Uses **Neo4j** to store administrative **Procedures** (`Process → Step` linking required documents, offices, fees, durations, and source Provisions) matched with Nepali stem/prefix overlap.
4. **Query Transformation & Agentic Retrieval**: Pluggable `QueryTransformer` (**Query Shapes**: `SIMPLE`, `BROAD`, `MULTI_PART`) with a `QueryTypeClassifier` seam for future mBERT integration, paired with bounded `IterativeRetriever` (`AGENT_MAX_LOOPS`, `AGENT_MAX_PROVISIONS`) and deterministic `VerificationLayer` **Citation** grounding.
5. **BizGuide Web UI & Persistent Conversations**: FastAPI SSE streaming UI (`web/`) backed by `SQLiteSessionStore` (`data/chat_history.db`), featuring date-grouped **Conversations** with search filter, inline rename, `<dialog>` delete confirmation, Dark/Light themes, live thinking steps, **Procedure** progress cards, clickable **Citation** chips, and a two-tab **Citations & Procedure Inspector** drawer.

### Tech Stack
- **OCR Engine**: PyMuPDF 3-way page router + **300 DPI Surya OCR** (GPU-accelerated via optional `--profile gpu`)
- **Embeddings & Reranker**: `BAAI/bge-m3` (Dense + Sparse) and `BAAI/bge-reranker-v2-m3`
- **Vector Database**: Qdrant (`nepali_legal_chunks`)
- **Knowledge Graph**: Neo4j 5 Community
- **LLM Client**: Provider-agnostic OpenAI-compatible HTTP client (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_HELPER_MODEL`, `LLM_NER_MODEL`, `LLM_FALLBACKS`, `LLM_TIMEOUT_SECONDS`), plus optional local Ollama (`OLLAMA_HOST`, `OLLAMA_MODEL`) for batch NER extraction
- **Web & Persistence**: FastAPI, Jinja2, modular ES-module JS/CSS, SQLite (`data/chat_history.db`)
- **Tooling & CI**: `uv`, `ruff`, `unittest`, GitHub Actions

## Documentation Structure

1. [**Architecture Overview**](architecture.md): Whole-system architecture diagram, subsystem figures, and Docker CPU/GPU topology.
2. [**Commands Reference**](commands.md): All Docker (CPU & GPU OCR), local `.venv`, pipeline CLI, evaluation, training, test, and lint commands in one place.
3. [**Workflows**](workflows.md): End-to-end data flow from PDF **Acts** to grounded answers and **Citations**.
4. **Module Deep Dives**:
   - [Extraction Pipeline](modules/extraction.md): How PDFs become hierarchical JSON **Provisions**.
   - [Embedding Pipeline](modules/embedding.md): How JSON **Provisions** become Dense + Sparse vectors in Qdrant.
   - [Knowledge Base & NER](modules/knowledge_base.md): How **Procedures** are extracted and stored in Neo4j.
   - [Agent, RAG, LLM & Web UI](modules/agent_and_rag.md): Query transformation, verification, SQLite **Conversation** continuity, and Web UI.
   - [Verification Layer](modules/verifier.md): Deterministic citation, temporal, authority-tier, conditionality, conflict, and claim verification.
   - [CLI Orchestration](modules/cli.md): CLI scripts in `src/cli/`.
   - [Evaluation Module](modules/evaluation.md): Retrieval accuracy benchmarks (MRR, NDCG) and Legal QA citation evaluation.
5. **Architecture Decisions (ADRs)**:
   - [ADR 0001](adr/0001-iterative-rag-retrieval-loop.md): Bounded Iterative RAG Retrieval Loop.
   - [ADR 0002](adr/0002-tiered-tpm-budget-and-backoff.md): Tiered TPM Budget and Rate-Limit Backoff.
   - [ADR 0003](adr/0003-two-stage-ocr-text-and-provision-schema.md): Two-Stage OCR Text Intermediate and Self-Contained Provision Schema.
   - [ADR 0004](adr/0004-bge-m3-joint-contrastive-finetuning.md): Joint Dense and Sparse Contrastive Fine-Tuning for BGE-M3.
   - [ADR 0005](adr/0005-llm-front-matter-metadata-extraction.md): LLM Front-Matter Metadata Extraction with Cached Sidecar.
   - [ADR 0006](adr/0006-parent-section-grounding-and-authority-hierarchy.md): Parent-Section Grounding, Authority Hierarchy, and 10-Field Structured Answers.
