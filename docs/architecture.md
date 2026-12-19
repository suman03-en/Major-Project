# System Architecture — BizGuide

**BizGuide: A Knowledge-Driven Business Registration Navigation and Agentic Platform Using RAG and LLM** combines a hierarchical Nepali legal **Provision** store, a procedural **Neo4j** knowledge graph, an agentic retrieval loop, and a deterministic post-generation **VerificationLayer** behind a streaming FastAPI Web UI.

---

## 1. Whole-System Architecture Diagram

![BizGuide Whole-System Architecture](figures/system_architecture.png)

### Interactive Mermaid View

```mermaid
flowchart TB
    subgraph OFFLINE["1. Offline Knowledge Ingestion & Indexing"]
        direction LR
        PDF["Nepali Legal PDFs<br/>(input_pdfs/)"] --> EXT["3-Way PdfExtractor<br/>(unicode / legacy / 300 DPI Surya OCR)"]
        EXT --> TXT["Paged Text + .meta.json<br/>(extracted_texts/)"]
        TXT --> CLN["TextCleaner + MetadataExtractor<br/>(7-Tier Authority Tier)"]
        CLN --> FMT["RegexFormatter + Validator<br/>(Act -> Ch -> Sec -> Sub -> Clause -> Sub-cl)"]
        FMT --> JSON["Structured Provisions<br/>(extracted_jsons/)"]
        JSON --> EMB["LegalChunkEmbedder<br/>(BAAI/bge-m3: Dense 1024-d + Sparse)"]
        EMB --> QDRANT[("Qdrant Vector DB<br/>nepali_legal_chunks")]
        JSON --> NER["ClauseFilter + NERExtractor<br/>(Ollama / API LLM)"]
        NER --> NEO4J[("Neo4j Knowledge Graph<br/>Process -> Step -> Office/Doc/Fee")]
    end

    subgraph ONLINE["2. Online Agentic Query & Retrieval"]
        direction LR
        USER["User Query<br/>(Devanagari / English / Roman)"] --> WEB["FastAPI + BizGuide Web UI<br/>(SSE /query/stream)"]
        WEB --> AGENT["LegalAgent"]
        AGENT --> INTENT["IntentClassifier<br/>(PROCEDURAL / LEGAL_FACT / DOC_PREP / FOLLOW_UP / OOS)"]
        INTENT --> QT["QueryTransformer<br/>(SIMPLE / BROAD / MULTI_PART -> 1-3 NE queries)"]
        QT --> RET["IterativeRetriever<br/>(<=2 loops, <=8-10 provisions, RRF)"]
        RET <-->|"search_clauses / fetch_section"| QDRANT
        RET <-->|"optional bge-reranker-v2-m3"| RERANK["CrossEncoderReranker"]
        RET <-->|"search_graph"| NEO4J
    end

    subgraph VERIFY["3. Generation & Deterministic Verification"]
        direction LR
        RAG["RAGPipeline<br/>(Token-Budgeted Context + 10-Field Prompt)"] --> LLM["StandardLLMClient / FallbackLLMClient<br/>(OpenAI-Compatible Primary + Helper)"]
        LLM --> VER["VerificationLayer (Zero-LLM)<br/>Temporal · Citations · Authority · Conditionality · Conflicts"]
        VER --> AUDIT["Optional audit_claims()<br/>(ENABLE_CLAIM_VERIFICATION)"]
    end

    subgraph SUPPORT["4. Persistence, Evaluation & Fine-Tuning"]
        direction LR
        SQLITE[("SQLiteSessionStore<br/>(data/chat_history.db)")]
        EVAL["Evaluation Suite<br/>(evaluate_bge_m3, evaluate_legal_qa, plot_results)"]
        TRAIN["BGE-M3 LoRA Trainer<br/>(src/training/, Colab notebook)"]
    end

    RET --> RAG
    AUDIT --> WEB
    WEB <--> SQLITE
    JSON -.-> EVAL
    JSON -.-> TRAIN
```

---

## 2. Subsystem Architecture & Figures

### 2.1 PDF Extraction, Cleaning & Hierarchical Formatting (`src/extraction/`)
Converts digital Unicode, legacy-font (Preeti, Kantipur, Kalimati, Fontasy, Sagarmatha), and scanned Nepali PDFs into validated, self-contained **Provisions** with two-stage caching (`extracted_texts/` → `extracted_jsons/`).

![PDF Extraction Pipeline](figures/pdf_extraction.png)

- **3-Way Routing (`PdfExtractor`)**: Direct PyMuPDF extraction when Devanagari ratio >= 0.30, span-level legacy font conversion, or 300 DPI Surya OCR (GPU-accelerated via `--profile gpu`). Corrupted pages automatically fall back to Surya OCR (`is_garbled_nepali_text()`), or `--force-ocr` runs OCR unconditionally.
- **Metadata & Authority Resolution (`metadata_extractor.py`)**: Extracts Pydantic-validated `ActMetadata` from front matter (cached in `.meta.json`) and maps each instrument to a 7-level `AUTHORITY_TIERS` rank (`1: Constitution` → `7: Secondary`) and `REQUIREMENT_CATEGORIES` (`Statutory`, `Regulatory`, `Administrative`, `Practical recommendation`).
- **Hierarchical Structuring (`RegexFormatter` & `validator.py`)**: Preserves `preamble`, `anusuchi`, `ch`, `sec`, `sub`, `clause`, `sub_cl`, `provisos`, `explanations`, `amendment_note`, internal `refs`, and `section_summary` chunks.
- See deep dive: [Extraction Pipeline](modules/extraction.md).

### 2.2 Contextual Embedding & Hybrid Vector Search (`src/embedding/`)
Enriches each **Provision** with its statutory hierarchy path before generating both semantic (Dense) and lexical (Sparse) vectors for Qdrant.

![Contextual Embedding](figures/contextual_embedding.png)

![Hybrid Search and Reranking](figures/hybrid_search.png)

- **Dual-Vector Representation (`LegalChunkEmbedder`)**: Uses `BAAI/bge-m3` (configurable via `EMBEDDING_MODEL`) to produce 1024-dim cosine Dense vectors and named `"sparse"` lexical weights.
- **Hybrid Search & Exact Lookup (`QdrantVectorStore`)**: Combines Dense + Sparse via `Prefetch` + Reciprocal Rank Fusion (`Fusion.RRF`), supports `act_source` / `authority_tiers` / `requirement_category` filtering, exact `fetch_section()`, and SHA-256 idempotent ingestion (`extracted_jsons/.ingest_manifest.json`).
- **Optional Cross-Encoder Reranking (`CrossEncoderReranker`)**: Scores top Hybrid candidates using `BAAI/bge-reranker-v2-m3` directly via HuggingFace `AutoModelForSequenceClassification` (`ENABLE_RERANK=true`).
- See deep dive: [Embedding Pipeline](modules/embedding.md).

### 2.3 Procedural Knowledge Graph (`src/knowledge_base/`)
Extracts step-by-step administrative **Procedures** (`Process → Step`) linking offices, required documents, fees, durations, and source Provisions into Neo4j.

![NER and Knowledge Graph](figures/ner_graph.png)

- **Pre-Filtering (`ClauseFilter`)**: Screens Provisions via procedural-verb gates and 5 keyword groups (`office`, `document`, `process`, `fee`, `duration`) before invoking any LLM.
- **Dual-Provider Extraction (`NERExtractor`)**: Supports `--provider {auto,ollama,llm}` with JSON repair, step fragment filtering, and contiguous sub-clause windowing.
- **Graph Persistence (`Neo4jGraphStore`)**: Stores `:Act`, `:Process`, `:Step`, `:Office`, `:Document`, and `:Fee` nodes with uniqueness constraints and queries via Nepali suffix stemming (`_nepali_stem()`).
- See deep dive: [Knowledge Base & NER](modules/knowledge_base.md).

### 2.4 Agentic Orchestration, RAG & LLM Layer (`src/agent/`, `src/rag/`, `src/llm/`)

![Agentic RAG Orchestration and Multi-Turn Streaming Flow](figures/agentic_rag_pipeline.png)

- **`IntentClassifier`**: Sub-millisecond keyword classifier (`GREETING`, `PROCEDURAL`, `LEGAL_FACT`, `DOCUMENT_PREP`, `FOLLOW_UP`, `HYBRID`, `OUT_OF_SCOPE`, `UNKNOWN` with helper-LLM escalation).
- **`QueryTransformer`**: Classifies **Query Shape** (`SIMPLE`, `BROAD`, `MULTI_PART` behind a pluggable `QueryTypeClassifier` seam) and emits 1–3 focused Nepali Devanagari search queries.
- **`IterativeRetriever`**: Bounded multi-round retrieval (`AGENT_MAX_LOOPS`, `AGENT_MAX_PROVISIONS`) executing `search_clauses`, `fetch_section`, and `search_graph` with RRF fusion.
- **`RAGPipeline`**: Auto-fetches explicit `दफा`/`Section` citations, expands English legal terms, prioritizes by Authority Tier, expands parent-section siblings, packs history + Procedures + Provisions within `MAX_CONTEXT_TOKENS`, and synthesizes answers using 10-field Markdown tables.
- **`StandardLLMClient` / `FallbackLLMClient`**: Provider-agnostic OpenAI-compatible REST + SSE client with `LLM_HELPER_MODEL`, `LLM_NER_MODEL`, `LLM_FALLBACKS`, header-aware exponential backoff, and endpoint cooldowns.
- See deep dive: [Agent, RAG, LLM & Web UI](modules/agent_and_rag.md).

### 2.5 Deterministic Verification Layer (`src/rag/verifier.py`)

![Deterministic VerificationLayer Pipeline](figures/verification_layer.png)

Runs zero-LLM post-generation validation against active retrieved Provisions and Procedures:
- **Temporal Status**: Flags `repealed` / `amended` Provisions.
- **Citation Grounding**: Validates Sections (`(?<!उप)दफा`), Subsections, Clauses (including inline `, (झ)` and chained `(2)(क)` markers in verbatim `section_summary` chunks), Sub-clauses, Acts, and Act–Section pairs.
- **Claim Grounding**: Skips retrieval meta-commentary, verifies numeric figures and cross-lingual token overlap, and deduplicates citation-only `Unsupported Claim [Unverified]` lines already covered by `Verification Notice`.
- **Authority, Conditionality & Conflicts**: Flags subordinate (`tier >= 3`) sources labeled `Statutory`, omitted provisos/exceptions (supporting both Nepali and English signals in prose and tables), and unreconciled Act vs. Directive numeric divergence.
- Optional `audit_claims()` helper-LLM check when `ENABLE_CLAIM_VERIFICATION=True`.
- See deep dive: [Verification Layer](modules/verifier.md).

### 2.6 Persistence & BizGuide Web UI (`web/`, `src/agent/session_store.py`)
- **Backend (`web/main.py`)**: FastAPI app serving `/`, `/query`, SSE `/query/stream` (`step`, `token`, `final`, `error`), `/conversations` CRUD, and `/health`.
- **Storage**: `SQLiteSessionStore` (`data/chat_history.db`) persists sessions, messages, citations, thinking steps, and active Procedure state.
- **Frontend (`web/templates/`, `web/static/`)**: 3-pane responsive layout with searchable date-grouped conversation sidebar, Dark/Light themes, streaming Markdown (`marked` + `DOMPurify`), 10-field accessible tables, Procedure progress cards, clickable Citation chips, and the 2-tab **Citations & Procedure Inspector** drawer.

---

## 3. Deployment Topology (Docker CPU + Optional GPU)

![BizGuide Docker Deployment Topology](figures/deployment_topology.png)

```mermaid
flowchart LR
    subgraph CPU["Default Stack (compose.yaml)"]
        RAG["rag container (:8000)<br/>Dockerfile + requirements-dev.txt<br/>ENABLE_RERANK=false"]
        QD["qdrant (:6333)<br/>qdrant_storage volume"]
        N4J["neo4j (:7474 / :7687)<br/>neo4j_data volume"]
        VOL["Bind Mounts:<br/>./src, ./input_pdfs, ./extracted_texts,<br/>./extracted_jsons, ./ner_outputs, ./datasets, ./data"]
    end

    subgraph GPU["Optional GPU Overlays"]
        RAG_GPU["compose.gpu.yaml<br/>Dockerfile.gpu + 1 NVIDIA GPU<br/>ENABLE_RERANK=true"]
        OCR["--profile gpu (ocr service)<br/>Surya OCR 300 DPI<br/>torch 2.5.1+cu121"]
    end

    RAG <--> QD
    RAG <--> N4J
    RAG --- VOL
    RAG_GPU -.->|"replaces rag build"| RAG
    OCR --- VOL
```

> **Note**: In `compose.yaml`, `./src` is bind-mounted into `rag` (Python changes apply on restart), whereas `./web` is copied into the image (web UI edits require `docker compose up -d --build`).

---

## 4. Related Documentation

- [Documentation Index](index.md)
- [Workflows & Data Flow](workflows.md)
- [Commands Reference](commands.md)
- [Evaluation Module](modules/evaluation.md)
- [Glossary](../GLOSSARY.md)
- [Implementation Status](../IMPLEMENTATION_STATUS.md)
