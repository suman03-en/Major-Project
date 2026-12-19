# BizGuide: A Knowledge-Driven Business Registration Navigation and Agentic Platform Using RAG and LLM — Implementation Status & Roadmap

This document summarizes everything currently implemented across the repository and everything left to implement, train, ingest, or harden.

---

## Summary Snapshot

| Area | Status | Notes |
|---|---|---|
| PDF Extraction, Cleaning & Hierarchy Formatting | **Implemented** | 3-way routing (`unicode`, `legacy`, 300 DPI Surya OCR), `--force-ocr`, `.txt`/`.meta.json` two-stage cache, 7-tier `Authority Tier`, `sub_cl` & `amendment_note` support |
| Multi-Vector Embedding & Qdrant Hybrid Search | **Implemented** | `BAAI/bge-m3` Dense + Sparse, RRF fusion, `CrossEncoderReranker`, exact `fetch_section`, authority prioritization |
| Procedural Knowledge Graph (NER + Neo4j) | **Implemented** | `ClauseFilter`, dual-provider `NERExtractor` (Ollama / API LLM), `Neo4jGraphStore` with Nepali stemming |
| Agentic RAG, Query Transformation & Verification | **Implemented** | `IntentClassifier`, `QueryTransformer` (`SIMPLE`/`BROAD`/`MULTI_PART`), bounded `IterativeRetriever`, 10-field structured answers, deterministic + claim `VerificationLayer` |
| Persistent Multi-Turn Chat & Web UI | **Implemented** | FastAPI + SSE streaming, `SQLiteSessionStore` (`data/chat_history.db`), 3-pane ChatGPT-style UI, 2-tab Citations & Procedure Inspector |
| Contrastive Fine-Tuning & Evaluation Suite | **Tooling Implemented; Training Pending** | Dataset builder, LoRA trainer & Colab notebook ready; fine-tuned checkpoint not yet trained/exported |
| Query Router (Vector vs. Graph vs. Both) | **Pending** | Open GitHub Issue `#31` |
| Trained mBERT `QueryTypeClassifier` | **Pending** | Protocol seam exists in `src/agent/query_transformer.py`; `datasets/query_classification/` is empty |
| Multi-Act Corpus Expansion | **Partial** | Only `company_act_2063` and `company_nirdesika_2072` are ingested |

---

## Part 1: Implemented Features

### 1. PDF Extraction, Cleaning & Hierarchical Structuring (`src/extraction/`)
- **3-Way PDF Extraction & Surya OCR ([`src/extraction/extractor.py`](src/extraction/extractor.py))**:
  - `PdfExtractor` routes each page to `unicode` (PyMuPDF direct text when Devanagari ratio $\ge 0.30$), `legacy` (span-level conversion for `preeti`, `kantipur`, `kalimati`, `fontasy`, `sagarmatha`), or `ocr` (300 DPI Surya OCR with 7% top header strip crop and visual row-sorting).
  - Automatic `is_garbled_nepali_text()` fallback re-routes corrupted digital/legacy pages to Surya OCR; `--force-ocr` runs Surya OCR on every page.
  - Lazy Surya model loading and `torch.cuda.empty_cache()` VRAM cleanup (tuned for 4 GB VRAM in [`Dockerfile.gpu`](Dockerfile.gpu) and [`compose.yaml`](compose.yaml)).
- **Deterministic Post-OCR Cleaning ([`src/extraction/cleaner.py`](src/extraction/cleaner.py))**:
  - `TextCleaner.clean()` applies Unicode NFC normalization, removes PUA/control/invisible chars, `(cid:...)` markers, `www.lawcommission.gov.np` footers, and recurring amendment noise, and applies `_GENERAL_DEVANAGARI_OCR_RULES` + `NEPALI_LEGAL_OCR_FIXES`.
- **Two-Stage Intermediate & LLM Front-Matter Metadata ([`src/extraction/metadata_extractor.py`](src/extraction/metadata_extractor.py), [`src/cli/pdf_extractor.py`](src/cli/pdf_extractor.py))**:
  - Saves raw paged text (`=== PAGE N ===`) to `extracted_texts/<act_slug>.txt` for fast `--from-text` re-parsing without re-running GPU OCR.
  - Extracts Pydantic-validated `ActMetadata` & `AmendedRef` from front-matter pages via LLM (`--metadata-pages`, cached to `.meta.json`, `--refresh-metadata`) with regex fallback (`--no-llm-metadata`).
  - Resolves 7-level `AUTHORITY_TIERS` (`1: constitution` → `7: secondary`) and `REQUIREMENT_CATEGORIES` (`Statutory`, `Regulatory`, `Administrative`, `Practical recommendation`) via `resolve_authority_metadata()`.
- **Hierarchical Provision Parsing & Validation ([`src/extraction/formatter.py`](src/extraction/formatter.py), [`src/extraction/validator.py`](src/extraction/validator.py))**:
  - `RegexFormatter` parses `प्रस्तावना` (`preamble`), `अनुसूची` (`anusuchi`), `परिच्छेद` (`ch`), `दफा` (`sec` + `sec_suffix`), `उपदफा` (`sub`), `खण्ड` (`clause`), `उपखण्ड` (`sub_cl`), multiple `तर` (`provisos`), and `स्पष्टीकरण` (`explanations`).
  - Extracts inline marginal amendment footnotes (`amendment_note`), internal cross-references (`refs`), splits oversized blocks (`MAX_CHUNK_CHARS = 1200`), and generates deterministic `section_summary` Provisions.
  - `validate_dataset()` checks `duplicate_ids`, `disambiguated_ids`, `missing_sections`, `ch_without_sec`, and `tiny_chunks`; opt-in `--llm-repair` calls `repair_flagged_text_windows()`.
- **Zero-LLM Citizen Charter / Procedure Formatter ([`src/extraction/procedure_formatter.py`](src/extraction/procedure_formatter.py))**:
  - `ProcedureFormatter` parses narrative procedural guides and Markdown pipe tables into Qdrant-compatible Provisions (`procedure`, `procedure_step`) and Neo4j-ready `NERPipelineResult` structures.

### 2. Multi-Vector Embedding, Qdrant Store & Reranking (`src/embedding/`)
- **BGE-M3 Embedder ([`src/embedding/embedder.py`](src/embedding/embedder.py))**:
  - `LegalChunkEmbedder` wraps `BGEM3FlagModel` (configurable via `Settings.EMBEDDING_MODEL`, default `BAAI/bge-m3`) to emit 1024-dim Dense vectors and Sparse lexical weights over hierarchy-enriched text (`build_embedding_text()`), with deterministic UUID5 point IDs.
- **Qdrant Vector Store ([`src/embedding/vector_store.py`](src/embedding/vector_store.py))**:
  - Manages `nepali_legal_chunks` with Dense (`COSINE`) + named `"sparse"` vectors, `Prefetch` + Reciprocal Rank Fusion (`Fusion.RRF`), `act_source` / `authority_tiers` / `requirement_category` filtering, exact section lookup (`fetch_section`), and `:memory:` support for tests.
  - SHA-256 manifest caching (`extracted_jsons/.ingest_manifest.json`) in [`src/cli/ingest.py`](src/cli/ingest.py) skips unchanged datasets unless `--force` or `--recreate` is passed.
- **Cross-Encoder Reranker ([`src/embedding/reranker.py`](src/embedding/reranker.py))**:
  - `CrossEncoderReranker` scores top candidates using `BAAI/bge-reranker-v2-m3` with sigmoid normalization (toggled via `ENABLE_RERANK`).

### 3. Procedural Knowledge Graph & NER (`src/knowledge_base/`)
- **Pydantic Schemas & Pre-Filtering ([`src/knowledge_base/schemas.py`](src/knowledge_base/schemas.py), [`src/knowledge_base/ner_filter.py`](src/knowledge_base/ner_filter.py))**:
  - `ClauseFilter` applies a procedural-verb gate + 5 keyword groups (`office`, `document`, `process`, `fee`, `duration`) before LLM calls (`--filter-only` supported).
- **Dual-Provider NER Extractor ([`src/knowledge_base/ner_extractor.py`](src/knowledge_base/ner_extractor.py))**:
  - `NERExtractor` supports `--provider {auto,ollama,llm}` (`LLM_NER_MODEL` or `OLLAMA_MODEL`), JSON repair/cleaning, fragment step filtering, step renumbering, and contiguous sub-clause `build_context_window()`.
- **Neo4j Graph Store ([`src/knowledge_base/graph_store.py`](src/knowledge_base/graph_store.py))**:
  - `Neo4jGraphStore` ingests `:Act`, `:Process`, `:Step`, `:Office`, `:Document`, and `:Fee` nodes with uniqueness constraints and queries procedures using substring matching + Nepali suffix stemming (`_nepali_stem()`, `find_relevant_processes()`).

### 4. Provider-Agnostic LLM Client (`src/llm/`)
- **HTTP REST + SSE Client & Failover ([`src/llm/base.py`](src/llm/base.py), [`src/llm/llm_client.py`](src/llm/llm_client.py))**:
  - `BaseLLMClient` protocol implemented by `StandardLLMClient` and `FallbackLLMClient` for any OpenAI-compatible endpoint (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`).
  - Supports `LLM_HELPER_MODEL`, `LLM_NER_MODEL`, and `LLM_FALLBACKS` with same-provider `base_url`/`api_key` inheritance, header-aware exponential backoff (`Retry-After`, `x-ratelimit-reset-*`), single-request TPM overflow detection, and endpoint cooldowns (`60s` / `300s`).

### 5. Agentic Orchestration, RAG & Verification (`src/agent/`, `src/rag/`)
- **Intent Classification & Translation ([`src/agent/intent_classifier.py`](src/agent/intent_classifier.py), [`src/agent/translator.py`](src/agent/translator.py))**:
  - Deterministic `<1 ms` keyword `IntentClassifier` (`GREETING`, `PROCEDURAL`, `LEGAL_FACT`, `DOCUMENT_PREP`, `FOLLOW_UP`, `HYBRID`, `OUT_OF_SCOPE`, `UNKNOWN` with helper-LLM escalation in `LegalAgent`).
  - `QueryTranslator` provides zero-LLM script detection (`ne`, `en`, `roman`) and Romanized Nepali-to-Devanagari translation fallback when `ENABLE_QUERY_TRANSFORM=False`.
- **Pluggable Query Transformation ([`src/agent/query_transformer.py`](src/agent/query_transformer.py))**:
  - `QueryTransformer` classifies Query Shape (`SIMPLE`, `BROAD`, `MULTI_PART`) and generates 1–3 Nepali Devanagari `sub_queries` in a single helper-LLM call (toggled via `ENABLE_QUERY_TRANSFORM`). Exposes `QueryTypeClassifier` protocol seam.
- **Bounded Iterative Retrieval ([`src/agent/iterative_retriever.py`](src/agent/iterative_retriever.py))**:
  - Runs up to `AGENT_MAX_LOOPS` (default `2`) capped at `AGENT_MAX_PROVISIONS` (default `8`), fusing multi-query results with RRF and executing helper-LLM completeness actions (`search_clauses`, `fetch_section`, `search_graph`).
- **Procedure Navigation & Document Prep ([`src/agent/procedure_navigator.py`](src/agent/procedure_navigator.py), [`src/agent/document_preparer.py`](src/agent/document_preparer.py))**:
  - Step-by-step Neo4j `Process → Step` walkthrough (`FOLLOW_UP` turns) and grounded document checklists/draft templates (`DOCUMENT_PREP`).
- **Hierarchy-Aware RAG & 10-Field Synthesis ([`src/rag/rag_pipeline.py`](src/rag/rag_pipeline.py))**:
  - Auto-fetches explicit `दफा`/`Section` references (`score >= 1.0`), expands English legal terms (`_EN_TO_NE_LEGAL_TERMS`), prioritizes by 7-tier authority (`_prioritize_by_authority`), expands parent-section siblings (`MAX_SIBLINGS_PER_SECTION`), and packs history + Neo4j procedures + Provisions within script-aware `MAX_CONTEXT_TOKENS` (default `3500`).
  - Synthesizes answers at `temperature=0.1` using 10-field structured Markdown tables (`Requirement`, `Legal source`, `Section`, `Subsection`, `Clause`, `Applicability`, `Conditionality`, `Exception`, `Source verification`, `Interpretation`) and deduplicates/filters `format_citations()` to Provisions actually cited.
- **Deterministic & Claim Verification ([`src/rag/verifier.py`](src/rag/verifier.py))**:
  - `VerificationLayer.verify()` runs zero-LLM post-generation checks for: inactive/repealed temporal status (`⚠️ Temporal Warning`), ungrounded Sections/Subsections/Clauses/Sub-clauses/Acts (`⚠️ Verification Notice`), authority-tier mismatches (`⚠️ Authority Mismatch Warning`), omitted provisos/exceptions (`⚠️ Conditionality Warning`), cross-instrument numeric conflicts (`⚠️ Cross-Instrument Conflict Notice`), and ungrounded claim sentences (`⚠️ Unsupported Claim [Unverified]`).
  - Optional helper-LLM `audit_claims()` (`ENABLE_CLAIM_VERIFICATION=True`) checks subsection-to-claim alignment.
- **Persistent Multi-Turn Sessions ([`src/agent/session_store.py`](src/agent/session_store.py))**:
  - `SQLiteSessionStore` persists `sessions` and `messages` (`data/chat_history.db`) with auto-titling, `regenerate` turn replacement, citations, thinking steps, and active Procedure navigation state; `InMemorySessionStore` supports unit tests.

### 6. FastAPI Backend & BizGuide Web UI (`web/`)
- **API Endpoints ([`web/main.py`](web/main.py))**:
  - `GET /`, `POST /query`, `POST /query/stream` (SSE events: `step`, `token`, `final`, `error`), `GET /conversations`, `GET /conversations/{session_id}`, `PATCH /conversations/{session_id}`, `DELETE /conversations/{session_id}`, and `GET /health`.
- **Modular Frontend ([`web/templates/`](web/templates/index.html), [`web/static/`](web/static/js/main.js))**:
  - 3-pane ChatGPT-style layout with collapsible/mobile sidebar, date-grouped & searchable conversation history, inline rename, `<dialog>` delete confirmation, Dark/Light theme persistence, starter chips, live thinking steps, streaming Markdown (`marked` + `DOMPurify`), accessible 10-field tables, Copy/Regenerate/Stop controls, inline Procedure progress cards, clickable Citation chips, and a two-tab **Citations & Procedure Inspector** drawer (`Citations` + `Procedure`).

### 7. Contrastive Training, Evaluation, CLIs, Docker & CI
- **Contrastive BGE-M3 Fine-Tuning Tooling ([`src/training/`](src/training/m3_lora_trainer.py), [`src/cli/prepare_training_data.py`](src/cli/prepare_training_data.py), [`notebooks/bge_m3_colab_training.ipynb`](notebooks/bge_m3_colab_training.ipynb))**:
  - Section-grouped leak-free dataset splitter with reserved test sections, `BGEM3HybridScorer` / `LexicalFallbackScorer` hard-negative miner, `free_pilot` / `pro_full` LoRA trainer (`unified_finetuning=True`, `use_self_distill=True`), and `--merge-only` standalone checkpoint exporter.
- **Evaluation Benchmarks ([`src/evaluation/`](src/evaluation/evaluate_bge_m3.py))**:
  - `evaluate_bge_m3.py` + `plot_results.py`: Computes `Recall@K` (`K=[1,3,5,10]`, with `Recall@1` as Top-1 Accuracy), `MRR@10`, and `NDCG@10` across Dense, Sparse, Hybrid, and Reranker with `--baseline` delta support. Latest report saved in [`src/evaluation/evaluation_results.json`](src/evaluation/evaluation_results.json) (1901 chunks, 120 queries, `reranker_skipped: false`, Dense `Recall@10 = 0.9083` / `MRR@10 = 0.7188`, Sparse `Recall@10 = 0.8083` / `MRR@10 = 0.5573`, Hybrid `Recall@10 = 0.9167` / `MRR@10 = 0.7333` / `NDCG@10 = 0.7791`, Reranker `Recall@10 = 0.9500` / `MRR@10 = 0.7167`). Previous 851-chunk / 110-query baseline archived in [`src/evaluation/evaluation_results_baseline_851.json`](src/evaluation/evaluation_results_baseline_851.json).
  - `evaluate_legal_qa.py` + `legal_qa_eval.json`: 60-case Legal QA benchmark across 6 populated categories (`exact_section`, `multi_section`, `exceptions_conditional`, `amended_provisions`, `foreign_special_entities`, `insufficient_sources`) scoring Retrieval and Generation/Verification separately.
- **CLIs, Docker & CI ([`src/cli/`](src/cli/menu.py), [`Dockerfile`](Dockerfile), [`compose.yaml`](compose.yaml), [`compose.gpu.yaml`](compose.gpu.yaml), [`.github/workflows/ci.yml`](.github/workflows/ci.yml))**:
  - 9 CLI modules (`menu`, `pdf_extractor`, `ingest`, `extract_ner`, `ingest_graph`, `search`, `rag_chat`, `query_graph`, `prepare_training_data`).
  - Split CPU serving container (`Dockerfile` + `requirements-dev.txt`), optional GPU reranker overlay (`compose.gpu.yaml` with `ENABLE_RERANK=true`), and on-demand GPU Surya OCR container (`Dockerfile.gpu` + `requirements.txt`, `--profile gpu`).
  - GitHub Actions CI running `ruff check src/ web/ tests/` and `unittest discover -s tests` across 23 test files in [`tests/`](tests/).
- **Current Extracted & Generated Artifacts**:
  - PDFs & JSONs: `company_act_2063` and `company_nirdesika_2072` in [`input_pdfs/`](input_pdfs/), [`extracted_texts/`](extracted_texts/), [`extracted_jsons/`](extracted_jsons/), and [`ner_outputs/`](ner_outputs/).
  - Fine-tuning triples: [`datasets/embedding/bge_m3_train.jsonl`](datasets/embedding/bge_m3_train.jsonl) and [`datasets/embedding/bge_m3_dev.jsonl`](datasets/embedding/bge_m3_dev.jsonl).

---

## Part 2: What Is Left to Implement / Pending Work

### A. Unimplemented Features & Open Engineering Issues

1. **Dedicated Query Router (Vector DB vs. Knowledge Graph vs. Both) — Open Issue `#31`**
   - **Current state:** [`LegalAgent`](src/agent/agent.py) routes by `IntentType` (`PROCEDURAL`, `LEGAL_FACT`, `HYBRID`, etc.), and `IterativeRetriever` / `RAGPipeline` unconditionally query Neo4j whenever `USE_GRAPH=True` (which defaults to `False` in [`src/config.py`](src/config.py) and [`.env.example`](.env.example)).
   - **Left to implement:** A dedicated query router that decides per query whether to hit Qdrant only, Neo4j only, or both—reducing retrieval latency and avoiding unnecessary graph/vector calls.

2. **Trained mBERT `QueryTypeClassifier` (`datasets/query_classification/` is empty)**
   - **Current state:** [`src/agent/query_transformer.py`](src/agent/query_transformer.py) defines the `QueryTypeClassifier` `Protocol` seam (`SIMPLE`, `BROAD`, `MULTI_PART`), and `datasets/query_classification/` currently contains only `.gitkeep`. Shape classification currently relies on the helper LLM (`LLM_HELPER_MODEL`).
   - **Left to implement:** Curate labeled query-shape training data in `datasets/query_classification/`, add an mBERT training/evaluation script, and wire a concrete mBERT `QueryTypeClassifier` implementation into `QueryTransformer`.

3. **Always-OCR Policy Decision & Library-Bypass Removal — Open Issue `#32`**
   - **Current state:** `--force-ocr` and automatic `is_garbled_nepali_text()` OCR fallback already work in [`src/extraction/extractor.py`](src/extraction/extractor.py), while clean digital/legacy pages still use `unicode` and `legacy` PyMuPDF branches by default.
   - **Left to implement (if pursuing `#32`):** Remove the non-OCR digital/legacy extraction branches so Surya OCR runs on every PDF unconditionally, and re-verify extraction quality and end-to-end tests.

### B. Training, Re-Ingestion & Benchmark Execution Remaining

4. **Train & Deploy Fine-Tuned `BGE-M3` Checkpoint (`models/` directory does not exist yet)**
   - **Current state:** Training scripts, dataset builders, and the Colab notebook are implemented, but no fine-tuned model checkpoint exists locally, and `EMBEDDING_MODEL` still defaults to base `BAAI/bge-m3`. Base retrieval with the expanded 1,901-chunk corpus and reranker enabled ([`src/evaluation/evaluation_results.json`](src/evaluation/evaluation_results.json)) achieves `91.67%` Hybrid Recall@10 and `95.00%` Reranker Recall@10 (up from `45.45%` in the archived 851-chunk baseline [`src/evaluation/evaluation_results_baseline_851.json`](src/evaluation/evaluation_results_baseline_851.json)).
   - **Left to do:** Run the `free_pilot` → `pro_full` LoRA training on Colab, export/merge the checkpoint, set `EMBEDDING_MODEL` in `.env`, run `evaluate_bge_m3.py` with `--baseline` to measure fine-tuning gains over base `BAAI/bge-m3`, and rebuild Qdrant (`python -m src.cli.ingest --recreate`).

5. **Re-Ingest Qdrant for Granular Hierarchy & Save 7-Category Legal QA Baseline**
   - **Current state:** [`docs/adr/0006-parent-section-grounding-and-authority-hierarchy.md`](docs/adr/0006-parent-section-grounding-and-authority-hierarchy.md) notes that `sub_cl`, `authority_tier`, and `amendment_note` payloads require Qdrant `--recreate` re-ingestion, and [`src/evaluation/evaluate_legal_qa.py`](src/evaluation/evaluate_legal_qa.py) does not yet persist a saved JSON benchmark report (unlike `evaluate_bge_m3.py`).
   - **Left to do:** Re-ingest `extracted_jsons/` into Qdrant with `--recreate` (and Neo4j with `ingest_graph --clear` when `USE_GRAPH=true`), add report persistence/CLI flags to `evaluate_legal_qa.py` if desired, and record an end-to-end 7-category score report.

### C. Legal Corpus & Domain Coverage Expansion

6. **Ingest Additional Nepali Legal Instruments & Citizen Charters**
   - **Current state:** Only two instruments (`company_act_2063` and `company_nirdesika_2072`) exist in `input_pdfs/` and `extracted_jsons/`.
   - **Left to do:** Add and process related business/corporate statutes and regulations—such as Companies Regulations (`कम्पनी नियमावली`), Industrial Enterprises Act (`औद्योगिक व्यवसाय ऐन`), Foreign Investment and Technology Transfer Act (`विदेशी लगानी तथा प्रविधि हस्तान्तरण ऐन`), Income Tax Act (`आयकर ऐन, २०५८`, currently covered only as an `insufficient_sources` negative test case), Labor Act, and Office of the Company Registrar Citizen Charters (via `ProcedureFormatter`).

### D. Open Spec Housekeeping & Out-of-Scope Production Hardening

7. **Reconcile Open Parent Spec Issues on GitHub (`#33`, `#39`, `#43`)**
   - All child implementation tickets under `#33` (`#34–#38`), `#39` (`#40–#42`), and `#43` (`#44–#47`) are `CLOSED`, while the three parent spec issues remain `OPEN` and can be closed after final verification.
8. **Production / Multi-User Hardening (Explicitly Deferred in Specs)**
   - User authentication and per-user session isolation (currently single-workspace `SQLiteSessionStore`).
   - Restricting FastAPI `CORSMiddleware` `allow_origins` in [`web/main.py`](web/main.py) (currently `["*"]`).
   - Cross-conversation long-term memory and automated LLM-generated conversation titles (intentionally omitted to preserve free-tier TPM quota).
