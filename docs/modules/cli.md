# CLI Module (`src/cli/`)

This module provides the command-line entry points (`python -m src.cli.<module>`) that orchestrate extraction, vector ingestion, NER, Neo4j graph ingestion, search, RAG chat, and contrastive training-data preparation.

---

## 1. `menu.py`

**Purpose**: Interactive numbered launcher (`run_menu()`, `build_menu_items()`) for all Nepali Legal RAG operations.

**Menu Actions**:
1. Extract text from PDFs (Surya OCR) → `src.cli.pdf_extractor`
2. Ingest extracted JSONs into Qdrant → `src.cli.ingest` (prompts for `--recreate` or `--force`)
3. Run NER extraction on a dataset → `src.cli.extract_ner` (lists `*_dataset.json` from `EXTRACTED_JSONS_DIR` and prompts for `--provider` `llm`, `ollama`, or `auto`)
4. Ingest NER outputs into Neo4j graph → `src.cli.ingest_graph` (prompts for `--clear`)
5. Start interactive RAG Chat CLI → `src.cli.rag_chat` (prompts for `--rerank`)
6. Start Vector Search CLI → `src.cli.search`
7. Start Knowledge Graph Query CLI → `src.cli.query_graph`
8. Start FastAPI Web Server (port `8000`) → `uvicorn web.main:app --host 0.0.0.0 --port 8000`
0. Exit

**Usage**:
```bash
python -m src.cli.menu
```

---

## 2. `pdf_extractor.py`

**Purpose**: Converts raw Act PDFs in `input_pdfs/` into intermediate paged `.txt` artifacts (`extracted_texts/<act_slug>.txt` with `=== PAGE N ===` delimiters and `<act_slug>.meta.json` cache) and structured **Provision** datasets (`extracted_jsons/<act_slug>_dataset.json`).

**Behavior**:
1. Discovers `*.pdf` in `input_pdfs/` (or `*.txt` in `EXTRACTED_TEXTS_DIR` when `--from-text` is passed), optionally filtered via `--act`.
2. Skips Acts whose `<act_slug>_dataset.json` already exists unless `--reextract` or `--force-ocr` is set.
3. Reuses existing `<act_slug>.txt` unless `--reextract` / `--force-ocr` is set; otherwise runs `PdfExtractor` (`unicode`, `legacy`, or 300 DPI Surya `ocr`) and writes `format_paged_text()`.
4. Cleans every page with `TextCleaner.clean()`.
5. Extracts front-matter `ActMetadata` (`select_front_matter()`) via `extract_metadata_with_llm()` (cached to `<act_slug>.meta.json`) or `extract_metadata_from_text()` (`--no-llm-metadata`).
6. Formats **Provisions** with `RegexFormatter` and audits structure via `validate_dataset()` + `format_validation_summary()`.
7. When `--llm-repair` is passed and `missing_sections` are flagged, runs `repair_flagged_text_windows()` with `LLMClient` and re-formats.

**CLI Flags**:
- `--force-ocr`: Force 300 DPI Surya OCR on all pages (implies `--reextract`).
- `--from-text`: Read `=== PAGE N ===` `.txt` intermediates from `extracted_texts/` instead of running PDF/OCR extraction.
- `--llm-repair`: Run opt-in LLM boundary repair on flagged missing-**Section** windows.
- `--metadata-pages <int>`: Max front-matter pages sent for metadata extraction (default: `3`).
- `--no-llm-metadata`: Skip LLM metadata extraction and use offline regex heuristics only.
- `--refresh-metadata`: Ignore cached `*.meta.json` and re-extract Act metadata.
- `--reextract`: Overwrite existing `.txt` and `_dataset.json` outputs (implied by `--force-ocr`).
- `--act <slug_or_filename ...>`: Process only the specified Act slug(s) or filename(s).

**Usage**:
```bash
python -m src.cli.pdf_extractor
python -m src.cli.pdf_extractor --from-text --act company_act_2063
python -m src.cli.pdf_extractor --force-ocr --llm-repair
```

---

## 3. `ingest.py`

**Purpose**: Embeds extracted Act `*_dataset.json` **Provisions** via `LegalChunkEmbedder` and upserts Dense + Sparse vectors into Qdrant via `QdrantVectorStore.upsert_chunks()`.

**Behavior**:
1. Loads all `*_dataset.json` datasets from `EXTRACTED_JSONS_DIR` and computes SHA-256 hashes.
2. Compares hashes against `.ingest_manifest.json` in `EXTRACTED_JSONS_DIR` to skip unchanged Act datasets unless `--recreate` or `--force` is passed.
3. Connects to Qdrant (`QdrantVectorStore`), optionally drops/recreates the `nepali_legal_chunks` collection (`--recreate`), ensures collection configuration (`ensure_collection()`), embeds **Provisions** (`build_embedding_texts()` + `embed_texts()`), upserts points, and updates `.ingest_manifest.json`.

**CLI Flags**:
- `--recreate`: Drop and recreate the Qdrant collection before ingesting (ignores manifest).
- `--force`: Re-embed and upsert all Act datasets even if their SHA-256 hash is unchanged.
- `--qdrant-url <url>`: Qdrant server URL (default: `Settings.QDRANT_URL`, `http://localhost:6333`).

**Usage**:
```bash
python -m src.cli.ingest
python -m src.cli.ingest --recreate
```

---

## 4. `extract_ner.py`

**Purpose**: Runs the step-centric NER pipeline on a structured Act dataset JSON to extract **Procedures**, steps, offices, required documents, fees, durations, and prerequisites into `ner_outputs/`.

**Behavior**:
1. Loads and validates the `--input` JSON dataset (`chunks` key required).
2. Runs `ClauseFilter` to keep actionable procedural **Provisions** (with `--filter-only` printing statistics and sample matches without calling any LLM).
3. Optionally merges contiguous sub-clauses sharing the same parent **Section** via `NERExtractor.build_context_window(filtered_chunks, window_size=3)` (`--use-windowing`).
4. Runs `NERExtractor.extract_batch()` via Ollama or the configured OpenAI-compatible API LLM and writes `NERPipelineResult` JSON to `ner_outputs/ner_results_<input_name>.json` (or `--output`).

**CLI Flags**:
- `-i`, `--input <path>` (required): Path to structured Act `*_dataset.json`.
- `-o`, `--output <path>`: Output JSON path (default: `ner_outputs/ner_results_<input_name>.json`).
- `-p`, `--provider {auto,ollama,llm}` (default: `auto`): Uses local Ollama if running, else configured API LLM.
- `--ollama-model <name>`: Ollama model name (resolved against installed models; fallback default in `NERExtractor`: `Settings.OLLAMA_MODEL` / `qwen2.5:3b`).
- `--ollama-host <url>`: Ollama host URL (default in `NERExtractor`: `Settings.OLLAMA_HOST` / `http://localhost:11434`).
- `--llm-model <name>`: API LLM model override (default: `LLM_NER_MODEL` or `LLM_MODEL` from `.env`).
- `--delay <float>`: Seconds to wait between LLM calls (default: `0.0` for `ollama`, `1.0` for `llm`).
- `--filter-only`: Run only `ClauseFilter` and display statistics (no LLM calls).
- `--use-windowing`: Merge contiguous sub-clauses in the same **Section** before extraction.
- `--batch-size <int>` (default: `0`): Max **Provisions** to process (`0` = all).

**Usage**:
```bash
python -m src.cli.extract_ner -i extracted_jsons/company_act_2063_dataset.json --filter-only
python -m src.cli.extract_ner -i extracted_jsons/company_act_2063_dataset.json --provider llm --delay 1.0
```

---

## 5. `ingest_graph.py`

**Purpose**: Loads `NERPipelineResult` JSON outputs from `NER_OUTPUTS_DIR` (`ner_outputs/`) and ingests them into Neo4j via `Neo4jGraphStore`.

**Behavior**:
1. Loads all `*.json` datasets containing an `entities` key from `ner_outputs/` (or a single path via `--input`).
2. Connects to Neo4j using `Settings.NEO4J_URI`, `Settings.NEO4J_USER`, and `Settings.NEO4J_PASSWORD`.
3. Optionally clears existing nodes/relationships (`--clear`), creates uniqueness constraints (`ensure_constraints()`), calls `ingest_ner_result()` per Act, and prints node/relationship counts.

**CLI Flags**:
- `--clear`: Clear the Neo4j graph before ingesting.
- `-i`, `--input <path>`: Specific NER JSON path (default: all `*.json` in `ner_outputs/`).

**Usage**:
```bash
python -m src.cli.ingest_graph --clear
python -m src.cli.ingest_graph -i ner_outputs/ner_results_company_act_2063_dataset.json
```

---

## 6. `search.py`

**Purpose**: Interactive REPL or one-shot CLI for hybrid Qdrant retrieval over indexed **Provisions** with optional `CrossEncoderReranker` (`BAAI/bge-reranker-v2-m3`).

**Behavior**:
1. Encodes the query into dense and sparse vectors with `LegalChunkEmbedder`.
2. Queries `QdrantVectorStore.search()` (over-fetching `top_k * 4` candidates when reranking is active).
3. Optionally re-ranks candidates with `CrossEncoderReranker.rerank()` and prints **Citation** hierarchy paths (`format_hierarchy()`) and **Provision** text.

**CLI Flags**:
- `-q`, `--query <text>`: One-shot query (skips interactive REPL).
- `--type {dense,sparse,hybrid}` (default: `hybrid`): Qdrant search mode.
- `--top-k <int>` (default: `5`): Number of results to return.
- `--act <act_source>`: Filter results to a specific `act_source`.
- `--qdrant-url <url>`: Qdrant server URL (default: `Settings.QDRANT_URL`).
- `--no-rerank`: Disable cross-encoder reranking (default comes from `ENABLE_RERANK` env var; enabled unless `ENABLE_RERANK` is `false`/`0`/`no`/`off`).

**Interactive REPL Commands**: `top <N>`, `type <dense|sparse|hybrid>`, `rerank on/off`, `exit`/`quit`/`q`.

**Usage**:
```bash
python -m src.cli.search
python -m src.cli.search -q "कम्पनी दर्ता" --no-rerank
```

---

## 7. `rag_chat.py`

**Purpose**: Interactive REPL or one-shot CLI for the full `RAGPipeline` combining Qdrant **Provision** retrieval, optional cross-encoder reranking, optional Neo4j **Procedure** graph lookup, and streamed LLM answers via `create_llm_client()`.

**CLI Flags**:
- `-q`, `--query <text>`: One-shot query (streams tokens via `rag.answer_stream()`).
- `--type {dense,sparse,hybrid}` (default: `hybrid`): Qdrant search mode.
- `--top-k <int>` (default: `5`): Number of **Provisions** to retrieve.
- `--act <act_source>`: Parsed Act source filter option.
- `--qdrant-url <url>`: Qdrant server URL (default: `Settings.QDRANT_URL`).
- `--model <name>`: LLM model override (default: `LLM_MODEL` from `.env`).
- `--rerank`: Enable cross-encoder reranking (disabled by default in this CLI).
- `--no-graph`: Disable Neo4j **Procedure** graph lookup.
- `--show-context`: Print retrieved **Provisions** and graph **Procedures** after a one-shot query.

**Interactive REPL Commands**: `context`, `top <N>`, `type <dense|sparse|hybrid>`, `rerank on/off`, `graph on/off`, `help`/`h`, `exit`/`quit`/`q`.

**Usage**:
```bash
python -m src.cli.rag_chat
python -m src.cli.rag_chat -q "कम्पनी दर्ता कसरी गर्ने?" --rerank --show-context
```

---

## 8. `query_graph.py`

**Purpose**: Interactive REPL or one-shot CLI for inspecting **Procedures**, steps, required documents, offices, and raw Cypher results in Neo4j via `Neo4jGraphStore`.

**CLI Flags**:
- `-q`, `--query <command>`: Run a single command and exit (e.g. `'processes'`).

**Commands**:
- `processes`: List all **Procedures** (`Process` nodes) in the graph.
- `steps <process>`: Show ordered steps, offices, documents, fees, durations, prerequisites, and `clause_ref` **Citations**.
- `docs <process>`: List unique documents required across a **Procedure**.
- `offices <process>`: List unique offices involved in a **Procedure**.
- `stats`: Show Neo4j node and relationship counts.
- `cypher <query>`: Execute an arbitrary Cypher query.
- `help`/`h`, `exit`/`quit`/`q`.

**Usage**:
```bash
python -m src.cli.query_graph
python -m src.cli.query_graph -q "processes"
```

---

## 9. `prepare_training_data.py`

**Purpose**: Builds leak-free, **Section**-grouped FlagEmbedding M3 JSONL training splits (`train.jsonl`, `val.jsonl`, `test.jsonl`, `pilot_train.jsonl`, and `split_summary.json`) from externally prepared `(query, positive_id)` pairs via `build_contrastive_dataset()`.

**CLI Flags**:
- `--input <path>` (required): Path to positive pairs (`.json` array or `.jsonl`).
- `--output-dir <dir>` (default: `data/training/bge_m3`): Output directory for splits and `split_summary.json`.
- `--datasets <path ...>`: Act `*_dataset.json` paths or directories (default: `Settings.EXTRACTED_JSONS_DIR`).
- `--reserved-sections <spec ...>` (default: `company_act_2063:3`, `company_act_2063:13`, `company_act_2063:43`): **Sections** forced into the `test` split.
- `--val-ratio <float>` (default: `0.1`), `--test-ratio <float>` (default: `0.1`): Non-reserved **Section** split fractions.
- `--max-negs <int>` (default: `7`): Max hard negatives per query in full splits.
- `--pilot-size <int>` (default: `400`), `--pilot-max-negs <int>` (default: `3`): Stratified pilot split size and negative cap.
- `--sibling-share <float>` (default: `0.5`): Target fraction of hard negatives drawn from same-**Section** sibling **Provisions**.
- `--seed <int>` (default: `42`): Deterministic split and pilot subsampling seed.
- `--scorer {bge-m3,lexical}` (default: `bge-m3`): Hard-negative scorer (`BGEM3HybridScorer` or `LexicalFallbackScorer`).
- `--model <name_or_path>`: Optional BGE-M3 model name or local path (default: `BAAI/bge-m3`).
- `--device <str>`: Torch device for BGE-M3 scorer (`cpu`, `cuda`; default: auto-detect).
- `--batch-size <int>` (default: `32`): Encoding batch size for BGE-M3 scorer.
- `--allow-summary-positives`: Allow `section_summary` **Provisions** as `positive_id` targets (disallowed by default).

**Usage**:
```bash
python -m src.cli.prepare_training_data --input data/positive_pairs.jsonl --scorer bge-m3
```
