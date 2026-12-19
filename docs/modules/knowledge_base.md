# Knowledge Base & NER Module (`src/knowledge_base/`)

This module filters procedural statutory **Provisions**, extracts step-centric **Procedures** (offices, documents, fees, durations, prerequisites) using LLMs, and stores/queries the resulting knowledge graph in Neo4j.

---

## 1. `schemas.py`

**Purpose**: Defines Pydantic v2 schemas for LLM structured extraction and Neo4j graph ingestion.

**Key Components**:
- `PriceFee`: Structured fee (`type`, `amount_raw`, `amount_npr`).
- `OfficeEntity`: Responsible government office (`name`, `level`: `केन्द्र`, `प्रदेश`, or `स्थानीय`).
- `RawStepOutput`: Raw LLM output schema per step (`step_number`, `action`, `office` as string, `documents_required`, `fee`, `duration`, `prerequisite`), with validators dropping short document entries (`len <= 2`) and coercing `action` to `str`.
- `ClauseNEROutput`: Top-level raw LLM schema per **Provision** (`process_name`, `steps: list[RawStepOutput]`), normalizing dict `process_name` values.
- `ProcessStep`: Validated, Neo4j-ready step (`step_number`, `action`, `office: OfficeEntity | None`, `documents_required`, `price_fees: list[PriceFee]`, `duration`, `prerequisite`).
- `ExtractedEntity`: Step-centric **Procedure** extraction linked back to its source **Provision** via `chunk_id` and `clause_ref` breadcrumb.
- `NERPipelineResult`: Act-level pipeline output (`act_title`, `act_slug`, `total_chunks_processed`, `total_chunks_filtered`, `entities: list[ExtractedEntity]`).

**Dependencies**: `pydantic`.

---

## 2. `ner_filter.py`

**Purpose**: Two-layer pre-filter that skips non-procedural **Provisions** before invoking an LLM.

**Key Components**:
- **`ClauseFilter(min_score=2)`** (`MIN_RELEVANCE_SCORE = 2`):
  1. Excludes `SKIP_TYPES` (`{"preamble"}`), `SKIP_SECTION_TITLES` (`"परिभाषा"`, `"संक्षिप्त नाम"`, `"प्रारम्भ"`), and texts shorter than `20` characters.
  2. **Procedural verb gate**: Requires at least one actionable verb from `PROCEDURAL_VERBS` (e.g. `पर्नेछ`, `गर्नेछ`, `दिनु`, `सक्नेछ`, `हुनेछ`).
  3. **Keyword group scoring**: Adds `+1` per matched category in `KEYWORD_GROUPS` (`office`, `document`, `process`, `fee`, `duration`); **Provisions** scoring `>= min_score` pass.
- **`score_chunk(chunk)`**: Returns `(score, matched_groups)`.
- **`filter_chunks(chunks)`**: Returns non-destructive copies annotated with `_ner_score` and `_ner_matched_groups`.
- **`get_stats(chunks)`**: Returns total/passed/rejected counts, filter rate, `verb_rejected`, and `score_distribution`.

---

## 3. `ner_extractor.py`

**Purpose**: Core LLM integration, JSON repair/validation, and post-processing for step-centric NER extraction.

**Key Components**:
- **`NERExtractor(provider="auto", ollama_host=None, ollama_model=None, llm_model=None, max_retries=5)`**:
  - **Provider Resolution**:
    - `provider="auto"` (default): Checks local Ollama via `get_ollama_installed_models()`; selects `"ollama"` if models are installed, otherwise falls back to `"llm"`.
    - `provider="ollama"`: Calls local Ollama `/api/chat` (`format="json"`, `think=False`, `temperature=0`, `top_p=0.1`, `timeout=180.0`, linear retry backoff `2 * attempt` up to `max_retries`). Matches requested `ollama_model` (default: `Settings.OLLAMA_MODEL` = `qwen2.5:3b`) against installed tags.
    - `provider="llm"`: Uses `create_ner_llm_client(model=llm_model, timeout=120)` from `src/llm/llm_client.py`. When `--llm-model` or `LLM_NER_MODEL` is set, builds a dedicated `StandardLLMClient` (`timeout=120`) with full `LLM_MAX_RETRIES` so batch NER stays on the configured NER model instead of failing over to lower-RPD chat fallbacks; otherwise falls back to `create_llm_client(timeout=120)` (`LLM_MODEL` + `LLM_FALLBACKS`).
- **`SYSTEM_PROMPT` & `_parse_response(content)`**: Instructs Nepali step-centric JSON extraction; strips `<thought>` blocks, markdown fences, and trailing commas, normalizes dict `office` / string `documents_required` fields, and validates into `ClauseNEROutput`.
- **`_validate_and_clean()` / `_clean_step()`**: Drops fragment actions (`< 4` words) and metadata-empty steps, filters invalid offices/non-documents/output-as-input certificates, validates fee/duration/prerequisite strings, and re-numbers surviving steps sequentially.
- **Batch & Context Helpers**:
  - `extract_from_chunk(chunk)` and `extract_batch(chunks, delay_between_calls=None, progress_callback=None)` (defaults to `0.0`s delay for Ollama, `1.0`s for API LLM).
  - `build_context_window(chunks, window_size=3)`: Merges contiguous **Provisions** sharing the same parent **Section**.
  - `parse_price_fee()`, `parse_office()`, `build_clause_ref()`.

---

## 4. `graph_store.py`

**Purpose**: Manages the Neo4j **Procedure** knowledge graph for ingestion and retrieval.

**Key Components**:
- **`Neo4jGraphStore(uri, user, password)`**: Context manager wrapping `neo4j.GraphDatabase.driver` and verifying connectivity on init.
- **Schema & Ingestion**:
  - `ensure_constraints()`: Creates uniqueness constraints on `Act.slug`, `Process.uid`, `Step.uid`, `Office.name`, and `Document.name`.
  - `clear_graph()`: Deletes all nodes and relationships in batched transactions of 10,000 rows.
  - `ingest_ner_result(ner_data)`: Ingests `NERPipelineResult` payloads as `:Act`, `:Process`, `:Step`, `:Office`, `:Document`, and `:Fee` nodes connected via `(:Act)-[:HAS_PROCESS]->(:Process)`, `(:Process)-[:HAS_STEP]->(:Step)`, `(:Step)-[:NEXT_STEP]->(:Step)`, `(:Step)-[:PERFORMED_AT]->(:Office)`, `(:Step)-[:REQUIRES_DOCUMENT]->(:Document)`, and `(:Step)-[:HAS_FEE]->(:Fee)`.
- **Query Methods**:
  - `get_all_processes()`, `get_steps_for_process(process_name)`, `get_documents_for_process(process_name)`, `get_offices_for_process(process_name)`, `get_graph_stats()`, and `run_cypher(query, parameters=None)`.
  - `find_relevant_processes(query, chunks, max_processes=3)`: Matches **Procedures** by substring match against the query and retrieved **Provisions**, falling back to Nepali suffix-stemmed token overlap (`_nepali_stem()`).

**Dependencies**: `neo4j`.
