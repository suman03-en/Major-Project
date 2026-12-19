# Agent, RAG, LLM & Web Modules (`src/agent/`, `src/rag/`, `src/llm/`, `web/`)

This document covers conversational orchestration, Query Shape transformation, grounded retrieval, deterministic and claim verification, provider-agnostic LLM clients, and the modular web interface.

---

## 1. Agent Orchestration (`src/agent/`)

### `intent_classifier.py`
Deterministic `<1 ms` keyword classifier (`IntentClassifier.classify(query, has_active_session=False)`) routing queries into `IntentType`:
- `FOLLOW_UP`: triggers when `has_active_session=True` and a follow-up keyword matches (prioritized on short inputs `<= 3` words).
- `GREETING`: triggers only on short standalone greetings (`<= 4` words with no document, procedural, or legal keywords). Word boundaries (`\b`) are enforced on all ASCII/Romanized keywords so substrings like `"hi"` in `"which"` never false-match.
- `DOCUMENT_PREP`, `HYBRID` (both procedural and legal keywords), `PROCEDURAL`, `LEGAL_FACT`, `UNKNOWN`, and `OUT_OF_SCOPE` (assigned via LLM escalation in `LegalAgent`).
- Generic English question phrases (`"what is"`, `"define"`, `"explain"`) are excluded from `_LEGAL_FACT_KW`; domain entity nouns (`company`, `tax`, `कम्पनी`) sit in `_DOMAIN_ENTITY_KW` as a fallback before `UNKNOWN`.

### `translator.py`
Single-LLM-call query normalizer (`QueryTranslator`) returning `TranslationResult(original_query, retrieval_query, language, was_translated)`:
- Helper functions `is_devanagari_query()`, `is_romanized_nepali()`, and `detect_language()` provide zero-LLM script checks.
- Devanagari queries short-circuit with 0 LLM calls (`language="ne"`).
- When `ENABLE_QUERY_TRANSFORM=False`, `LegalAgent` invokes `QueryTranslator.translate()` for Romanized Nepali queries to normalize them to Devanagari while identifying `"en"` vs `"roman"`.

### `query_transformer.py`
Pluggable **Query Transformation Layer** sitting between intent classification and retrieval:
- **`QueryType`**: Query Shape enum (`SIMPLE`, `BROAD` for multi-query expansion, `MULTI_PART` for query decomposition).
- **`QueryTypeClassifier` Protocol**: Seam (`classify(query) -> QueryType`) allowing a future trained mBERT classifier to drop in without changing retrieval or agent routing.
- **`QueryTransformer`**: Uses `LLM_HELPER_MODEL` (falling back to the primary LLM) in a single call to classify Query Shape and generate 1–3 Nepali Devanagari `sub_queries` (`TransformedQuery`). Fails open to `SIMPLE` on errors.
- Controlled by `ENABLE_QUERY_TRANSFORM` in `Settings` (default `True`), active when using `StandardLLMClient`/`FallbackLLMClient` or an injected `query_transformer`.

### `iterative_retriever.py`
Bounded multi-loop retrieval (`IterativeRetriever`, `RetrievalResult`) with `AGENT_MAX_LOOPS=2`, `AGENT_MAX_PROVISIONS=8`, and `_MAX_ACTIONS_PER_LOOP=2`:
- **Loop 1:** Runs `search_clauses(q, top_k=8)` for a single query, or `search_clauses(q, top_k=5)` per sub-query and fuses results via **Reciprocal Rank Fusion (`_fuse_rrf`, `k=60`)** deduplicated by `chunk_id`. Also queries Neo4j (`search_graph`) when `use_graph` and `graph_store` are enabled.
- **Loop 2:** Calls the `LLM_HELPER_MODEL` completeness planner (`_check_completeness`) returning `{sufficient, missing, next_actions}` and executes up to 2 tool actions (`fetch_section`, `search_clauses`, `search_graph`) while collected Provisions are below `AGENT_MAX_PROVISIONS`.

### `procedure_navigator.py`
Stateless step-by-step **Procedure** walker (`ProcedureNavigator`, `NavigationResult`) backed by `Neo4jGraphStore`:
- Resolves matching Neo4j `Process → Step` workflows (`_find_process`) and updates `SessionState` (`active_process`, `current_step`, `total_steps`) in-place via `navigate()` and `reset()`.
- `format_step_text()` renders localized (`"ne"` / `"en"`) step details (action, office, required documents, fees, duration, prerequisite, and completion state).

### `document_preparer.py`
`DocumentPreparer.prepare()` generates numbered document checklists and skeleton draft templates by combining required documents and offices from the active Neo4j Procedure (`get_documents_for_process`, `get_offices_for_process`) with top-3 Qdrant Provision grounding (`retrieve_chunks(..., top_k=3)`).

### `agent.py` (`LegalAgent`, `AgentResponse`)
- **`_prepare_turn()`**: Loads recent turns (`prior[-4:]`, trimming the last turn pair on `regenerate=True`), classifies intent, escalates `UNKNOWN` to `LLM_HELPER_MODEL` (`_classify_unknown_intent` → `OUT_OF_SCOPE` or fail-open `LEGAL_FACT`), rewrites follow-up pronouns (`_rewrite_query_with_history`), and runs `QueryTransformer` (or `QueryTranslator` for Romanized Nepali when `ENABLE_QUERY_TRANSFORM=False`).
- **`_has_relevant_context()`**: Skips main LLM generation when no Procedure matches and all retrieved Provisions score below `RELEVANCE_THRESHOLD` (`0.08` when `ENABLE_RERANK=True`) or `MIN_RELEVANCE_SCORE` (`0.28` when `ENABLE_RERANK=False`).
- **`respond()` & `respond_stream()`**: Support multi-turn continuity, `regenerate=True`, live SSE streaming (`step`, `token`, `final`), `VerificationLayer` checks, filtered `Citations`, and automatic Conversation persistence. In `respond_stream()`, `LEGAL_FACT`, `PROCEDURAL`, and `UNKNOWN` stream tokens via `IterativeRetriever` + `RAGPipeline`; `GREETING`, `OUT_OF_SCOPE`, `FOLLOW_UP`, `DOCUMENT_PREP`, and `HYBRID` delegate to `_route()`.

### `session_store.py` (`SQLiteSessionStore`, `InMemorySessionStore`)
- Defines `SessionState`, `SessionMessage`, and the `SessionStore` Protocol (`get_or_create`, `get`, `save`, `delete`, `list_sessions`, `rename`).
- **`SQLiteSessionStore`**: Thread-safe SQLite store (`CHAT_DB_PATH`, default `data/chat_history.db`, mounted in Docker via `./data:/app/data`) with `sessions` and `messages` tables (`ON DELETE CASCADE`), persisting Conversation titles (`_auto_title`), messages, Citations, thinking steps, and active Neo4j Procedure navigation state.

---

## 2. RAG Pipeline & Verification (`src/rag/`)

### `rag_pipeline.py` (`RAGPipeline`)
- **Automatic Exact-Section Lookup (`retrieve_chunks`):** Extracts up to 2 explicit Section numbers (`Section 43`, `Sec. 43`, `दफा ४३`, `धारा 43`) via `_extract_section_numbers()`, calls `fetch_section(sec_num, act_source=act_filter)` (with unfiltered fallback), assigns `score >= 1.0`, and prepends them ahead of vector/reranked results. Over-fetches `k * RERANK_FETCH_MULTIPLIER` (`4x`) when `ENABLE_RERANK=True` or `k * CONTEXT_OVERFETCH` (`3x`) otherwise, filtering fragments under `MIN_CHUNK_TEXT_LEN` (`10` chars).
- **Script-Aware Context Packing (`assemble_context`):** Uses `estimate_tokens()` (Devanagari `0.9`, other non-ASCII `0.8`, ASCII `0.25` tokens/char) to pack recent Conversation history (`budget // 4`), Neo4j Procedures (reserving up to `content_budget // 2`), primary Provisions (omitting redundant `section_summary` items when subsection/clause items cover the same Section), and gated Section siblings (`MAX_SIBLINGS_PER_SECTION`, default `3` in `Settings`, up to 2 Sections) within `MAX_CONTEXT_TOKENS` (default `3500`).
- **Grounded Synthesis:** Uses `temperature=0.1` and `RAG_SYSTEM_PROMPT` Rule 5 (*never invent any day count, deadline, fee, document requirement, or subsection number not present verbatim in the retrieved context*).
- **Used-Only Citations (`format_citations`):** Deduplicates Provisions by `(act_source, sec, sub, clause)` and filters them against the generated `answer` (`_is_citation_used`, matching canonical label or Devanagari/ASCII Section number) so the UI `Citations (N)` strip only displays Provisions actually cited in the reply.
- **Pipeline Entry Points (`answer()`, `answer_stream()`):** `answer()` enforces the relevance gate (`RELEVANCE_THRESHOLD = 0.08` when `reranker` is active and no graph matches), filters inactive Provisions, runs deterministic `VerificationLayer.verify()`, and optionally runs `VerificationLayer.audit_claims()` when `ENABLE_CLAIM_VERIFICATION=True` (default `True`).

### `verifier.py` (`VerificationLayer`, `VerificationResult`)
- **Deterministic Post-Generation Verification (`verify()`, zero LLM calls):**
  - Excludes inactive/repealed Provisions before context assembly (`filter_active_provisions`) and appends a `⚠️ Temporal Warning` via `check_temporal()` if retrieved Provisions carry `status != "active"`.
  - Verifies cited Sections (`दफा N` / `Section N`, using `(?<!उप)दफा` so `उपदफा` is never misread as `दफा`), Subsections (`दफा N(M)` / `Section N(M)` when subsection Provisions exist for that Section), Clauses (including inline `, (झ)` markers), Sub-clauses, and Act titles against retrieved metadata **and** verbatim cross-references inside retrieved Provision text and Procedures.
  - Suppresses duplicate per-row/per-sentence `⚠️ Unsupported Claim [Unverified]` lines in user-facing `warnings` when the sole failure is ungrounded citations already reported in `⚠️ Verification Notice` (retaining full `ungrounded_claims` on `VerificationResult`).
  - Skips retrieval meta-commentary (`Source Verification:`, `Note on Procedural Requirements:`, `[Retrieval Gap]`) during claim evaluation, and recognizes English `exception`/`exempt`/`unless` signals in both prose and other table rows during conditionality checks.
  - Requires a 4-digit year on English `Rules` (`Rules, 2064`) and Nepali `नियमावली` matches so generic headings or company Articles of Association do not trigger false `⚠️ Verification Notice` warnings.
- **Optional Claim Audit (`audit_claims()`):** Helper-LLM audit (invoked by `RAGPipeline.answer()` when `ENABLE_CLAIM_VERIFICATION=True`) verifying that cited subsections match the specific legal claims made in the answer, appending a `⚠️ Claim Verification Notice` on mismatch.

---

## 3. OpenAI-Compatible LLM Client (`src/llm/base.py`, `src/llm/llm_client.py`)

- **`BaseLLMClient` (`src/llm/base.py`):** `Protocol` defining `model: str`, `generate(...) -> str`, and `stream(...) -> Iterator[str]` so any OpenAI-compatible API, local Ollama, or test fake is interchangeable.
- **`StandardLLMClient` (`src/llm/llm_client.py`):** Provider-agnostic `POST <base_url>/chat/completions` REST + SSE client (`LLM_TIMEOUT_SECONDS` default `90s`, `LLM_MAX_RETRIES` default `4`, `LLM_RETRY_BASE_SECONDS=2.0`, `LLM_RETRY_MAX_WAIT_SECONDS=60.0`), parsing `Retry-After`, `x-ratelimit-reset-tokens`, and `x-ratelimit-reset-requests` headers with capped jittered exponential backoff on transient HTTP errors (`429`, `500`, `502`, `503`) and network/timeout errors (skipping retries on `429` when `_is_single_request_over_limit` detects a single request exceeds the model's TPM limit).
- **`FallbackLLMClient`:** Fails over across configured endpoints on errors, timeouts, or pre-first-token stream failures, placing failed endpoints on cooldown (`60s` standard, `300s` for `401`/`403`/`Invalid API Key`/`tier_not_allowed`) and backing off across exhausted rounds (`LLM_MAX_RETRIES - 1`).
- **Factories:**
  - `create_llm_client()`: Reads `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, and optional `LLM_FALLBACKS` JSON array (inheriting `LLM_BASE_URL` and `LLM_API_KEY` when omitted in a fallback entry).
  - `create_helper_llm_client()`: Builds an optional `StandardLLMClient` from `LLM_HELPER_MODEL` (separate RPM/TPM bucket for query transformation, completeness planning, and out-of-scope checks; returns `None` when unset).
  - `create_ner_llm_client()`: Builds a dedicated `StandardLLMClient` from `LLM_NER_MODEL` (default `timeout=120s`) with full `LLM_MAX_RETRIES` for batch NER extraction without failing over to lower-RPD chat fallbacks; falls back to `create_llm_client()` when unset.

---

## 4. Modular Web UI (`web/`)

- **Backend (`web/main.py`):** FastAPI app whose `lifespan` initializes `LegalChunkEmbedder`, `QdrantVectorStore`, optional `CrossEncoderReranker` (`ENABLE_RERANK`), `RAGPipeline` (`use_graph=USE_GRAPH`), and `LegalAgent` backed by `SQLiteSessionStore(CHAT_DB_PATH)`.
  - `GET /`: Serves `index.html`.
  - `POST /query`: Synchronous query endpoint (`QueryRequest` → `QueryResponse`).
  - `POST /query/stream`: SSE endpoint emitting `step`, `token`, `final`, and `error` events.
  - `/conversations`: Conversation CRUD (`GET /conversations`, `GET /conversations/{session_id}`, `PATCH /conversations/{session_id}`, `DELETE /conversations/{session_id}`).
  - `GET /health`: Readiness & active session count check.
- **Templates (`web/templates/`):** `index.html` shell (3-pane layout with confirmation `<dialog id="confirmDialog">` and `<div id="toastRegion">`) + Jinja2 partials in `partials/` (`sidebar.html`, `header.html`, `composer.html`, `drawer.html`, `welcome.html`).
- **Static Assets (`web/static/`):** Modular CSS (`tokens.css`, `layout.css`, `chat.css`, `composer.css`, `drawer.css`) and zero-build ES modules (`main.js`, `api.js`, `chat.js`, `drawer.js`, `sidebar.js`, `markdown.js` using `marked` + `DOMPurify`):
  - `drawer.js` (`createDrawerController`): Powers the right-hand **Citations & Procedure Inspector** drawer (`drawer.html`) with a **Citations** tab (Prev/Next navigation, status badge, Provision excerpt, and citation list) and a **Procedure** tab (step progress bar, office/timeline/fee grid, and required documents).
  - `chat.js` (`createChatController`): Renders starter prompts, live thinking steps, streaming Markdown answers, intent badges, inline Procedure cards (`Inspect Procedure →`), clickable `Citations (N)` pills, Copy/Regenerate actions, and stream abort control.
  - `sidebar.js` & `main.js`: Manage dark/light theme persistence (`bizzguide_theme`), collapsible/mobile sidebar, date-grouped & searchable Conversation history with inline rename and delete confirmation, and active Procedure header indicator.
