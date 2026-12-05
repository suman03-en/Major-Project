# Agent, RAG, LLM & Web Modules (`src/agent/`, `src/rag/`, `src/llm/`, `web/`)

This document covers the conversational orchestration, query transformation, grounded retrieval, deterministic verification, and web interface layers.

---

## 1. Agent Orchestration (`src/agent/`)

### `intent_classifier.py`
Deterministic `<1 ms` keyword classifier routing queries into `IntentType`:
- `GREETING`: only triggers on short standalone greetings (`<= 4` words with no legal, procedural, or document keywords). Word boundaries (`\b`) are enforced on all ASCII/Romanized keywords so substrings like `"hi"` in `"which"` or `"himself"` never false-match.
- `PROCEDURAL`, `LEGAL_FACT`, `DOCUMENT_PREP`, `HYBRID`, `FOLLOW_UP`, `UNKNOWN`, and `OUT_OF_SCOPE`.
- Generic English question phrases (`"what is"`, `"define"`, `"explain"`) are excluded from `_LEGAL_FACT_KW`; domain entity nouns (`company`, `tax`, `कम्पनी`) sit in `_DOMAIN_ENTITY_KW` as a fallback before `UNKNOWN`.

### `query_transformer.py`
Pluggable **Query Transformation Layer** sitting between intent classification and retrieval:
- **`QueryType`**: `SIMPLE`, `BROAD` (Multi-Query expansion), `MULTI_PART` (Query Decomposition).
- **`QueryTypeClassifier` Protocol**: Clean seam (`classify(query) -> QueryType`) so a future trained mBERT model can drop in without touching retrieval or agent routing.
- **`QueryTransformer`**: In one `LLM_HELPER_MODEL` call, classifies query shape and generates 1–3 Nepali Devanagari search queries (translating English and Romanized Nepali too so `BGE-M3` sparse + dense vectors both match Nepali statutes). Fails open to `SIMPLE` on errors.
- Controlled by `ENABLE_QUERY_TRANSFORM` in `Settings` (default `True`).

### `iterative_retriever.py`
Bounded multi-loop retrieval (`AGENT_MAX_LOOPS=2`, `AGENT_MAX_PROVISIONS=8`):
- **Loop 1:** Runs single-query `search_clauses(top_k=8)` or, when `QueryTransformer` produces multiple `search_queries`, runs `search_clauses(q, top_k=5)` per sub-query and fuses results via **Reciprocal Rank Fusion (`_fuse_rrf`)** deduplicated by `chunk_id`.
- Also queries Neo4j (`search_graph`) across all transformed sub-queries when `USE_GRAPH=true`.
- **Loop 2:** Uses `LLM_HELPER_MODEL` completeness planner (`_check_completeness`) to fetch cross-referenced sections (`fetch_section`) or fill gaps if `len(chunks) < AGENT_MAX_PROVISIONS`.

### `agent.py` (`LegalAgent`)
- **`_prepare_turn()`**: Loads recent turns (`prior[-4:]`), classifies intent, escalates `UNKNOWN` queries (with history) to `LLM_HELPER_MODEL` to filter `OUT_OF_SCOPE` queries (failing open to `LEGAL_FACT`), rewrites follow-ups, and runs `QueryTransformer`.
- **`_has_relevant_context()`**: Skips main LLM generation when all retrieved provisions score below `MIN_RELEVANCE_SCORE` (`0.28`, or `RELEVANCE_THRESHOLD` when `ENABLE_RERANK=True`) and no graph procedures match.
- **`respond()` & `respond_stream()`**: Support multi-turn continuity, `regenerate=True`, live SSE streaming (`step`, `token`, `final`), and automatic session persistence.

### `session_store.py` (`SQLiteSessionStore`)
Thread-safe SQLite store (`data/chat_history.db`, mounted in Docker via `./data:/app/data`) with `sessions` and `messages` tables (`ON DELETE CASCADE`), storing conversation titles, messages, citations, thinking steps, and active Neo4j procedure navigation state.

---

## 2. RAG Pipeline & Verification (`src/rag/`)

### `rag_pipeline.py`
- **Automatic Exact-Section Lookup (`retrieve_chunks`):** Extracts explicit section numbers (`Section 43`, `Sec. 43`, `दफा ४३`, `धारा 43`) via `_extract_section_numbers()`, calls `fetch_section(sec_num, act_source=act_filter)` (with unfiltered fallback), tags exact hits with `score >= 1.0`, and prepends them ahead of reranked vector results so cross-encoder reranking cannot drop exact section matches.
- **Script-Aware Context Packing (`assemble_context`):** Uses `estimate_tokens()` (Devanagari `0.9` tokens/char vs ASCII `0.25`) to pack recent history (`budget // 4`), primary Provisions, gated section siblings (`MAX_SIBLINGS_PER_SECTION`), and Neo4j Procedures within `MAX_CONTEXT_TOKENS`.
- **Grounded Synthesis:** Uses `temperature=0.1` and `RAG_SYSTEM_PROMPT` Rule 5 (*never invent unretrieved day counts, fees, or subsection numbers*).
- **Used-Only Citations (`format_citations`):** Filters formatted citations against the generated `answer` (matching label or Devanagari/ASCII section number) so UI `Sources (N)` only displays provisions actually used in the reply.

### `verifier.py` (`VerificationLayer`)
Zero-LLM-call deterministic verification:
- Excludes inactive/repealed Provisions from context assembly (`filter_active_provisions`) and appends a `Temporal Warning` if inactive provisions were retrieved.
- Verifies cited sections (`दफा N` / `Section N`) and Act titles against retrieved metadata **and** verbatim cross-references inside retrieved chunk text (e.g., `दफा ८०`, `दामासाही ऐन`).
- Requires a 4-digit year on English `Rules` matches (`Rules, 2064`) so generic headings like `"Conversion Rules"` do not trigger false `Verification Notice` warnings.

---

## 3. OpenAI-Compatible LLM Client (`src/llm/llm_client.py`)

- **`StandardLLMClient`**: Provider-agnostic `POST <base_url>/chat/completions` client (`timeout=30s`), parsing `Retry-After` / `x-ratelimit-reset-*` headers with capped jittered exponential backoff on `429` and `503`.
- **`FallbackLLMClient`**: Fails over immediately across endpoints on `429`, `503`, or pre-first-token timeouts/errors, backing off only when all endpoints fail.
- **`create_llm_client()` & `create_helper_llm_client()`**: Support `LLM_HELPER_MODEL` (separate RPM/TPM bucket for planning/transformation) and same-provider `LLM_FALLBACKS` inheritance (`base_url` and `api_key` default to `LLM_BASE_URL` and `LLM_API_KEY` when omitted).

---

## 4. Modular Web UI (`web/`)

- **Backend (`web/main.py`):** FastAPI app serving `/`, `/static`, `/query/stream` (SSE), and `/conversations` CRUD (`GET`, `PATCH`, `DELETE`).
- **Templates (`web/templates/`):** `index.html` shell + Jinja2 partials in `partials/` (`sidebar.html`, `header.html`, `composer.html`, `welcome.html`).
- **Static Assets (`web/static/`):** Modular CSS (`tokens.css`, `layout.css`, `chat.css`, `composer.css`) and zero-build ES modules (`main.js`, `api.js`, `chat.js`, `sidebar.js`, `markdown.js` using `marked` + `DOMPurify`).
