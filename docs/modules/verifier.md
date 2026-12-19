# Verification Module (`src/rag/verifier.py`)

`VerificationLayer` is a **deterministic, zero-LLM** post-generation verifier that inspects every answer produced by `RAGPipeline` / `LegalAgent` against the retrieved **Provisions** and **Procedures** before returning it to the user. It also exposes an optional helper-LLM audit (`audit_claims()`) when `ENABLE_CLAIM_VERIFICATION=True`.

---

## 1. High-Level Pipeline

![Deterministic VerificationLayer Pipeline](../figures/verification_layer.png)

```mermaid
flowchart TD
    A["LLM Answer + Retrieved Provisions & Procedures"] --> B["check_temporal()<br/>Flag repealed/amended status"]
    A --> C["filter_active_provisions()<br/>Active-only grounding pool"]
    C --> D["_build_grounding_context()<br/>sections, subsections, clauses, subclauses, acts, tokens, numbers"]
    A --> E["_extract_markdown_table_rows()<br/>Split 10-field tables vs. prose"]
    D --> F["_collect_citation_failures()<br/>Sections, Subsections, Clauses, Sub-clauses, Acts, Act-Section pairs"]
    D --> G["_evaluate_claims()<br/>Numeric facts + cross-lingual token overlap"]
    C --> H["_evaluate_authority_mismatch()<br/>Subordinate Tier >= 3 labeled Statutory"]
    C --> I["_evaluate_conditionality()<br/>Omitted provisos / exceptions"]
    C --> J["_detect_cross_instrument_conflicts()<br/>Act vs. Directive numeric divergence"]
    B & F & G & H & I & J --> K["Assemble Warnings<br/>(deduplicate citation-only claim lines)"]
    K --> L["VerificationResult<br/>answer, is_valid, detailed lists, warnings"]
```

---

## 2. Return Schema (`VerificationResult`)

| Field | Type | Description |
| :--- | :--- | :--- |
| `answer` | `str` | Original answer with warning lines appended if any check failed |
| `is_valid` | `bool` | `True` only when all warning lists are empty |
| `cited_sections` | `list[int]` | Deduplicated Section numbers extracted from prose and table rows |
| `cited_acts` | `list[str]` | Deduplicated Nepali/English Legal Instrument titles cited |
| `ungrounded_citations` | `list[str]` | Sections, Subsections, Clauses, Sub-clauses, Acts, or Act–Section pairs not grounded in context |
| `ungrounded_claims` | `list[str]` | Full list of claim sentences/rows that failed verification (retained for evaluation/debugging even when deduplicated in user-facing `warnings`) |
| `inactive_provisions` | `list[dict]` | Metadata for retrieved Provisions whose `status` is not `"active"` (e.g., `repealed`, `amended`) |
| `authority_mismatches` | `list[str]` | Subordinate instruments (`authority_tier >= 3`) claimed as `Statutory` |
| `conditionality_warnings` | `list[str]` | Retrieved provisos/exceptions omitted from the answer |
| `conflicts` | `list[str]` | Numeric divergence between Statutory (`tier <= 2`) and Subordinate (`tier >= 3`) sources not reconciled in the answer |
| `warnings` | `list[str]` | Final formatted warning strings appended to `answer` |

---

## 3. Core Checks in Detail

### 3.1 Temporal Status Check (`check_temporal` & `filter_active_provisions`)
- Inspects `provision["status"]` on every retrieved Provision.
- Any status other than `""`, `None`, or `"active"` (case-insensitive) is reported in `inactive_provisions` and emits:
  - `⚠️ Temporal Warning: Retrieved context includes inactive provisions: ...`
- Active Provisions form the grounding pool for citation and claim checks; if **all** retrieved chunks are inactive, `verify()` falls back to all chunks so citation checks still run alongside the temporal warning.

### 3.2 Grounding Context Construction (`_build_grounding_context`)
Builds an immutable `_GroundingContext` from active Provisions and Neo4j Procedures:
- **`sections`**: Collected from `hierarchy.sec`, Procedure `section`/`sec`/`sections` fields, and verbatim `दफा N` / `Section N` cross-references inside Provision `text`.
- **`subsections`**: `(sec, sub)` pairs collected from:
  1. Structured `hierarchy.sec` + `hierarchy.sub`.
  2. Procedure step `section` + `subsection`.
  3. Explicit line-start `\n(N)` markers inside Provision `text` (including verbatim `section_summary` chunks). Generic summaries **without** `(N)` markers do not validate arbitrary subsections.
- **`clauses` & `subclauses`**:
  - Structured `(sec, sub, clause)` and `(sec, clause, sub_cl)` tuples from `hierarchy`.
  - Scans Provision `text` line-by-line while tracking `active_sub` (updated whenever a line starts with `(N)`), extracting explicit Clause markers matching `_CLAUSE_LINE_MARKER_PATTERN` (`(?:^|\n|[,;।]\s*|\)\s*)\s*\(\s*([क-ह])\s*\)`). This handles:
    - Standalone markers like `(क)` at line start
    - Chained markers like `(2)(क)` in `section_summary` chunks
    - Inline markers like `(2)(ज) ..., (झ)` inside the same line/clause
- **`acts` & `act_sections`**: Canonicalized via `_normalize_act_tokens()` (Devanagari digits → ASCII, lowercased, mapped via `_ACT_TOKEN_MAP` such as `कम्पनी → company`, `ऐन → act`, `नियमावली → regulation`, `निर्देशिका → directive`), preserving 4-digit year matching.
- **`corpus_tokens` & `corpus_numbers`**: Tokenized combined text (`text`, `act_source`, `act_name`, `act_title`, `citation`, `amendment_note`, `provisos`, `explanations`, `sec_title`, plus Neo4j Procedure steps/documents/fees) with Nepali suffix stripping and `_CROSS_LINGUAL_TERM_MAP` (Nepali ↔ English legal terms).

### 3.3 Citation Extraction & Negative Lookbehind Safety
All Nepali `दफा` regexes (`_SECTION_PATTERN`, `_SECTION_LIST_PATTERN`, `_SUBSECTION_PATTERN`, `_SUBSECTION_GROUP_PATTERN`, `_CLAUSE_CITE_PATTERN`, `_SUBCLAUSE_CITE_PATTERN`, `_ACT_SECTION_PAIR_NEPALI`) use a negative lookbehind `(?<!उप)`:
- **`उपदफा 2`** is never misparsed as **`दफा 2`**.
- Nepali `नियमावली` / `निर्देशिका` citations require a 4-digit year so generic words like "articles/regulations" do not trigger false `Verification Notice` warnings.

`_collect_citation_failures()` validates:
1. Cited **Sections** (`दफा N` / `Section N`)
2. Cited **Subsections** (`दफा N(M)` / `subsection (M) of Section N`) when Section `N` is grounded
3. Cited **Clauses** (`दफा N खण्ड (क)` / `दफा N(M)(क)` / `Section N Clause (a)`) against exact `(sec, sub, clause)` when `sub` is specified, or any `(sec, _, clause)` otherwise
4. Cited **Sub-clauses** (`दफा N खण्ड (क) उपखण्ड (१)`)
5. Cited **Acts / Regulations / Directives**
6. Explicit **Act–Section pairs** (e.g., preventing a valid Section number from Act A being misattributed to Act B)

### 3.4 10-Field Markdown Table Handling (`_extract_markdown_table_rows`)
- Parses Markdown tables containing `Legal source`, `Section`, or `Requirement` headers separately from prose.
- Converts each row into a canonical Nepali citation string via `_table_row_citation_phrase()` (e.g., `कम्पनी ऐन, २०६३ दफा 4 उपदफा (2) खण्ड (क)`).
- Evaluates prose columns (`requirement`, `applicability`, `exception`, `interpretation`) without treating table Section/Subsection/Clause digits as quantitative legal figures.

### 3.5 Claim Grounding (`_evaluate_claims`)
Splits prose into sentences (preserving abbreviations like `रु.`, `Sec.`, `e.g.`) and combines them with table-row prose entries:
1. **Skips retrieval meta-commentary** matching `_META_COMMENTARY_PATTERN` (`Source Verification:`, `Note on Procedural Requirements:`, `Retrieval Gap:`, `[Retrieval Gap]`).
2. Filters to legal claims using `_is_legal_claim()` (citations, legal quantities, or `_CLAIM_KEYWORDS` such as `पर्नेछ`, `must`, `shall`, `statutory`, `fee`, `register`, etc.).
3. Flags failures in order:
   - Ungrounded citations (`ungrounded citation(s): ...`)
   - Empty retrieved corpus (`no supporting retrieved text`)
   - Non-citation numeric figures missing from `corpus_numbers` (`figure(s) not found in retrieved text: ...`)
   - Low cross-lingual substantive token overlap (`< 1` with a grounded citation, `< 2` without one, when claim has `>= 3` substantive tokens) → `claim lacks supporting terms in retrieved text`.

### 3.6 Authority Tier Mismatch (`_evaluate_authority_mismatch`)
- Checks each sentence asserting `Statutory`, `ऐनद्वारा अनिवार्य`, `कानूनी बाध्यता`, `statutory obligation`, or `mandated by the Act`.
- Flags if the cited instrument in that sentence has `min(authority_tier) >= 3` (Regulation, Rule, Directive, Notice, etc.), emitting `⚠️ Authority Mismatch Warning`.
- Falls back to a corpus-wide check if all retrieved Provisions are non-statutory and none are Tier 1–2.

### 3.7 Conditionality & Proviso Check (`_evaluate_conditionality`)
- Collects explicit `provisos` from retrieved Provisions (or `तर ` clauses when verifying tables).
- For **table answers**: flags `Mandatory` + empty/`None` rows only if **no** row in the table has a non-empty `Exception` cell **and** the prose omits exception signals (`तर`, `अपवाद`, `शर्त`, `बाहेक`, `प्रतिबन्धात्मक`, `proviso`, `except`, `exception`, `unless`, `exempt`, `conditional`).
- For **prose-only answers**: strips placeholder labels (`Exception: None`, `Conditionality: Mandatory`) and checks for the same Nepali/English exception signals.

### 3.8 Cross-Instrument Conflict Detection (`_detect_cross_instrument_conflicts`)
- Groups numeric tokens across retrieved Provisions by `authority_tier <= 2` (statutory) vs. `authority_tier >= 3` (subordinate).
- If the answer asserts a subordinate-only divergent figure without mentioning the statutory figure or a reconciliation term (`conflict`, `hierarchy`, `अधीन`, `विपरीत`, `बाझिएको`, `भिन्नता`, `अनुसार ऐन`), emits `⚠️ Cross-Instrument Conflict Notice`.

### 3.9 Warning Deduplication in `verify()`
To keep user-facing chat answers readable while preserving full audit data:
- `Verification Notice` lists every ungrounded citation once.
- When an `Unsupported Claim [Unverified]` failure's **sole** reason is `ungrounded citation(s): ...` and **every** citation in that failure is already present in `Verification Notice`, the duplicate per-row / per-sentence warning line is omitted from `warnings`.
- Non-citation failures (numeric mismatches, missing corpus support) are always shown individually.
- All ungrounded claims remain recorded in `VerificationResult.ungrounded_claims`.

---

## 4. Optional Helper-LLM Claim Audit (`audit_claims`)

When `ENABLE_CLAIM_VERIFICATION=True`, `RAGPipeline` can invoke `VerificationLayer.audit_claims(answer, chunks, llm_client)`:
- Sends up to 8 retrieved Provisions (350 chars each, labeled `[दफा sec(sub)]`) and the generated answer to `llm_client` at `temperature=0.0`.
- Expects `"OK"` when every cited subsection matches its stated rule; otherwise returns `⚠️ Claim Verification Notice: <verdict>`.
- Fails silently (`None`) on runtime/network errors so deterministic verification still completes cleanly.

---

## 5. Related Files

- Implementation: [`src/rag/verifier.py`](../../src/rag/verifier.py)
- Unit & regression tests: [`tests/test_verifier.py`](../../tests/test_verifier.py)
- Integration & pipeline docs: [`docs/modules/agent_and_rag.md`](agent_and_rag.md)
- Design context: [`ADR 0006`](../adr/0006-parent-section-grounding-and-authority-hierarchy.md)
