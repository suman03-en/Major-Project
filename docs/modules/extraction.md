# Extraction Module (`src/extraction/`)

The extraction module reads Nepali legal PDFs (and procedural Citizen Charters), cleans OCR/font artifacts, extracts validated Act metadata, and produces structured **Provision** and **Procedure** datasets.

---

## 1. `extractor.py`

**Purpose**: Extracts per-page text from Nepali PDFs using a 3-way page router and lazy-loaded GPU Surya OCR.

**Key Components**:
- **`PdfExtractor` Class**: Context manager (`__enter__` / `__exit__`) wrapping `fitz.open(pdf_path)` and accepting `force_ocr: bool = False`.
- **`classify_page(page)`**: Routes each page to:
  - `"unicode"`: Direct PyMuPDF text when Devanagari character ratio is `>= 0.30`.
  - `"legacy"`: Span-level legacy ASCII Nepali font conversion via `extract_legacy_spans()` + `convert_legacy_nepali()` for `LEGACY_NEPALI_FONTS` (`preeti`, `kantipur`, `kalimati`, `fontasy`, `sagarmatha`).
  - `"ocr"`: Empty text spans, `(cid:<num>)` artifacts, or Private Use Area / replacement character (`U+E000–U+F8FF`, `\uFFFD`) ratio `> 0.15`.
- **`is_garbled_nepali_text(text)`**: Post-extraction sanity check detecting broken-CMap or mis-mapped legacy font artifacts (e.g. `९[०-९क-ह]{1,3}०`, `पररच्छेद`, `रनिष्ट्रार`) and falling back to Surya OCR.
- **`_load_surya_models()`**: Lazily loads Surya detection and recognition models on the first OCR page; purely digital Unicode/legacy pages pay zero GPU warm-up cost unless `--force-ocr` is passed.
- **`_ocr_page(page)`**: Renders the page at 300 DPI, crops the top 7% URL header strip (`HEADER_CROP_PCT = 0.07`), runs Surya OCR (`[["ne"]]`), and sorts `text_lines` by visual row (`y`-center band) then `x1` via `_sort_ocr_lines_by_row()`.
- **`close()`**: Closes the PDF and clears Surya model references + `torch.cuda.empty_cache()` to release VRAM.

**VRAM Tuning** (RTX 3050 4 GB, set in [`Dockerfile.gpu`](../../Dockerfile.gpu) and `compose.yaml`):
- `RECOGNITION_BATCH_SIZE=2`
- `DETECTOR_BATCH_SIZE=2`
- `TORCH_CUDA_ALLOC_CONF=expandable_segments:True`

**Dependencies**: `pymupdf` (`fitz`), `surya-ocr`, `torch`, `pillow`.

---

## 2. `cleaner.py`

**Purpose**: Deterministically normalizes raw extracted text (OCR or digital) with zero LLM calls.

**Key Components**:
- **`TextCleaner.clean(text)`**:
  - Applies Unicode NFC normalization (`unicodedata.normalize("NFC", text)`).
  - Strips Private Use Area characters (`U+E000–U+F8FF`), zero-width/invisible characters, control characters, isolated long Latin runs (`[A-Za-z]{8,}`), `(cid:...)` / `CID+...` markers, and `=== PAGE N ===` delimiters.
  - Applies `_GENERAL_DEVANAGARI_OCR_RULES` (morphological/diacritic regex normalization for Surya Devanagari output) and `NEPALI_LEGAL_OCR_FIXES` (curated legal OCR confusion-pair dictionary).
  - Removes `www.lawcommission.gov.np`, recurring amendment footnotes, standalone page numbers, punctuation-only lines, and collapses spaces and excessive newlines (`\n{3,}` → `\n\n`).

---

## 3. `metadata_extractor.py`

**Purpose**: Extracts structured Act metadata from front-matter pages via LLM with Pydantic validation and regex fallback.

**Key Components**:
- **`ActMetadata` & `AmendedRef`**: Pydantic v2 models validating `title`, `number`, `bs_year` (coerced from Nepali/ASCII 4-digit strings via `nepali_to_int()`), `date_published`, `date_commenced`, `effective_date`, `status`, `type`, `source`, `lang`, and `amended_refs`.
- **`select_front_matter(cleaned_pages, max_pages=3)`**: Collects front-matter text up to `max_pages` pages, stopping before **Section** 1 (`दफा १` or `१. संक्षिप्त नाम`).
- **`extract_metadata_with_llm(front_matter_text, llm_client=None, fallback_fn=None)`**: Calls `create_llm_client()` (`temperature=0.0`) to extract `ActMetadata` JSON and returns `(metadata_dict, used_llm)`. Falls back cleanly to `fallback_fn` (e.g., `extract_metadata_from_text()` in `src/cli/pdf_extractor.py`) when the LLM client is unconfigured or returns invalid JSON.

---

## 4. `formatter.py`

**Purpose**: Parses cleaned, page-delimited statutory text line-by-line into hierarchical **Provisions**.

**Key Components**:
- **`RegexFormatter(act_metadata, act_slug)`**: Stateful line-by-line parser tracking `current_ch`, `current_sec`, `current_sec_suffix`, `current_sub`, `current_clause`, `is_anusuchi`, `_in_preamble`, and `current_page`.
- **OCR Line & Footnote Normalization**:
  - `_extract_page_amendment_footnotes()` extracts marginal amendment footnotes by page, marker, and **Section** before body parsing.
  - `_normalize_ocr_lines()` strips stray marginal glyphs, tags canonical amendment markers (`_MARKER_CANONICAL_MAP`), pairs bare trailing **Section** numbers with preceding heading lines, and pre-splits mid-line headers/subsections.
- **Hierarchy & Special Blocks**:
  - Identifies `प्रस्तावना` (`type: "preamble"`), `अनुसूची` (`type: "anusuchi"` / `anusuchi_*` keeping schedule content cohesive), `परिच्छेद` (Chapter `ch`), `दफा` (Section `sec`, including `sec_suffix` such as `१८७क` and recovery of dropped/garbled margin numbers), `उपदफा` (Sub-section `sub`), and `खण्ड` (Clause `clause`).
  - Splits `स्पष्टीकरणः` (Explanations) and multiple `तर` (Provisos) per **Provision**.
  - Splits oversized text exceeding `MAX_CHUNK_CHARS` (`1200`) via `_split_oversized_text()` (`-p{idx}` suffixes) and disambiguates colliding IDs with `-dup{idx}`.
- **`Provision` Schema (`_build_provision_chunk()`)**: Emits `id`, `type`, `act_slug`, `act_title`, `hierarchy`, `parent_id`, `citation` (`_format_provision_citation()`), `page`, `status`, `effective_date`, `bs_year`, `text`, optional `provisos`, `explanations`, `amendment_note`, `refs` (`extract_references()`), and `stats` (`characters`, `tokens` via `max(1, len(text) // 3)`).
- **`_build_section_summaries()`**: Emits one deterministic `section_summary` **Provision** per **Section** (excluding `preamble` and `anusuchi*`), combining child texts, `provisos`, and `explanations`.

---

## 5. `procedure_formatter.py`

**Purpose**: Zero-LLM formatter converting non-statutory procedural guides and Citizen Charters (`नागरिक बडापत्र`) into Qdrant-compatible **Provisions** and Neo4j-compatible **Procedures**.

**Key Components**:
- **`ProcedureFormatter(act_metadata=None, act_slug="procedure")`**:
  - Parses both labeled narrative sections (`सेवाको नाम`, `आवश्यक कागजात`, `फाराम`, `कार्यालय`, `दस्तुर/शुल्क`, `समयावधि`, `प्रक्रिया/चरण`, numbered/bulleted steps) and Markdown pipe-delimited tables (`_parse_pipe_row()`, `_classify_table_column()`).
  - Extracts inline offices + inferred level (`केन्द्र`, `प्रदेश`, `स्थानीय` via `_infer_office_level()`), documents, forms, fees (`_parse_fees()`), and durations (`_extract_inline_duration()`).
  - `process_text(full_text)` returns `act_metadata`, `chunks` (`type: "procedure"` overview + `type: "procedure_step"` **Provisions**), `procedures`, and `ner_result` (`entities` matching `NERPipelineResult`).

---

## 6. `validator.py` & Two-Stage `.txt` Intermediate

**Purpose**: Decouples slow GPU OCR from deterministic structural parsing (`PDF → extracted_texts/<act_slug>.txt + <act_slug>.meta.json → extracted_jsons/<act_slug>_dataset.json`) and audits output quality.

**Key Components**:
- **`parse_paged_text()` / `format_paged_text()`** (`src/cli/pdf_extractor.py`): Persists raw per-page OCR text with `=== PAGE N ===` markers so `--from-text` can re-run `TextCleaner` + `RegexFormatter` without re-running OCR.
- **`validate_dataset(dataset)`**: Audits **Provisions** (skipping `section_summary` and `anusuchi*` for section-sequence checks) for `duplicate_ids`, `disambiguated_ids` (`-dup`), `missing_sections`, `ch_without_sec`, and `tiny_chunks` (`< TINY_PROVISION_THRESHOLD`, `20` chars, excluding `preamble`).
- **`format_validation_summary(report)`**: Formats a concise anomaly summary.
- **`repair_flagged_text_windows(cleaned_text, missing_sections, llm_client)`**: Opt-in (`--llm-repair`) repair that sends small candidate line windows (up to the first 20 missing **Sections**) to `llm_client.generate()` to locate header boundaries without rewriting statutory text.
