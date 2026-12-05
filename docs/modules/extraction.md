# Extraction Module (`src/extraction/`)

The extraction module is responsible for reading raw Nepali PDF files and converting them into structured, hierarchical JSON datasets.

---

## 1. `extractor.py`

**Purpose**: Handles the heavy lifting of reading PDFs and performing Optical Character Recognition (OCR) on the pages.

**Key Components**:
- **`PdfExtractor` Class**: A context manager (`__enter__` / `__exit__`) that wraps the `PyMuPDF` document object and accepts `force_ocr: bool = False`.
- **`classify_page(page)`**: Routes each page into `"unicode"` (direct PyMuPDF text), `"legacy"` (Preeti/Kantipur span conversion via `convert_legacy_nepali()`), or `"ocr"` (scanned image, `(cid:` artifacts, or high PUA/replacement garbage ratio).
- **`is_garbled_nepali_text(text)`**: Post-extraction sanity check that detects mis-mapped legacy-font / broken-CMap artifacts (such as `९१०` instead of `(१)` or `पररच्छेद`) and automatically falls back to **Surya OCR**.
- **`_load_surya_models()`**: Lazily loads Surya detection and recognition models into GPU on the first OCR page. Purely digital Unicode pages never pay the GPU warm-up cost unless `--force-ocr` is passed.
- **`_ocr_page(page)`**: Renders the page at 300 DPI, crops the top URL header strip, runs **Surya OCR** with Nepali (`ne`) language, and sorts `text_lines` by visual row (`y`-band) then `x1` via `_sort_ocr_lines_by_row()` so left-margin `Section` numbers stay at the start of their heading line.
- **`close()`**: Deletes Surya model references and calls `torch.cuda.empty_cache()` to free VRAM after extraction.

**VRAM tuning** (RTX 3050 4 GB) is set in [`Dockerfile.gpu`](../../Dockerfile.gpu) and the `ocr` service (`profiles: ["gpu"]`) in [`compose.yaml`](../../compose.yaml):
- `RECOGNITION_BATCH_SIZE=2`
- `DETECTOR_BATCH_SIZE=2`
- `TORCH_CUDA_ALLOC_CONF=expandable_segments:True`

**Dependencies**: `pymupdf` (fitz), `surya-ocr`, `torch==2.5.1+cu121`, `pillow` (installed in the GPU image; omitted from CPU `requirements-dev.txt`).

---

## 2. `cleaner.py`

**Purpose**: Normalizes the raw text output from Surya OCR.

**Key Components**:
- **`TextCleaner` Class**: Contains regex patterns to fix common OCR mistakes.
- **`clean(text)`**: 
  - Removes repeating whitespace and newlines.
  - Fixes broken Devanagari Unicode sequences (e.g., dangling matras).
  - Normalizes different types of hyphens and quotes.

---

## 3. `formatter.py`

**Purpose**: Parses the cleaned, flat text line-by-line to build a nested hierarchy (Chapter -> Section -> Sub-section -> Clause).

**Key Components**:
- **`RegexFormatter` Class**: Maintains state variables (e.g., `current_ch`, `current_sec`) as it iterates over the text.
- **Hierarchy Detection**: Uses specific Devanagari regex patterns to identify:
  - `परिच्छेद` (Chapter)
  - `दफा` (Section)
  - `उपदफा` (Sub-section)
  - `खण्ड` (Clause)
- **Proviso & Explanation Splitting**: 
  - Uses regex to safely split `तर` (Provisos) and `स्पष्टीकरणः` (Explanations) from the main clause text. It handles multiple provisos per clause.
- **Upgraded `Provision` Schema**:
  - Every `Provision` carries `act_slug`, `act_title`, `citation`, `page`, `hierarchy` (including optional `sec_suffix` for amended sections like `१८७क`), `parent_id`, `status`, `effective_date`, `bs_year`, `text`, optional `provisos`/`explanations`/`refs`, and `stats`.
  - Preamble text (`प्रस्तावना`) is emitted with `type: "preamble"`, `अनुसूची` forms/tables are kept as cohesive `type: "anusuchi"` `Provision`s without fragmenting form fields, and `section_summary` provisions include child `provisos` and `explanations`.
- **Token Estimation**: Estimates token count for Devanagari using a character-length heuristic (`len // 3`) since standard word counts are inaccurate for this script.

---

## 4. `validator.py` & Two-Stage `.txt` Intermediate

**Purpose**: Decouples slow GPU OCR from deterministic structural parsing (`PDF → extracted_texts/<act_slug>.txt → extracted_jsons/<act_slug>_dataset.json`).

- **`parse_paged_text()` / `format_paged_text()`** (`src/cli/pdf_extractor.py`): Saves raw per-page OCR text with `=== PAGE N ===` markers before `TextCleaner.clean()`, and supports `--from-text` to re-run `TextCleaner` + `RegexFormatter` in under a second.
- **`validate_dataset()`**: Audits generated `Provision`s for duplicate IDs, missing sequential `Section`s, `ch` without `sec`, and tiny stub `Provision`s (`< 20` chars).
- **`repair_flagged_text_windows()`**: Opt-in `--llm-repair` fallback that sends only small windows around flagged missing-section anomalies to identify header boundaries without rewriting statutory text.
