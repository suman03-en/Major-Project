# LLM Front-Matter Metadata Extraction with Cached Sidecar

Status: accepted

Extends: [ADR-0003](0003-two-stage-ocr-text-and-provision-schema.md)

Regex heuristics in `extract_metadata_from_text` struggled with varied Nepali **Act** and Regulation layouts (cover pages, multi-line amendment footnotes, Act numbers, and commencement dates). Instead of running heuristics alone or sending an entire Act to an LLM, `pdf_extractor` slices up to the first 3 pages of cleaned text—stopping early before Section 1 (`दफा १` / `१. संक्षिप्त नाम`)—and sends only that front matter to `create_llm_client()` (`BaseLLMClient`) to populate a Pydantic-validated `ActMetadata` schema. Successful LLM extractions are cached to `extracted_texts/<act_slug>.meta.json` so `--from-text` re-runs remain fast and deterministic unless `--refresh-metadata` is passed, while `--no-llm-metadata` or any LLM failure automatically falls back to `extract_metadata_from_text`.
