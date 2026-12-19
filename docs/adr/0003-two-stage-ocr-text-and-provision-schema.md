# Two-Stage OCR Text Intermediate and Self-Contained Provision Schema

Status: accepted

Running GPU **Surya OCR** on a 100+ page Nepali **Act** takes several minutes, so coupling OCR directly to `RegexFormatter` forced a full GPU re-run whenever a regex or metadata heuristic needed adjustment. We split extraction into two stages—saving raw per-page OCR text with `=== PAGE N ===` markers to `extracted_texts/<act_slug>.txt` before `TextCleaner`, and parsing `.txt` into JSON via `--from-text` with a post-extraction `validate_dataset()` check and opt-in `--llm-repair` boundary fallback—instead of generating Markdown headings during OCR or letting an LLM rewrite statutory text. We also upgraded each **Provision** with `act_slug`, `act_title`, `citation`, `page`, `type: "preamble"`, and `provisos`/`explanations` inside `section_summary`, which requires re-running Qdrant and Neo4j ingestion after extraction.
