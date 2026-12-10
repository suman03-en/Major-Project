import argparse
import glob
import json
import logging
import os
import re

from pydantic import ValidationError

from src.config import get_settings
from src.extraction.cleaner import TextCleaner
from src.extraction.extractor import PdfExtractor
from src.extraction.formatter import RegexFormatter
from src.extraction.metadata_extractor import (
    ActMetadata,
    extract_metadata_with_llm,
    resolve_authority_metadata,
    select_front_matter,
)
from src.extraction.validator import (
    format_validation_summary,
    repair_flagged_text_windows,
    validate_dataset,
)

_PAGE_MARKER_RE = re.compile(r"^===\s*PAGE\s+(\d+)\s*===\s*$", re.MULTILINE)


def parse_paged_text(raw_text: str) -> list[tuple[int, str]]:
    """Split a ``=== PAGE N ===`` delimited text file into ``(page_num, text)`` pairs."""
    matches = list(_PAGE_MARKER_RE.finditer(raw_text))
    if not matches:
        return [(1, raw_text)]
    pages: list[tuple[int, str]] = []
    for idx, m in enumerate(matches):
        page_num = int(m.group(1))
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        pages.append((page_num, raw_text[start:end].strip()))
    return pages


def format_paged_text(pages: list[tuple[int, str]]) -> str:
    """Serialize ``(page_num, text)`` pairs with ``=== PAGE N ===`` delimiters."""
    parts = [f"=== PAGE {page_num} ===\n{text.strip()}" for page_num, text in pages]
    return "\n\n".join(parts) + "\n"


def extract_metadata_from_text(front_matter_text):
    """
    Dynamically extract metadata from the first few pages of the act.
    """
    from src.utils import nepali_to_int

    metadata = {
        "title": "Unknown Act",
        "number": "",
        "bs_year": None,
        "date_published": None,
        "date_commenced": None,
        "type": "act",
        "source": "",
        "lang": "ne",
        "amended_refs": [],
    }

    lines = [line.strip() for line in front_matter_text.split("\n") if line.strip()]

    # Heuristics for Title: skip numbered amendment footnotes and boilerplate.
    for line in lines[:25]:
        normalized_line = re.sub(r"(?<=[०-९\d])\s+(?=[०-९\d])", "", line)
        if re.match(r"^[०-९\d]+\.", normalized_line):
            continue
        if "संशोधन गर्ने ऐन" in normalized_line or normalized_line.endswith("।"):
            continue
        if "ऐन" in normalized_line and re.search(r"[०-९\d]{4}", normalized_line):
            metadata["title"] = re.sub(r"\s+", " ", normalized_line).strip()
            year_match = re.search(r"([०-९\d]{4})", metadata["title"])
            if year_match:
                metadata["bs_year"] = nepali_to_int(year_match.group(1))
            break

    if metadata["title"] == "Unknown Act":
        quoted_match = re.search(r"[“\"]([^”\"]*ऐन[^”\"]*[०-९\d]{4})[”\"]", front_matter_text)
        if quoted_match:
            metadata["title"] = quoted_match.group(1).strip()
            year_match = re.search(r"([०-९\d]{4})", metadata["title"])
            if year_match:
                metadata["bs_year"] = nepali_to_int(year_match.group(1))

    # Fallback: if the ऐन-based heuristic didn't find a title,
    # scan first page lines for common Nepali legal document type keywords.
    if metadata["title"] == "Unknown Act":
        # Common document types found on title pages of Nepali legal PDFs
        doc_type_keywords = [
            "संविधान",
            "ऐन",
            "निर्देशिका",
            "नियमावली",
            "विनियमावली",
            "नियम",
            "कार्यविधि",
            "आदेश",
            "नीति",
            "सन्धि",
            "सम्झौता",
            "अधिनियम",
            "संहिता",
            "मापदण्ड",
            "सूचना",
            "विज्ञप्ति",
            "अधिसूचना",
        ]
        # Map keywords to document type values
        doc_type_map = {
            "संविधान": "constitution",
            "ऐन": "act",
            "निर्देशिका": "directive",
            "नियमावली": "regulation",
            "विनियमावली": "bylaw",
            "नियम": "rule",
            "कार्यविधि": "procedure",
            "आदेश": "order",
            "नीति": "policy",
            "सन्धि": "treaty",
            "सम्झौता": "agreement",
            "अधिनियम": "statute",
            "संहिता": "code",
            "मापदण्ड": "standard",
            "सूचना": "notice",
            "विज्ञप्ति": "communique",
            "अधिसूचना": "notification",
        }

        for i, line in enumerate(lines[:15]):
            matched_keyword = None
            for keyword in doc_type_keywords:
                if keyword in line:
                    matched_keyword = keyword
                    break

            if matched_keyword:
                metadata["title"] = line
                metadata["type"] = doc_type_map.get(matched_keyword, "act")

                # Check if the year is in the same line
                year_match = re.search(r"([०-९\d]{4})", line)
                if year_match:
                    metadata["bs_year"] = nepali_to_int(year_match.group(1))
                else:
                    # Look at the next few lines for a standalone year
                    # (Note: the cleaner may strip standalone number lines,
                    # so this may not find it — the date fallback below covers that)
                    for next_line in lines[i + 1 : i + 4]:
                        year_match = re.search(
                            r"^[^\d०-९]*([०-९\d]{4})[^\d०-९]*$", next_line
                        )
                        if year_match:
                            metadata["bs_year"] = nepali_to_int(year_match.group(1))
                            break
                break

    # --- Date extraction (runs unconditionally, regardless of which title
    # heuristic matched above — previously this was nested inside the
    # "Unknown Act" fallback only, so it silently never ran whenever the
    # primary title heuristic succeeded). Handles स्वीकृत/प्रकाशित/प्रमाणीकरण
    # मिति labels, and dates that appear on the line AFTER the label line
    # (common when OCR/layout splits label and value across lines). ---
    date_label_fields = [
        (r"स्वीक[ृत]+\s*मिति", "date_commenced"),
        (r"प्रमाणीकरण\s*मिति", "date_commenced"),
        (r"प्रकाशित\s*मिति", "date_published"),
    ]
    date_value_re = re.compile(r"([०-९\d]+\s*[।/]\s*[०-९\d]+\s*[।/]\s*[०-९\d]+)")

    for i, line in enumerate(lines[:20]):
        for label_re, field in date_label_fields:
            if metadata[field]:
                continue
            if re.search(label_re, line):
                m = date_value_re.search(line)
                if not m:
                    for next_line in lines[i + 1 : i + 3]:
                        m = date_value_re.search(next_line)
                        if m:
                            break
                if m:
                    metadata[field] = m.group(1).replace(" ", "")

    # If year still not found, extract from the date strings
    if metadata["bs_year"] is None:
        date_str = metadata["date_commenced"] or metadata["date_published"]
        if date_str:
            year_from_date = re.search(r"([०-९\d]{4})", date_str)
            if year_from_date:
                metadata["bs_year"] = nepali_to_int(year_from_date.group(1))

    # --- Amendment list extraction (merges wrapped continuation lines,
    # since act names often wrap across 2 lines with the date on the
    # second line) ---
    amendments_started = False
    current_entry_lines = []

    def flush_entry(entry_lines):
        if not entry_lines:
            return
        full_text = " ".join(entry_lines)
        date_match = date_value_re.search(full_text)
        date_val = date_match.group(1).replace(" ", "") if date_match else ""
        ref_name = re.sub(r"^[०-९\d]+\.\s*", "", full_text)
        if date_match:
            ref_name = full_text[: date_match.start()]
            ref_name = re.sub(r"^[०-९\d]+\.\s*", "", ref_name).strip()
        else:
            ref_name = ref_name.strip()
        metadata["amended_refs"].append({"ref": ref_name, "date": date_val})

    for line in lines:
        if "संशोधन गर्ने ऐन" in line:
            amendments_started = True
            continue

        if amendments_started:
            if re.match(r"^[०-९\d]+\.\s", line):
                flush_entry(current_entry_lines)
                current_entry_lines = [line]
            elif (
                line.startswith("परिच्छेद")
                or "प्रमाणीकरण" in line
                or re.match(r"^संवत्", line)
            ):
                break
            else:
                current_entry_lines.append(line)

    flush_entry(current_entry_lines)

    tier, src_type, req_cat = resolve_authority_metadata(
        title=metadata["title"],
        doc_type=metadata["type"],
    )
    metadata["authority_tier"] = tier
    metadata["source_type"] = src_type
    metadata["requirement_category"] = req_cat

    return metadata


def slugify(filename):
    # e.g. "comapy_act.pdf" -> "comapy_act"
    base = os.path.splitext(os.path.basename(filename))[0]
    return re.sub(r"[^a-zA-Z0-9]+", "_", base).strip("_").lower()


def _load_or_extract_metadata(
    cleaned_pages: list[tuple[int, str]],
    *,
    use_llm_metadata: bool = True,
    metadata_pages: int = 3,
    meta_cache_path: str | None = None,
    refresh_metadata: bool = False,
    llm_client=None,
) -> tuple[dict, str]:
    """Load cached Act metadata or extract it from front-matter pages."""
    front_matter = select_front_matter(cleaned_pages, max_pages=metadata_pages)
    if not use_llm_metadata:
        validated = ActMetadata.model_validate(extract_metadata_from_text(front_matter))
        return validated.model_dump(), "heuristic"

    if meta_cache_path and not refresh_metadata and os.path.exists(meta_cache_path):
        try:
            with open(meta_cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            return ActMetadata.model_validate(cached).model_dump(), "cache"
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            logging.getLogger(__name__).warning(
                "Ignoring invalid metadata cache %s (%s).", meta_cache_path, exc
            )

    metadata, used_llm = extract_metadata_with_llm(
        front_matter,
        llm_client=llm_client,
        fallback_fn=extract_metadata_from_text,
    )
    if used_llm and meta_cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(meta_cache_path)), exist_ok=True)
        with open(meta_cache_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    return metadata, ("llm" if used_llm else "heuristic-fallback")


def _process_pages_to_dataset(
    cleaned_pages: list[tuple[int, str]],
    act_slug: str,
    llm_repair: bool = False,
    use_llm_metadata: bool = True,
    metadata_pages: int = 3,
    meta_cache_path: str | None = None,
    refresh_metadata: bool = False,
    llm_client=None,
) -> tuple[dict, dict]:
    """Extract metadata, format Provisions, validate, and optionally run LLM boundary repair."""
    metadata, meta_source = _load_or_extract_metadata(
        cleaned_pages,
        use_llm_metadata=use_llm_metadata,
        metadata_pages=metadata_pages,
        meta_cache_path=meta_cache_path,
        refresh_metadata=refresh_metadata,
        llm_client=llm_client,
    )
    print(
        f"Extracted Metadata ({meta_source}). Title={metadata['title']!r}, "
        f"Year={metadata['bs_year']}, Amendments={len(metadata['amended_refs'])}."
    )

    combined_text = format_paged_text(cleaned_pages)
    formatter = RegexFormatter(metadata, act_slug)
    dataset = formatter.process_text(combined_text)
    report = validate_dataset(dataset)

    if llm_repair and not report["is_clean"] and report["missing_sections"]:
        from src.llm.llm_client import LLMClient

        print(f"  Running opt-in LLM boundary repair for {len(report['missing_sections'])} missing sections...")
        repaired_text = repair_flagged_text_windows(
            combined_text, report["missing_sections"], LLMClient()
        )
        formatter = RegexFormatter(metadata, act_slug)
        dataset = formatter.process_text(repaired_text)
        report = validate_dataset(dataset)

    return dataset, report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract Nepali legal PDFs to structured JSON.")
    parser.add_argument(
        "--force-ocr",
        action="store_true",
        help="Force 300 DPI Surya OCR on all pages (skip PyMuPDF/legacy text).",
    )
    parser.add_argument(
        "--from-text",
        action="store_true",
        help="Read raw OCR .txt files from extracted_texts/ instead of running PDF/OCR extraction.",
    )
    parser.add_argument(
        "--llm-repair",
        action="store_true",
        help="Run opt-in LLM boundary repair on flagged missing-section windows.",
    )
    parser.add_argument(
        "--metadata-pages",
        type=int,
        default=3,
        help="Max number of front-matter pages sent for metadata extraction (default: 3).",
    )
    parser.add_argument(
        "--no-llm-metadata",
        action="store_true",
        help="Skip LLM metadata extraction and use offline regex heuristics only.",
    )
    parser.add_argument(
        "--refresh-metadata",
        action="store_true",
        help="Ignore cached *.meta.json and re-extract Act metadata from front-matter pages.",
    )
    parser.add_argument(
        "--reextract",
        action="store_true",
        help="Overwrite existing extracted .txt and _dataset.json outputs (implied by --force-ocr).",
    )
    parser.add_argument(
        "--act",
        nargs="+",
        default=None,
        help="Only process the specified Act slug(s) or filename(s) (e.g. --act company_act_2063).",
    )
    args = parser.parse_args(argv)
    reextract = args.reextract or args.force_ocr

    settings = get_settings()
    input_dir = os.path.join(settings.BASE_DIR, "input_pdfs")
    texts_dir = settings.EXTRACTED_TEXTS_DIR
    output_dir = settings.EXTRACTED_JSONS_DIR

    os.makedirs(texts_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    cleaner = TextCleaner()

    if args.from_text:
        text_files = sorted(glob.glob(os.path.join(texts_dir, "*.txt")))
        if not text_files:
            print(f"No .txt files found in {texts_dir}")
            return
        sources = [(os.path.splitext(os.path.basename(p))[0], p, True) for p in text_files]
    else:
        pdf_files = sorted(glob.glob(os.path.join(input_dir, "*.pdf")))
        if not pdf_files:
            print(f"No PDFs found in {input_dir}")
            return
        sources = [(slugify(p), p, False) for p in pdf_files]

    if args.act:
        target_slugs = {slugify(a) for a in args.act}
        sources = [s for s in sources if s[0].lower() in target_slugs]
        if not sources:
            print(f"No matching Acts found for --act {args.act}")
            return

    for act_slug, source_path, from_text in sources:
        raw_text_path = os.path.join(texts_dir, f"{act_slug}.txt")
        output_filename = f"{act_slug}_dataset.json"
        output_path = os.path.join(output_dir, output_filename)

        if os.path.exists(output_path) and not reextract:
            print(f"\nSkipping {act_slug}: {output_path} already exists (use --reextract to overwrite).")
            continue

        print(f"\nProcessing {source_path}...")

        if from_text:
            with open(source_path, "r", encoding="utf-8") as f:
                raw_pages = parse_paged_text(f.read())
            is_fresh_ocr = False
        elif os.path.exists(raw_text_path) and not reextract:
            print(f"  Reusing existing text {raw_text_path} (use --reextract or --force-ocr to re-run OCR).")
            with open(raw_text_path, "r", encoding="utf-8") as f:
                raw_pages = parse_paged_text(f.read())
            is_fresh_ocr = False
        else:
            raw_pages = []
            with PdfExtractor(source_path, force_ocr=args.force_ocr) as extractor:
                for page_num, raw_text in extractor.extract_all_pages():
                    print(f"  [Extract] Page {page_num}/{len(extractor.doc)}...")
                    raw_pages.append((page_num, raw_text))
                print(
                    f"  Done: {extractor._stats['total']} pages "
                    f"(unicode={extractor._stats['unicode']}, legacy={extractor._stats['legacy']}, ocr={extractor._stats['ocr']})."
                )
            with open(raw_text_path, "w", encoding="utf-8") as f:
                f.write(format_paged_text(raw_pages))
            print(f"  Saved raw OCR text to {raw_text_path}")
            is_fresh_ocr = True

        cleaned_pages = [(page_num, cleaner.clean(raw)) for page_num, raw in raw_pages]

        meta_cache_path = os.path.join(texts_dir, f"{act_slug}.meta.json")
        print("  Formatting text into JSON structure...")
        dataset, report = _process_pages_to_dataset(
            cleaned_pages,
            act_slug,
            llm_repair=args.llm_repair,
            use_llm_metadata=not args.no_llm_metadata,
            metadata_pages=args.metadata_pages,
            meta_cache_path=meta_cache_path,
            refresh_metadata=(args.refresh_metadata or is_fresh_ocr),
        )

        print(f"  Writing output to {output_path}...")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)

        print(
            f"Successfully processed {act_slug}: {len(dataset['chunks'])} provisions generated."
        )
        print(f"  {format_validation_summary(report)}")


if __name__ == "__main__":
    main()
