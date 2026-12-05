"""
Post-extraction structure validator and optional LLM boundary repair.

Validates structured Provision datasets produced by RegexFormatter and flags
structural anomalies (duplicate IDs, missing sequential sections, chunks with
chapter but no section, and tiny stub provisions).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

TINY_PROVISION_THRESHOLD = 20


def validate_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    """
    Validate a formatted Act dataset and return a structured report.

    Returns a dict with counts and lists of anomalies:
    - ``total_chunks``: int
    - ``duplicate_ids``: list[str]
    - ``disambiguated_ids``: list[str]
    - ``missing_sections``: list[int]
    - ``ch_without_sec``: list[str]
    - ``tiny_chunks``: list[tuple[str, int, str]]
    - ``is_clean``: bool
    """
    chunks = dataset.get("chunks", [])
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    disambiguated_ids: list[str] = []
    ch_without_sec: list[str] = []
    tiny_chunks: list[tuple[str, int, str]] = []
    secs: set[int] = set()

    for chunk in chunks:
        cid = chunk.get("id", "")
        if cid in seen_ids:
            duplicate_ids.append(cid)
        seen_ids.add(cid)

        if "-dup" in cid:
            disambiguated_ids.append(cid)

        ctype = chunk.get("type", "")
        if ctype == "section_summary" or ctype.startswith("anusuchi"):
            continue

        hierarchy = chunk.get("hierarchy", {})
        sec = hierarchy.get("sec")
        ch = hierarchy.get("ch")

        if sec is not None:
            secs.add(int(sec))
        elif ch is not None:
            ch_without_sec.append(cid)

        text = (chunk.get("text") or "").strip()
        if ctype != "preamble" and len(text) < TINY_PROVISION_THRESHOLD:
            tiny_chunks.append((cid, len(text), text))

    missing_sections: list[int] = []
    if secs:
        max_sec = max(secs)
        missing_sections = [n for n in range(1, max_sec + 1) if n not in secs]

    is_clean = (
        not duplicate_ids
        and not disambiguated_ids
        and not missing_sections
        and not ch_without_sec
        and not tiny_chunks
    )

    return {
        "total_chunks": len(chunks),
        "duplicate_ids": duplicate_ids,
        "disambiguated_ids": disambiguated_ids,
        "missing_sections": missing_sections,
        "ch_without_sec": ch_without_sec,
        "tiny_chunks": tiny_chunks,
        "is_clean": is_clean,
    }


def format_validation_summary(report: dict[str, Any]) -> str:
    """Return a concise human-readable summary of a validation report."""
    if report["is_clean"]:
        return f"Validation OK: {report['total_chunks']} provisions, 0 structural anomalies."

    parts = [f"Validation found anomalies across {report['total_chunks']} provisions:"]
    if report["duplicate_ids"]:
        parts.append(f"  - duplicate IDs: {len(report['duplicate_ids'])}")
    if report["disambiguated_ids"]:
        parts.append(f"  - collision-disambiguated IDs: {len(report['disambiguated_ids'])}")
    if report["missing_sections"]:
        sample = report["missing_sections"][:15]
        parts.append(f"  - missing sections ({len(report['missing_sections'])}): {sample}")
    if report["ch_without_sec"]:
        parts.append(f"  - chapter without section: {len(report['ch_without_sec'])}")
    if report["tiny_chunks"]:
        parts.append(f"  - tiny provisions (<{TINY_PROVISION_THRESHOLD} chars): {len(report['tiny_chunks'])}")
    return "\n".join(parts)


def repair_flagged_text_windows(
    cleaned_text: str,
    missing_sections: list[int],
    llm_client: Any,
) -> str:
    """
    Opt-in LLM boundary repair for missing section headers.

    Sends only small windows around candidate heading locations to the LLM
    to identify where a missing section header starts without rewriting any
    statutory text. Returns the text with repaired newline/section markers.
    """
    if not missing_sections or llm_client is None:
        return cleaned_text

    lines = cleaned_text.splitlines()
    repaired_lines = list(lines)

    for sec_num in missing_sections[:20]:
        # Look for lines that end with a colon or contain a colon after '।'
        # near neighboring sections as candidate windows.
        candidate_indices = [
            idx
            for idx, line in enumerate(repaired_lines)
            if ":" in line or "ः" in line
        ]
        if not candidate_indices:
            break

        # Narrow to lines near (sec_num - 1) or (sec_num + 1) if visible
        window_start = 0
        window_end = min(len(repaired_lines), 40)
        for idx, line in enumerate(repaired_lines):
            if re.search(rf"(?<!\d){sec_num}\.", line):
                window_start = max(0, idx - 3)
                window_end = min(len(repaired_lines), idx + 4)
                break

        window_text = "\n".join(
            f"{i}: {repaired_lines[i]}" for i in range(window_start, window_end)
        )
        prompt = (
            f"You are inspecting Nepali statutory text where section {sec_num} "
            f"failed regex boundary detection.\n"
            f"Return ONLY valid JSON: "
            f'{{"line_index": <int or null>, "heading_prefix": "<exact substring before colon or null>"}}.\n'
            f"Do NOT rewrite any legal text.\n\n"
            f"{window_text}"
        )
        try:
            raw_resp = llm_client.generate(prompt)
            match = re.search(r"\{.*\}", raw_resp, re.DOTALL)
            if not match:
                continue
            payload = json.loads(match.group(0))
            line_idx = payload.get("line_index")
            heading = payload.get("heading_prefix")
            if (
                isinstance(line_idx, int)
                and 0 <= line_idx < len(repaired_lines)
                and isinstance(heading, str)
                and heading.strip()
                and heading.strip() in repaired_lines[line_idx]
            ):
                target = repaired_lines[line_idx]
                h = heading.strip()
                repaired_lines[line_idx] = target.replace(h, f"\n{sec_num}. {h}", 1)
                logger.info("LLM boundary repair inserted marker for section %d at line %d.", sec_num, line_idx)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            logger.debug("LLM boundary repair skipped for section %d: %s", sec_num, exc)

    return "\n".join(repaired_lines)
