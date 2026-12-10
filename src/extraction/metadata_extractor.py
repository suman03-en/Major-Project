"""
LLM Front-Matter Metadata Extractor
===================================
Extracts structured Act metadata from the first few pages of cleaned text
using an LLM, with Pydantic validation and regex-heuristic fallback.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from src.llm.base import BaseLLMClient
from src.utils import nepali_to_int

logger = logging.getLogger(__name__)

_SECTION_ONE_RE = re.compile(
    r"^\s*(?:दफा\s*[१1](?![०-९\d])|[१1]\s*\.\s*संक्षिप्त\s*नाम)",
    re.MULTILINE,
)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_FIELD_DEFAULTS: dict[str, str] = {
    "title": "Unknown Act",
    "status": "active",
    "type": "act",
    "lang": "ne",
}

AUTHORITY_TIERS: dict[int, str] = {
    1: "constitution",
    2: "act",
    3: "regulation",
    4: "rule",
    5: "directive",
    6: "notice",
    7: "secondary",
}

REQUIREMENT_CATEGORIES: dict[int, str] = {
    1: "Statutory",
    2: "Statutory",
    3: "Regulatory",
    4: "Regulatory",
    5: "Administrative",
    6: "Administrative",
    7: "Practical recommendation",
}

_DOC_TYPE_TO_TIER: dict[str, int] = {
    "constitution": 1,
    "act": 2,
    "statute": 2,
    "code": 2,
    "regulation": 3,
    "bylaw": 3,
    "rule": 4,
    "directive": 5,
    "procedure": 5,
    "order": 5,
    "policy": 5,
    "standard": 5,
    "notice": 6,
    "notification": 6,
    "communique": 6,
    "secondary": 7,
}

_TITLE_TIER_PATTERN = re.compile(
    r"(?P<t1>संविधान|\bconstitution\b)"
    r"|(?P<t3>नियमावली|विनियमावली|\bregulations?\b)"
    r"|(?P<t4>नियम|\brules?\b)"
    r"|(?P<t5>निर्देशिका|कार्यविधि|मापदण्ड|\bdirectives?\b|\bprocedures?\b)"
    r"|(?P<t6>सूचना|अधिसूचना|विज्ञप्ति|\bnotices?\b)"
    r"|(?P<t2>ऐन|अधिनियम|संहिता|\bacts?\b|\bstatutes?\b|\bcodes?\b)"
    r"|(?P<t7>मार्गदर्शन|\bsecondary\b)",
    re.IGNORECASE,
)


def resolve_authority_metadata(
    title: str | None = None,
    doc_type: str | None = None,
    authority_tier: int | None = None,
) -> tuple[int, str, str]:
    """Resolve canonical ``(authority_tier, source_type, requirement_category)``."""
    if isinstance(authority_tier, int) and not isinstance(authority_tier, bool) and authority_tier in AUTHORITY_TIERS:
        tier = authority_tier
        return tier, AUTHORITY_TIERS[tier], REQUIREMENT_CATEGORIES[tier]

    clean_title = (title or "").strip()
    if clean_title and clean_title != "Unknown Act":
        head_title = re.split(r"\b(?:under|pursuant\s+to)\b", clean_title, maxsplit=1, flags=re.IGNORECASE)[0]
        matches = list(_TITLE_TIER_PATTERN.finditer(head_title))
        if matches:
            last_group = matches[-1].lastgroup or "t2"
            tier = int(last_group[1:])
            return tier, AUTHORITY_TIERS[tier], REQUIREMENT_CATEGORIES[tier]

    clean_type = (doc_type or "").strip().lower()
    tier = _DOC_TYPE_TO_TIER.get(clean_type, 2)
    return tier, AUTHORITY_TIERS[tier], REQUIREMENT_CATEGORIES[tier]

_METADATA_SYSTEM_PROMPT = """You are a Nepali legal metadata extractor.
Given ONLY the front-matter pages of a Nepali statutory Act or Regulation, extract the exact metadata into a single JSON object matching this schema:
{
  "title": string (official Nepali title, e.g. "कम्पनी ऐन, २०६३", or "Unknown Act" if absent),
  "number": string (Act/Regulation number if stated, e.g. "१८", else ""),
  "bs_year": integer or null (4-digit Bikram Sambat year, e.g. 2063),
  "date_published": string or null (publication/authentication date as written, e.g. "२०६३।०७।२४"),
  "date_commenced": string or null (commencement date if stated, else null),
  "effective_date": string or null (effective date if stated, else null),
  "status": string ("active" unless explicitly repealed/inactive),
  "type": string ("act", "regulation", "order", "constitution", or "procedure"),
  "source": string (publisher/gazette source if stated, e.g. "नेपाल राजपत्र", else ""),
  "lang": string ("ne" for Nepali, "en" for English),
  "amended_refs": array of {"ref": string, "date": string or null}
}
Return ONLY valid JSON with no markdown or extra commentary. Do not invent values not present in the text."""


class AmendedRef(BaseModel):
    """A single amending Act reference listed in the front matter."""

    ref: str
    date: str | None = None


class ActMetadata(BaseModel):
    """Validated metadata schema for an extracted Act or Regulation."""

    title: str = "Unknown Act"
    number: str = ""
    bs_year: int | None = None
    date_published: str | None = None
    date_commenced: str | None = None
    effective_date: str | None = None
    status: str = "active"
    type: str = "act"
    source: str = ""
    lang: str = "ne"
    authority_tier: int | None = None
    source_type: str = ""
    requirement_category: str = ""
    amended_refs: list[AmendedRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _populate_authority_metadata(self) -> ActMetadata:
        tier, src_type, req_cat = resolve_authority_metadata(
            title=self.title,
            doc_type=self.type,
            authority_tier=self.authority_tier,
        )
        self.authority_tier = tier
        self.source_type = src_type
        self.requirement_category = req_cat
        return self

    @field_validator("bs_year", mode="before")
    @classmethod
    def _coerce_bs_year(cls, value: Any) -> int | None:
        if value is None or value == "" or isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value if 1000 <= value <= 9999 else None
        if isinstance(value, str):
            digits = re.search(r"([०-९\d]{4})", value.strip())
            if digits:
                return nepali_to_int(digits.group(1))
        return None

    @field_validator("title", "status", "type", "lang", mode="before")
    @classmethod
    def _default_non_empty_str(cls, value: Any, info: ValidationInfo) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip()
        return _FIELD_DEFAULTS[info.field_name]

    @field_validator("number", "source", mode="before")
    @classmethod
    def _coerce_optional_str(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()


def select_front_matter(
    cleaned_pages: list[tuple[int, str]],
    max_pages: int = 3,
) -> str:
    """Return front-matter text from up to *max_pages* pages, stopping before Section 1."""
    if max_pages <= 0 or not cleaned_pages:
        return ""

    selected: list[str] = []
    for _, text in cleaned_pages[:max_pages]:
        match = _SECTION_ONE_RE.search(text)
        if match:
            prefix = text[: match.start()].strip()
            if prefix:
                selected.append(prefix)
            break
        stripped = text.strip()
        if stripped:
            selected.append(stripped)

    return "\n\n".join(selected)


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    return cleaned


def _run_fallback(
    front_matter_text: str,
    fallback_fn: Callable[[str], dict[str, Any]] | None,
) -> dict[str, Any]:
    raw = fallback_fn(front_matter_text) if fallback_fn else {}
    return ActMetadata.model_validate(raw).model_dump()


def extract_metadata_with_llm(
    front_matter_text: str,
    llm_client: BaseLLMClient | None = None,
    fallback_fn: Callable[[str], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Extract and validate ``ActMetadata`` from *front_matter_text* via LLM.

    Returns ``(metadata_dict, used_llm)``. If the LLM client is unconfigured or
    returns an error/invalid JSON, falls back to *fallback_fn* (if provided) or
    an empty ``ActMetadata`` dict with ``used_llm=False``.
    """
    if not front_matter_text.strip():
        return _run_fallback(front_matter_text, fallback_fn), False

    client = llm_client
    if client is None:
        try:
            from src.llm import create_llm_client

            client = create_llm_client()
        except (ValueError, TypeError, ImportError, RuntimeError) as exc:
            logger.warning("LLM client unavailable for metadata extraction (%s); using fallback.", exc)
            return _run_fallback(front_matter_text, fallback_fn), False

    try:
        raw = client.generate(
            _METADATA_SYSTEM_PROMPT,
            front_matter_text,
            temperature=0.0,
        )
        if not raw or raw.lstrip().startswith("[Error:"):
            raise ValueError(raw or "Empty LLM response")
        parsed = json.loads(_strip_json_fences(raw))
        validated = ActMetadata.model_validate(parsed)
        return validated.model_dump(), True
    except (ValueError, json.JSONDecodeError, ValidationError, OSError, RuntimeError) as exc:
        logger.warning("LLM metadata extraction failed (%s); falling back to heuristic.", exc)
        return _run_fallback(front_matter_text, fallback_fn), False
