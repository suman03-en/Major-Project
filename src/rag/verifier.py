"""
Deterministic Citation, Grounding, and Temporal Verification Layer
================================================================
Zero-LLM post-generation verifier that checks:
1. Temporal status of retrieved Provisions (flags any ``status != "active"``).
2. Retrieval grounding (every legal claim must have supporting retrieved text).
3. Citation validation (cited Sections and Acts exist in retrieved context).
4. Subsection validation (cited subsections exist, not just the Section number).
5. Unsupported claim detection (explicitly marks claims that cannot be verified).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.utils import nepali_to_int

_SECTION_PATTERN = re.compile(
    r"(?:दफा\s*([०-९\d]+)|(?:Sections?|Sec\.?)\s+([०-९\d]+))",
    re.IGNORECASE,
)

_SECTION_LIST_PATTERN = re.compile(
    r"(?:(?:दफा|(?:Sections?|Sec\.?))\s*[०-९\d]+(?:\s*\(\s*[०-९\d]+\s*\))?"
    r"(?:\s*(?:,\s*(?:and|or|र|तथा|वा)?\s*|\s+(?:र|तथा|वा|and|or)\s+|&\s*)[०-९\d]+(?:\s*\(\s*[०-९\d]+\s*\))?)*)",
    re.IGNORECASE,
)

_SUBSECTION_PATTERN = re.compile(
    r"(?:दफा\s*([०-९\d]+)\s*(?:,?\s*(?:को\s*)?उपदफा\s*)?(?:\(\s*([०-९\d]+)\s*\)|([०-९\d]+))"
    r"|(?:Sections?|Sec\.?)\s+([०-९\d]+)\s*(?:,?\s*sub-?sections?\s*)?(?:\(\s*([०-९\d]+)\s*\)|(?<=sub-section\s)([०-९\d]+)|(?<=subsection\s)([०-९\d]+)))",
    re.IGNORECASE,
)

_SUBSECTION_GROUP_PATTERN = re.compile(
    r"(?:(?:दफा|(?:Sections?|Sec\.?))\s*([०-९\d]+)\s*"
    r"(?:(?:,?\s*(?:को\s*)?(?:उपदफा|sub-?sections?)\s*)?"
    r"\(\s*[०-९\d]+\s*\)(?:\s*(?:,\s*(?:and|or|र|तथा|वा)?\s*|\s+(?:र|तथा|वा|and|or)\s+|&\s*)\(\s*[०-९\d]+\s*\))*"
    r"|,?\s*(?:को\s*)?(?:उपदफा|sub-?sections?)\s+[०-९\d]+(?:\s*(?:,|र|तथा|वा|and|or)\s*[०-९\d]+)*))",
    re.IGNORECASE,
)

_SUBSECTION_OF_SECTION_PATTERN = re.compile(
    r"sub-?sections?\s+((?:\(\s*[०-९\d]+\s*\)|[०-९\d]+)"
    r"(?:\s*(?:,\s*(?:and|or)?\s*|\s+(?:and|or)\s+|&\s*)(?:\(\s*[०-९\d]+\s*\)|[०-९\d]+))*)"
    r"\s+of\s+(?:the\s+)?(?:Sections?|Sec\.?)\s+([०-९\d]+)",
    re.IGNORECASE,
)

_SUBSECTION_LINE_MARKER_PATTERN = re.compile(r"(?:^|\n)\s*\(\s*([०-९\d]+)\s*\)")

_NEPALI_ACT_PATTERN = re.compile(
    r"([\u0900-\u097F]+(?:\s+[\u0900-\u097F]+){0,3}\s+(?:ऐन|नियमावली)(?:,?\s*[०-९\d]{4})?)"
)

_ENGLISH_ACT_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z&'-]*(?:\s+[A-Z][A-Za-z&'-]*){0,4}\s+(?:(?:Act|Regulations?)(?:,?\s*\d{4})?|Rules,?\s*\d{4}))\b"
)

_ACT_SECTION_PAIR_NEPALI = re.compile(
    r"([\u0900-\u097F]+(?:\s+[\u0900-\u097F]+){0,3}\s+(?:ऐन|नियमावली)(?:,?\s*[०-९\d]{4})?)"
    r"\s*(?:,\s*|\s+को\s+|\s+अनुसार\s+|\s*बमोजिम\s+)"
    r"दफा\s*([०-९\d]+)"
)

_ACT_SECTION_PAIR_ENGLISH = re.compile(
    r"(?:Sections?|Sec\.?)\s+([०-९\d]+)\s+of\s+(?:the\s+)?"
    r"([A-Z][A-Za-z&'-]*(?:\s+[A-Z][A-Za-z&'-]*){0,4}\s+(?:(?:Act|Regulations?)(?:,?\s*\d{4})?|Rules,?\s*\d{4}))",
    re.IGNORECASE,
)

_NEPALI_GENERIC_PREFIXES = frozenset({
    "यस", "उक्त", "सो", "यस्तो", "कुनै", "अन्य", "सम्बन्धित",
    "प्रचलित", "नयाँ", "पुरानो", "तत्सम्बन्धी", "नेपाली",
})

_NEPALI_STOPWORDS = frozenset({
    "र", "वा", "तथा", "एवं", "अनुसार", "बमोजिम", "मा", "को", "का", "की", "लाई", "बाट",
})

_ACT_TOKEN_MAP: dict[str, str] = {
    "कम्पनी": "company",
    "companies": "company",
    "औद्योगिक": "industrial",
    "व्यवसाय": "enterprise",
    "enterprises": "enterprise",
    "श्रम": "labor",
    "labour": "labor",
    "आयकर": "income_tax",
    "कर": "tax",
    "विदेशी": "foreign",
    "लगानी": "investment",
    "साझेदारी": "partnership",
    "प्राइभेट": "private",
    "फर्म": "firm",
    "ऐन": "act",
    "नियमावली": "regulation",
    "regulations": "regulation",
    "rules": "regulation",
}

_CROSS_LINGUAL_TERM_MAP: dict[str, str] = {
    **_ACT_TOKEN_MAP,
    "संस्थापना": "incorporate",
    "स्थापना": "incorporate",
    "incorporated": "incorporate",
    "incorporation": "incorporate",
    "दर्ता": "register",
    "register": "register",
    "registration": "register",
    "निजी": "private",
    "शेयर": "share",
    "share": "share",
    "shares": "share",
    "शेयरधनी": "shareholder",
    "shareholder": "shareholder",
    "shareholders": "shareholder",
    "सञ्चालक": "director",
    "director": "director",
    "directors": "director",
    "पूँजी": "capital",
    "पूंजी": "capital",
    "capital": "capital",
    "प्रमाणपत्र": "certificate",
    "certificate": "certificate",
    "निवेदन": "application",
    "application": "application",
    "apply": "application",
    "दस्तुर": "fee",
    "शुल्क": "fee",
    "fee": "fee",
    "fees": "fee",
    "जरिवाना": "fine",
    "fine": "fine",
    "penalty": "fine",
    "हस्तान्तरण": "transfer",
    "transfer": "transfer",
    "मुनाफा": "profit",
    "profit": "profit",
    "कार्यालय": "office",
    "office": "office",
}

_CLAIM_KEYWORDS = (
    "पर्नेछ", "पर्छ", "सक्नेछ", "हुनेछ", "हुँदैन", "पाउने छैन", "पाइनेछ",
    "गर्नुपर्ने", "बुझाउनु", "दर्ता", "जरिवाना", "दस्तुर", "शुल्क", "लाग्नेछ",
    "म्याद", "शेयरधनी", "सञ्चालक", "संस्थापना", "प्रमाणपत्र", "निवेदन",
    "नवीकरण", "खारेज",
    "must", "shall", "required", "prohibited", "cannot", "may not", "exempt",
    "entitled", "eligible", "liable", "penalty", "fine", "fee", "shareholder",
    "director", "capital", "incorporat", "register",
)

_LEGAL_QUANTITY_PATTERN = re.compile(
    r"(?:(?:रु\.?|npr|rs\.?)\s*[\d०-९,]+|[\d०-९,]+\s*(?:दिन|दिनभित्र|महिना|वर्ष|जना|प्रतिशत|%|days?|months?|years?|members?|shareholders?))",
    re.IGNORECASE,
)

_ABBREVIATION_DOT_PATTERN = re.compile(
    r"(?:रु|\b(?:Sec|Rs|No|Dr|Mr|Mrs|Ms|Pvt|Ltd|Inc|Co|vs|e\.g|i\.e))\.",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?:(?<=।)|(?<=[.!?])(?=\s|$)|\n+)")
_LIST_PREFIX_PATTERN = re.compile(r"^\s*(?:#{1,6}\s+|[-*•]\s+|\d+[.)]\s+|[०-९]+[.)]\s+)")

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


@dataclass(frozen=True)
class _ActRef:
    tokens: frozenset[str]
    year: str | None


@dataclass(frozen=True)
class _GroundingContext:
    sections: frozenset[int]
    subsections: frozenset[tuple[int, int]]
    acts: tuple[_ActRef, ...]
    act_sections: tuple[tuple[_ActRef, frozenset[int]], ...]
    corpus_text: str
    corpus_tokens: frozenset[str]
    corpus_numbers: frozenset[str]


def _normalize_act_tokens(raw: str) -> tuple[set[str], str | None]:
    """Return ``(canonical_tokens, year)`` for an Act title or ``act_source`` slug."""
    ascii_text = raw.translate(_DEVANAGARI_DIGITS).lower()
    year_match = re.search(r"\b(\d{4})\b", ascii_text)
    year = year_match.group(1) if year_match else None

    tokens: set[str] = set()
    for tok in re.split(r"[\s,._/-]+", ascii_text):
        if not tok or tok == year:
            continue
        mapped = _ACT_TOKEN_MAP.get(tok, tok)
        if mapped not in {"act", "regulation", "of", "the", "and"}:
            tokens.add(mapped)
    return tokens, year


def _clean_nepali_act_phrase(phrase: str) -> str | None:
    """Strip stopwords and reject generic/un-dated Nepali Act or Niyamawali phrases."""
    words = phrase.strip().split()
    while len(words) > 2 and words[0] in _NEPALI_STOPWORDS:
        words.pop(0)
    if len(words) < 2 or words[0] in _NEPALI_GENERIC_PREFIXES:
        return None
    if words[-1] == "नियमावली" and not re.search(r"[०-९\d]{4}", phrase):
        return None
    return " ".join(words)


def _act_matches(
    cited_tokens: set[str],
    cited_year: str | None,
    target: _ActRef | tuple[set[str] | frozenset[str], str | None],
) -> bool:
    """Return True if a normalized cited Act matches a retrieved ``_ActRef``."""
    if not cited_tokens:
        return False
    if isinstance(target, _ActRef):
        t_tokens, t_year = target.tokens, target.year
    else:
        t_tokens, t_year = target
    if cited_year and t_year and cited_year != t_year:
        return False
    overlap = cited_tokens & t_tokens
    return cited_tokens <= t_tokens or (len(cited_tokens) >= 2 and len(overlap) >= 2)


def _to_int_section(val: Any) -> int | None:
    """Convert a section number (int, ASCII str, or Devanagari str) to int."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str):
        return nepali_to_int(val.strip())
    return None


@dataclass
class VerificationResult:
    """Output of :meth:`VerificationLayer.verify`."""

    answer: str
    is_valid: bool = True
    cited_sections: list[int] = field(default_factory=list)
    cited_acts: list[str] = field(default_factory=list)
    ungrounded_citations: list[str] = field(default_factory=list)
    ungrounded_claims: list[str] = field(default_factory=list)
    inactive_provisions: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class VerificationLayer:
    """Deterministic post-generation verifier (zero LLM calls)."""

    def check_temporal(
        self, chunks: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Return metadata for any retrieved Provision whose ``status`` is not ``"active"``."""
        inactive: list[dict[str, Any]] = []
        for provision in chunks:
            raw_status = provision.get("status")
            if raw_status is None or str(raw_status).strip() == "":
                continue
            status = str(raw_status).strip().lower()
            if status != "active":
                hierarchy = provision.get("hierarchy") or {}
                inactive.append(
                    {
                        "chunk_id": provision.get("chunk_id", ""),
                        "act_source": provision.get("act_source", ""),
                        "sec": hierarchy.get("sec"),
                        "status": status,
                    }
                )
        return inactive

    @staticmethod
    def filter_active_provisions(
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return only Provisions that are active or have no explicit ``status``."""
        active: list[dict[str, Any]] = []
        for provision in chunks:
            raw_status = provision.get("status")
            if raw_status is None or str(raw_status).strip().lower() in ("", "active"):
                active.append(provision)
        return active

    @staticmethod
    def _extract_provision_sections(provision: dict[str, Any]) -> set[int]:
        """Collect Section numbers from a Provision's hierarchy and verbatim cross-references."""
        sections: set[int] = set()
        sec = _to_int_section((provision.get("hierarchy") or {}).get("sec"))
        if sec is not None:
            sections.add(sec)
        body = provision.get("text")
        if isinstance(body, str) and body:
            for match in _SECTION_PATTERN.finditer(body):
                ref_sec = nepali_to_int(match.group(1) or match.group(2))
                if ref_sec is not None:
                    sections.add(ref_sec)
        return sections

    @classmethod
    def _collect_grounded_sections(
        cls,
        provisions: list[dict[str, Any]],
        procedures: list[dict[str, Any]],
    ) -> set[int]:
        """Collect all section numbers present in retrieved Provisions and Procedures."""
        sections: set[int] = set()
        for provision in provisions:
            sections.update(cls._extract_provision_sections(provision))

        for proc in procedures:
            for key in ("section", "sec"):
                sec = _to_int_section(proc.get(key))
                if sec is not None:
                    sections.add(sec)
            for raw_sec in proc.get("sections") or []:
                sec = _to_int_section(raw_sec)
                if sec is not None:
                    sections.add(sec)
            for step in proc.get("steps") or []:
                if not isinstance(step, dict):
                    continue
                for key in ("section", "sec"):
                    sec = _to_int_section(step.get(key))
                    if sec is not None:
                        sections.add(sec)
        return sections

    @staticmethod
    def _extract_cited_sections(answer: str) -> list[tuple[int, str]]:
        """Extract ``(section_int, raw_citation)`` pairs from *answer* in order."""
        seen: set[int] = set()
        cited: list[tuple[int, str]] = []
        for group_match in _SECTION_LIST_PATTERN.finditer(answer):
            phrase = group_match.group(0)
            is_nepali = "दफा" in phrase
            cleaned_phrase = re.sub(r"\(\s*[०-९\d]+\s*\)", " ", phrase)
            for num_match in re.finditer(r"[०-९\d]+", cleaned_phrase):
                raw_num = num_match.group(0)
                sec_num = nepali_to_int(raw_num)
                if sec_num is not None and sec_num not in seen:
                    seen.add(sec_num)
                    label = f"दफा {raw_num}" if is_nepali else f"Section {raw_num}"
                    cited.append((sec_num, label))
        return cited

    @staticmethod
    def _collect_grounded_acts(
        provisions: list[dict[str, Any]],
        procedures: list[dict[str, Any]],
    ) -> list[_ActRef]:
        """Collect normalized ``_ActRef`` entries for all retrieved Acts."""
        candidates: list[str] = []
        for provision in provisions:
            for key in ("act_source", "act_name", "act_title"):
                val = provision.get(key)
                if isinstance(val, str) and val.strip():
                    candidates.append(val.strip())
            h_act = (provision.get("hierarchy") or {}).get("act_name")
            if isinstance(h_act, str) and h_act.strip():
                candidates.append(h_act.strip())
            body = provision.get("text")
            if isinstance(body, str) and body:
                for pattern in (_NEPALI_ACT_PATTERN, _ENGLISH_ACT_PATTERN):
                    for match in pattern.finditer(body):
                        candidates.append(match.group(1).strip())

        for proc in procedures:
            for key in ("act_source", "act_name", "process_name"):
                val = proc.get(key)
                if isinstance(val, str) and val.strip():
                    candidates.append(val.strip())

        acts: list[_ActRef] = []
        for cand in candidates:
            tokens, year = _normalize_act_tokens(cand)
            if tokens:
                acts.append(_ActRef(frozenset(tokens), year))
        return acts

    @staticmethod
    def _extract_cited_acts(answer: str) -> list[str]:
        """Extract named Act / Regulation citations from *answer* in order."""
        seen: set[str] = set()
        cited: list[str] = []

        for match in _NEPALI_ACT_PATTERN.finditer(answer):
            cleaned = _clean_nepali_act_phrase(match.group(1))
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                cited.append(cleaned)

        for match in _ENGLISH_ACT_PATTERN.finditer(answer):
            cleaned = match.group(1).strip()
            if cleaned not in seen:
                seen.add(cleaned)
                cited.append(cleaned)

        return cited

    @classmethod
    def _collect_act_section_map(
        cls,
        provisions: list[dict[str, Any]],
    ) -> list[tuple[_ActRef, frozenset[int]]]:
        """Collect ``(_ActRef, grounded_sections)`` pairs per retrieved Provision."""
        act_entries: list[tuple[_ActRef, frozenset[int]]] = []
        for provision in provisions:
            secs = frozenset(cls._extract_provision_sections(provision))
            if not secs:
                continue
            for key in ("act_source", "act_name", "act_title"):
                val = provision.get(key)
                if isinstance(val, str) and val.strip():
                    tokens, year = _normalize_act_tokens(val.strip())
                    if tokens:
                        act_entries.append((_ActRef(frozenset(tokens), year), secs))
        return act_entries

    @staticmethod
    def _extract_act_section_pairs(answer: str) -> list[tuple[str, int, str]]:
        """Extract explicit ``(act_phrase, section_int, raw_phrase)`` citations."""
        pairs: list[tuple[str, int, str]] = []
        for m in _ACT_SECTION_PAIR_NEPALI.finditer(answer):
            act_phrase = _clean_nepali_act_phrase(m.group(1))
            sec_num = nepali_to_int(m.group(2))
            if act_phrase and sec_num is not None:
                pairs.append((act_phrase, sec_num, m.group(0).strip()))
        for m in _ACT_SECTION_PAIR_ENGLISH.finditer(answer):
            sec_num = nepali_to_int(m.group(1))
            act_phrase = m.group(2).strip()
            if sec_num is not None:
                pairs.append((act_phrase, sec_num, m.group(0).strip()))
        return pairs

    @staticmethod
    def _is_act_section_pair_grounded(
        act_phrase: str,
        sec_num: int,
        act_section_map: tuple[tuple[_ActRef, frozenset[int]], ...],
    ) -> bool:
        """Return True if *sec_num* exists in retrieved Provisions for *act_phrase*."""
        cited_tokens, cited_year = _normalize_act_tokens(act_phrase)
        if not cited_tokens:
            return True
        matched_any_act = False
        for target_ref, g_secs in act_section_map:
            if _act_matches(cited_tokens, cited_year, target_ref):
                matched_any_act = True
                if sec_num in g_secs:
                    return True
        return not matched_any_act

    @staticmethod
    def _is_act_grounded(
        cited_act: str,
        grounded_acts: list[_ActRef] | tuple[_ActRef, ...] | list[tuple[set[str], str | None]],
    ) -> bool:
        """Return True if *cited_act* matches any retrieved Act."""
        cited_tokens, cited_year = _normalize_act_tokens(cited_act)
        return any(_act_matches(cited_tokens, cited_year, target) for target in grounded_acts)

    @staticmethod
    def _collect_grounded_subsections(
        provisions: list[dict[str, Any]],
        procedures: list[dict[str, Any]] | None = None,
    ) -> set[tuple[int, int]]:
        """
        Return grounded ``(sec, sub)`` pairs from retrieved Provisions and Procedures.

        ``section_summary`` Provisions do not validate specific subsections unless
        explicit clause markers appear in a non-summary Section Provision.
        """
        pairs: set[tuple[int, int]] = set()
        for provision in provisions:
            h = provision.get("hierarchy") or {}
            sec = _to_int_section(h.get("sec"))
            sub = _to_int_section(h.get("sub"))
            if sec is not None and sub is not None:
                pairs.add((sec, sub))
                continue
            prov_type = str(provision.get("type") or "").strip().lower()
            if sec is not None and prov_type != "section_summary":
                body = provision.get("text")
                if isinstance(body, str) and body:
                    for match in _SUBSECTION_LINE_MARKER_PATTERN.finditer(body):
                        marker_sub = nepali_to_int(match.group(1))
                        if marker_sub is not None:
                            pairs.add((sec, marker_sub))

        for proc in procedures or []:
            for step in proc.get("steps") or []:
                if not isinstance(step, dict):
                    continue
                sec = _to_int_section(step.get("section") or step.get("sec"))
                sub = _to_int_section(step.get("subsection") or step.get("sub"))
                if sec is not None and sub is not None:
                    pairs.add((sec, sub))
        return pairs

    @staticmethod
    def _extract_cited_subsections(answer: str) -> list[tuple[int, int, str]]:
        """Extract ``(sec_int, sub_int, raw_citation)`` pairs from *answer* in order."""
        seen: set[tuple[int, int]] = set()
        cited: list[tuple[int, int, str]] = []

        for group_match in _SUBSECTION_GROUP_PATTERN.finditer(answer):
            raw_sec = group_match.group(1)
            sec_num = nepali_to_int(raw_sec)
            if sec_num is None:
                continue
            phrase = group_match.group(0)
            is_nepali = "दफा" in phrase
            # Strip the leading section header ("दफा 43" / "Section 43") so bare sub numbers match cleanly
            tail = re.sub(r"^(?:दफा|(?:Sections?|Sec\.?))\s*[०-९\d]+", "", phrase, flags=re.IGNORECASE)
            for sub_match in re.finditer(r"[०-९\d]+", tail):
                raw_sub = sub_match.group(0)
                sub_num = nepali_to_int(raw_sub)
                if sub_num is not None and (sec_num, sub_num) not in seen:
                    seen.add((sec_num, sub_num))
                    label = f"दफा {raw_sec}({raw_sub})" if is_nepali else f"Section {raw_sec}({raw_sub})"
                    cited.append((sec_num, sub_num, label))

        for match in _SUBSECTION_OF_SECTION_PATTERN.finditer(answer):
            raw_subs = match.group(1)
            raw_sec = match.group(2)
            sec_num = nepali_to_int(raw_sec)
            if sec_num is None:
                continue
            for sub_match in re.finditer(r"[०-९\d]+", raw_subs):
                raw_sub = sub_match.group(0)
                sub_num = nepali_to_int(raw_sub)
                if sub_num is not None and (sec_num, sub_num) not in seen:
                    seen.add((sec_num, sub_num))
                    cited.append((sec_num, sub_num, f"subsection ({raw_sub}) of Section {raw_sec}"))

        return cited

    @staticmethod
    def _tokenize_grounding(text: str) -> set[str]:
        """Extract normalized content tokens (with Nepali suffix stripping and cross-lingual mapping)."""
        ascii_text = text.translate(_DEVANAGARI_DIGITS).lower()
        tokens: set[str] = set()
        for raw_tok in re.split(r"[\s,.;:!?()\[\]\"'«»।/-]+", ascii_text):
            if len(raw_tok) < 2 or raw_tok in _NEPALI_STOPWORDS:
                continue
            tokens.add(raw_tok)
            if raw_tok in _CROSS_LINGUAL_TERM_MAP:
                tokens.add(_CROSS_LINGUAL_TERM_MAP[raw_tok])
            for suffix in ("सम्बन्धी", "हरू", "हरु", "बाट", "लाई", "को", "का", "की", "मा", "ले"):
                if len(raw_tok) > len(suffix) + 2 and raw_tok.endswith(suffix):
                    stem = raw_tok[: -len(suffix)]
                    tokens.add(stem)
                    if stem in _CROSS_LINGUAL_TERM_MAP:
                        tokens.add(_CROSS_LINGUAL_TERM_MAP[stem])
                    break
        return tokens

    @staticmethod
    def _extract_numbers(text: str) -> set[str]:
        """Extract comma-normalized numeric tokens (ASCII digits) from *text*."""
        ascii_text = text.translate(_DEVANAGARI_DIGITS)
        return {
            m.replace(",", "")
            for m in re.findall(r"\d+(?:,\d+)*", ascii_text)
            if m.replace(",", "")
        }

    @classmethod
    def _collect_retrieved_corpus(
        cls,
        provisions: list[dict[str, Any]],
        procedures: list[dict[str, Any]],
    ) -> tuple[str, set[str], set[str]]:
        """Collect combined retrieved text, normalized tokens, and numeric facts."""
        parts: list[str] = []
        for provision in provisions:
            for key in ("text", "act_source", "act_name", "act_title"):
                val = provision.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())
            h = provision.get("hierarchy") or {}
            for key in ("sec_title", "act_name"):
                val = h.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())

        for proc in procedures:
            for key in ("process_name", "act_source", "act_name"):
                val = proc.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())
            for step in proc.get("steps") or []:
                if not isinstance(step, dict):
                    continue
                for key in ("action", "office", "duration", "prerequisite"):
                    val = step.get(key)
                    if isinstance(val, str) and val.strip():
                        parts.append(val.strip())
                for doc in step.get("documents") or []:
                    if isinstance(doc, str) and doc.strip():
                        parts.append(doc.strip())
                for fee in step.get("fees") or []:
                    if isinstance(fee, str) and fee.strip():
                        parts.append(fee.strip())

        combined = "\n".join(parts)
        return combined, cls._tokenize_grounding(combined), cls._extract_numbers(combined)

    @classmethod
    def _build_grounding_context(
        cls,
        provisions: list[dict[str, Any]],
        procedures: list[dict[str, Any]],
    ) -> _GroundingContext:
        """Build consolidated grounding sets from active retrieved Provisions and Procedures."""
        corpus_text, corpus_tokens, corpus_numbers = cls._collect_retrieved_corpus(
            provisions, procedures
        )
        return _GroundingContext(
            sections=frozenset(cls._collect_grounded_sections(provisions, procedures)),
            subsections=frozenset(cls._collect_grounded_subsections(provisions, procedures)),
            acts=tuple(cls._collect_grounded_acts(provisions, procedures)),
            act_sections=tuple(cls._collect_act_section_map(provisions)),
            corpus_text=corpus_text,
            corpus_tokens=frozenset(corpus_tokens),
            corpus_numbers=frozenset(corpus_numbers),
        )

    @staticmethod
    def _split_claim_sentences(answer: str) -> list[str]:
        """Split *answer* into candidate sentences without breaking common abbreviations."""
        spans: list[tuple[int, int]] = [(m.start(), m.end()) for m in _ABBREVIATION_DOT_PATTERN.finditer(answer)]
        split_points: list[int] = [0]
        for match in _SENTENCE_SPLIT_PATTERN.finditer(answer):
            pos = match.start()
            if any(start < pos <= end for start, end in spans):
                continue
            split_points.append(match.end())
        split_points.append(len(answer))

        sentences: list[str] = []
        for idx in range(len(split_points) - 1):
            raw_sentence = answer[split_points[idx]:split_points[idx + 1]].strip()
            cleaned = _LIST_PREFIX_PATTERN.sub("", raw_sentence).strip()
            if cleaned:
                sentences.append(cleaned)
        return sentences

    @staticmethod
    def _is_legal_claim(sentence: str) -> bool:
        """Return True if *sentence* states a legal rule, citation, or statutory quantity."""
        lower = sentence.lower()
        if (
            _SECTION_PATTERN.search(sentence)
            or _SUBSECTION_PATTERN.search(sentence)
            or _SUBSECTION_OF_SECTION_PATTERN.search(sentence)
            or _NEPALI_ACT_PATTERN.search(sentence)
            or _ENGLISH_ACT_PATTERN.search(sentence)
            or _LEGAL_QUANTITY_PATTERN.search(sentence)
        ):
            return True
        return any(kw in lower for kw in _CLAIM_KEYWORDS)

    @classmethod
    def _extract_non_citation_numbers(cls, sentence: str) -> set[str]:
        """Extract quantitative numbers from *sentence*, ignoring section/subsection/year refs."""
        stripped = _SUBSECTION_OF_SECTION_PATTERN.sub(" ", sentence)
        stripped = _SUBSECTION_GROUP_PATTERN.sub(" ", stripped)
        stripped = _SUBSECTION_PATTERN.sub(" ", stripped)
        stripped = _SECTION_LIST_PATTERN.sub(" ", stripped)
        stripped = _SECTION_PATTERN.sub(" ", stripped)
        stripped = _NEPALI_ACT_PATTERN.sub(" ", stripped)
        stripped = _ENGLISH_ACT_PATTERN.sub(" ", stripped)
        return cls._extract_numbers(stripped)

    @classmethod
    def _collect_citation_failures(
        cls,
        text: str,
        ctx: _GroundingContext,
    ) -> list[str]:
        """Collect ungrounded Section, Subsection, Act, and Act-Section citations in *text*."""
        bad: list[str] = [
            raw for sec, raw in cls._extract_cited_sections(text) if sec not in ctx.sections
        ]
        for sec, sub, raw in cls._extract_cited_subsections(text):
            if sec in ctx.sections and (sec, sub) not in ctx.subsections:
                bad.append(raw)
        for act in cls._extract_cited_acts(text):
            if not cls._is_act_grounded(act, ctx.acts):
                bad.append(act)
        for act_phrase, sec_num, raw_pair in cls._extract_act_section_pairs(text):
            if (
                sec_num in ctx.sections
                and cls._is_act_grounded(act_phrase, ctx.acts)
                and not cls._is_act_section_pair_grounded(act_phrase, sec_num, ctx.act_sections)
            ):
                bad.append(raw_pair)
        return bad

    def _evaluate_claims(
        self,
        answer: str,
        ctx: _GroundingContext,
    ) -> list[tuple[str, str]]:
        """Return ``(claim_sentence, reason)`` for every unverified legal claim."""
        ungrounded: list[tuple[str, str]] = []

        for sent in self._split_claim_sentences(answer):
            if not self._is_legal_claim(sent):
                continue

            bad_cites = self._collect_citation_failures(sent, ctx)
            if bad_cites:
                ungrounded.append((sent, f"ungrounded citation(s): {', '.join(bad_cites)}"))
                continue

            if not ctx.corpus_text.strip():
                ungrounded.append((sent, "no supporting retrieved text"))
                continue

            claim_numbers = self._extract_non_citation_numbers(sent)
            missing_nums = sorted(num for num in claim_numbers if num not in ctx.corpus_numbers)
            if missing_nums:
                ungrounded.append(
                    (sent, f"figure(s) not found in retrieved text: {', '.join(missing_nums)}")
                )
                continue

            sent_no_cites = _SUBSECTION_OF_SECTION_PATTERN.sub(" ", sent)
            sent_no_cites = _SUBSECTION_GROUP_PATTERN.sub(" ", sent_no_cites)
            sent_no_cites = _SECTION_LIST_PATTERN.sub(" ", sent_no_cites)
            sent_no_cites = _NEPALI_ACT_PATTERN.sub(" ", sent_no_cites)
            sent_no_cites = _ENGLISH_ACT_PATTERN.sub(" ", sent_no_cites)
            substantive_tokens = self._tokenize_grounding(sent_no_cites)
            overlap = substantive_tokens & ctx.corpus_tokens

            has_grounded_cite = bool(
                self._extract_cited_sections(sent)
                or self._extract_cited_subsections(sent)
                or self._extract_cited_acts(sent)
            )
            min_overlap = 1 if has_grounded_cite else 2
            if len(substantive_tokens) >= 3 and len(overlap) < min_overlap:
                ungrounded.append((sent, "claim lacks supporting terms in retrieved text"))

        return ungrounded

    @staticmethod
    def audit_claims(
        answer: str,
        chunks: list[dict[str, Any]],
        llm_client: Any,
    ) -> str | None:
        """
        Opt-in helper-LLM audit checking whether cited subsections match the
        specific legal claims made in *answer*. Returns a warning string or None.
        """
        if not answer or not chunks or llm_client is None:
            return None
        context_lines = []
        for provision in chunks[:8]:
            h = provision.get("hierarchy") or {}
            sec, sub = h.get("sec"), h.get("sub")
            label = f"दफा {sec}({sub})" if sec and sub else f"दफा {sec}"
            context_lines.append(f"[{label}] {(provision.get('text') or '')[:350]}")
        system_prompt = (
            "You are a strict Nepali legal citation auditor. "
            "Compare the answer's subsection citations (e.g., दफा 43(3) vs 43(4)) against the provided context. "
            "If every citation matches the rule stated, reply ONLY with OK. "
            "Otherwise, state the exact mismatch in one short Nepali/English sentence."
        )
        user_msg = "CONTEXT:\n" + "\n".join(context_lines) + "\n\nANSWER:\n" + answer
        try:
            verdict = (llm_client.generate(system_prompt, user_msg, temperature=0.0) or "").strip()
            if not verdict or verdict.lstrip().startswith("[Error:") or verdict.upper() == "OK":
                return None
            return f"⚠️ Claim Verification Notice: {verdict}"
        except (RuntimeError, ValueError, OSError, IndexError):
            return None

    def verify(
        self,
        answer: str,
        chunks: list[dict[str, Any]] | None = None,
        graph: list[dict[str, Any]] | None = None,
    ) -> VerificationResult:
        """Verify temporal status, retrieval grounding, citations, subsections, and claims."""
        provisions = chunks or []
        procedures = graph or []

        inactive_provisions = self.check_temporal(provisions)
        # Active provisions ground claims; fall back to all provisions when every chunk is inactive
        # so Temporal Warning tests that only pass repealed chunks still check citations properly.
        grounding_provisions = self.filter_active_provisions(provisions) or provisions
        ctx = self._build_grounding_context(grounding_provisions, procedures)

        cited_sections = [sec for sec, _ in self._extract_cited_sections(answer)]
        cited_acts = self._extract_cited_acts(answer)
        ungrounded_citations = self._collect_citation_failures(answer, ctx)
        claim_failures = self._evaluate_claims(answer, ctx)
        ungrounded_claims = [claim for claim, _ in claim_failures]

        warnings: list[str] = []

        if inactive_provisions:
            details = ", ".join(
                f"{p['act_source'] or 'unknown'} (दफा {p['sec']}: {p['status']})"
                if p.get("sec") is not None
                else f"{p['act_source'] or 'unknown'} ({p['status']})"
                for p in inactive_provisions
            )
            warnings.append(
                f"⚠️ Temporal Warning: Retrieved context includes inactive provisions: {details}."
            )

        if ungrounded_citations:
            warnings.append(
                "⚠️ Verification Notice: The following citations were not found in the retrieved legal context: "
                + ", ".join(ungrounded_citations)
                + "."
            )

        for claim, reason in claim_failures:
            warnings.append(
                f"⚠️ Unsupported Claim [Unverified]: \"{claim}\" ({reason})."
            )

        verified_answer = answer
        if warnings:
            verified_answer = f"{answer.rstrip()}\n\n" + "\n".join(warnings)

        return VerificationResult(
            answer=verified_answer,
            is_valid=not inactive_provisions and not ungrounded_citations and not ungrounded_claims,
            cited_sections=cited_sections,
            cited_acts=cited_acts,
            ungrounded_citations=ungrounded_citations,
            ungrounded_claims=ungrounded_claims,
            inactive_provisions=inactive_provisions,
            warnings=warnings,
        )
