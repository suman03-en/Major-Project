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
    r"(?:(?<!उप)दफा\s*([०-९\d]+)|(?:Sections?|Sec\.?)\s+([०-९\d]+))",
    re.IGNORECASE,
)

_SECTION_LIST_PATTERN = re.compile(
    r"(?:(?:(?<!उप)दफा|(?:Sections?|Sec\.?))\s*[०-९\d]+(?:\s*\(\s*[०-९\d]+\s*\))?"
    r"(?:\s*(?:,\s*(?:and|or|र|तथा|वा)?\s*|\s+(?:र|तथा|वा|and|or)\s+|&\s*)[०-९\d]+(?:\s*\(\s*[०-९\d]+\s*\))?)*)",
    re.IGNORECASE,
)

_SUBSECTION_PATTERN = re.compile(
    r"(?:(?<!उप)दफा\s*([०-९\d]+)\s*(?:,?\s*(?:को\s*)?उपदफा\s*)?(?:\(\s*([०-९\d]+)\s*\)|([०-९\d]+))"
    r"|(?:Sections?|Sec\.?)\s+([०-९\d]+)\s*(?:,?\s*sub-?sections?\s*)?(?:\(\s*([०-९\d]+)\s*\)|(?<=sub-section\s)([०-९\d]+)|(?<=subsection\s)([०-९\d]+)))",
    re.IGNORECASE,
)

_SUBSECTION_GROUP_PATTERN = re.compile(
    r"(?:(?:(?<!उप)दफा|(?:Sections?|Sec\.?))\s*([०-९\d]+)\s*"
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

_CLAUSE_CITE_PATTERN = re.compile(
    r"(?:(?<!उप)दफा\s*([०-९\d]+)(?:[^।\n]{0,40}?(?:उपदफा\s*)?\(\s*([०-९\d]+)\s*\))?[^।\n]{0,30}?(?:को\s*)?खण्ड\s*\(\s*([क-हa-zA-Z०-९\d]+)\s*\)"
    r"|(?<!उप)दफा\s*([०-९\d]+)\s*\(\s*([०-९\d]+)\s*\)\s*\(\s*([क-ह])\s*\)"
    r"|(?:Sections?|Sec\.?)\s+([०-९\d]+)(?:[^.\n]{0,40}?\(\s*([०-९\d]+)\s*\))?[^.\n]{0,30}?Clause\s*\(\s*([a-zA-Z\d]+)\s*\))",
    re.IGNORECASE,
)

_SUBCLAUSE_CITE_PATTERN = re.compile(
    r"(?:(?<!उप)दफा\s*([०-९\d]+)(?:[^।\n]{0,40}?(?:उपदफा\s*)?\(\s*([०-९\d]+)\s*\))?[^।\n]{0,40}?खण्ड\s*\(\s*([क-हa-zA-Z०-९\d]+)\s*\)[^।\n]{0,25}?(?:को\s*)?उपखण्ड\s*\(\s*([०-९\d]+|[a-zA-Z]+)\s*\)"
    r"|(?:Sections?|Sec\.?)\s+([०-९\d]+)(?:[^.\n]{0,40}?\(\s*([०-९\d]+)\s*\))?[^.\n]{0,40}?Clause\s*\(\s*([a-zA-Z\d]+)\s*\)[^.\n]{0,25}?Sub-?clause\s*\(\s*([०-९\d]+|[a-zA-Z]+)\s*\))",
    re.IGNORECASE,
)

_CLAUSE_LINE_MARKER_PATTERN = re.compile(r"(?:^|\n|[,;।]\s*|\)\s*)\s*\(\s*([क-ह])\s*\)")

_SUBSECTION_LINE_MARKER_PATTERN = re.compile(r"(?:^|\n)\s*\(\s*([०-९\d]+)\s*\)")

# Exclude Devanagari danda (। U+0964) and double danda (॥ U+0965) so Act matches never cross sentence boundaries.
_DEV_WORD = r"[\u0900-\u0963\u0966-\u097F]"

_NEPALI_ACT_PATTERN = re.compile(
    rf"({_DEV_WORD}+(?:\s+{_DEV_WORD}+){{0,3}}\s+(?:ऐन|नियमावली|निर्देशिका)(?:,?\s*[०-९\d]{{4}})?)"
)

_ENGLISH_ACT_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z&'-]*(?:\s+[A-Z][A-Za-z&'-]*){0,4}\s+(?:(?:Act|Regulations?)(?:,?\s*\d{4})?|Rules,?\s*\d{4}))\b"
)

_ACT_SECTION_PAIR_NEPALI = re.compile(
    rf"({_DEV_WORD}+(?:\s+{_DEV_WORD}+){{0,3}}\s+(?:ऐन|नियमावली|निर्देशिका)(?:,?\s*[०-९\d]{{4}})?)"
    r"\s*(?:,\s*|\s+को\s+|\s+अनुसार\s+|\s*बमोजिम\s+)"
    r"(?<!उप)दफा\s*([०-९\d]+)"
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
    "निर्देशिका": "directive",
    "nirdesika": "directive",
    "directive": "directive",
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

_META_COMMENTARY_PATTERN = re.compile(
    r"(?:^\s*\*{0,2}(?:source\s+verification|retrieval\s+gap|note\s+on\s+procedural\s+requirements)\*{0,2}\s*:|\[retrieval\s+gap\])",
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
    clauses: frozenset[tuple[int, int | None, str]]
    subclauses: frozenset[tuple[int, str, str]]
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
    """Strip sentence punctuation/stopwords and reject generic/un-dated Nepali Act phrases."""
    phrase = re.split(r"[।॥]", phrase)[-1]
    words = phrase.strip().split()
    while len(words) > 2 and (words[0] in _NEPALI_STOPWORDS or words[0] in _NEPALI_GENERIC_PREFIXES):
        words.pop(0)
    if len(words) < 2 or words[0] in _NEPALI_GENERIC_PREFIXES:
        return None
    if words[-1] in ("नियमावली", "निर्देशिका") and not re.search(r"[०-९\d]{4}", phrase):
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
    authority_mismatches: list[str] = field(default_factory=list)
    conditionality_warnings: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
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

        Generic ``section_summary`` Provisions without explicit ``(N)`` line markers
        do not validate arbitrary subsections; verbatim summaries containing ``(N)``
        line markers validate only those present subsections.
        """
        pairs: set[tuple[int, int]] = set()
        for provision in provisions:
            h = provision.get("hierarchy") or {}
            sec = _to_int_section(h.get("sec"))
            sub = _to_int_section(h.get("sub"))
            if sec is not None and sub is not None:
                pairs.add((sec, sub))
                continue
            if sec is not None:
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
    def _normalize_marker(raw: Any) -> str:
        """Normalize Clause/Sub-clause marker (Devanagari digits -> ASCII, strip parens)."""
        return str(raw or "").strip().strip("()").translate(_DEVANAGARI_DIGITS).lower()

    @classmethod
    def _collect_grounded_clauses_and_subclauses(
        cls,
        provisions: list[dict[str, Any]],
    ) -> tuple[set[tuple[int, int | None, str]], set[tuple[int, str, str]]]:
        """Return grounded ``(sec, sub, clause)`` and ``(sec, clause, sub_cl)`` sets."""
        clauses: set[tuple[int, int | None, str]] = set()
        subclauses: set[tuple[int, str, str]] = set()
        for provision in provisions:
            h = provision.get("hierarchy") or {}
            sec = _to_int_section(h.get("sec"))
            if sec is None:
                continue
            sub = _to_int_section(h.get("sub"))
            raw_cl = h.get("clause")
            norm_cl = cls._normalize_marker(raw_cl) if raw_cl else ""
            if norm_cl:
                clauses.add((sec, sub, norm_cl))
            raw_subcl = h.get("sub_cl")
            norm_subcl = cls._normalize_marker(raw_subcl) if raw_subcl else ""
            if norm_cl and norm_subcl:
                subclauses.add((sec, norm_cl, norm_subcl))

            body = provision.get("text")
            if isinstance(body, str) and body:
                active_sub = sub
                for line in body.splitlines():
                    line_sub_match = re.match(r"^\s*\(\s*([०-९\d]+)\s*\)", line)
                    if line_sub_match:
                        parsed_sub = nepali_to_int(line_sub_match.group(1))
                        if parsed_sub is not None:
                            active_sub = parsed_sub
                    for match in _CLAUSE_LINE_MARKER_PATTERN.finditer(line):
                        cl_mark = cls._normalize_marker(match.group(1))
                        if cl_mark:
                            clauses.add((sec, active_sub, cl_mark))
        return clauses, subclauses

    @classmethod
    def _extract_cited_clauses(cls, answer: str) -> list[tuple[int, int | None, str, str]]:
        """Extract ``(sec, sub_or_None, norm_clause, raw_label)`` tuples from *answer*."""
        cited: list[tuple[int, int | None, str, str]] = []
        seen: set[tuple[int, int | None, str]] = set()
        for m in _CLAUSE_CITE_PATTERN.finditer(answer):
            raw_sec = m.group(1) or m.group(4) or m.group(7)
            raw_sub = m.group(2) or m.group(5) or m.group(8)
            raw_cl = m.group(3) or m.group(6) or m.group(9)
            sec = nepali_to_int(raw_sec) if raw_sec else None
            sub = nepali_to_int(raw_sub) if raw_sub else None
            cl = cls._normalize_marker(raw_cl)
            if sec is None or not cl or (sec, sub, cl) in seen:
                continue
            seen.add((sec, sub, cl))
            cited.append((sec, sub, cl, f"दफा {raw_sec} खण्ड ({raw_cl})"))
        return cited

    @classmethod
    def _extract_cited_subclauses(cls, answer: str) -> list[tuple[int, int | None, str, str, str]]:
        """Extract ``(sec, sub, norm_clause, norm_sub_cl, raw_label)`` tuples."""
        cited: list[tuple[int, int | None, str, str, str]] = []
        seen: set[tuple[int, str, str]] = set()
        for m in _SUBCLAUSE_CITE_PATTERN.finditer(answer):
            raw_sec = m.group(1) or m.group(5)
            raw_sub = m.group(2) or m.group(6)
            raw_cl = m.group(3) or m.group(7)
            raw_subcl = m.group(4) or m.group(8)
            sec = nepali_to_int(raw_sec) if raw_sec else None
            sub = nepali_to_int(raw_sub) if raw_sub else None
            cl = cls._normalize_marker(raw_cl)
            subcl = cls._normalize_marker(raw_subcl)
            if sec is None or not cl or not subcl or (sec, cl, subcl) in seen:
                continue
            seen.add((sec, cl, subcl))
            cited.append((sec, sub, cl, subcl, f"दफा {raw_sec} खण्ड ({raw_cl}) उपखण्ड ({raw_subcl})"))
        return cited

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
            for key in ("text", "act_source", "act_name", "act_title", "citation", "amendment_note"):
                val = provision.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())
            for proviso in provision.get("provisos") or []:
                if isinstance(proviso, str) and proviso.strip():
                    parts.append(proviso.strip())
            for explanation in provision.get("explanations") or []:
                if isinstance(explanation, str) and explanation.strip():
                    parts.append(explanation.strip())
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
        clauses, subclauses = cls._collect_grounded_clauses_and_subclauses(provisions)
        return _GroundingContext(
            sections=frozenset(cls._collect_grounded_sections(provisions, procedures)),
            subsections=frozenset(cls._collect_grounded_subsections(provisions, procedures)),
            clauses=frozenset(clauses),
            subclauses=frozenset(subclauses),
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
        """Extract quantitative numbers from *sentence*, ignoring section/subsection/clause refs."""
        stripped = _SUBCLAUSE_CITE_PATTERN.sub(" ", sentence)
        stripped = _CLAUSE_CITE_PATTERN.sub(" ", stripped)
        stripped = re.sub(r"(?:को\s*)?(?:उपदफा|खण्ड|उपखण्ड|sub-?sections?|clause|sub-?clause)\s*\([^)]+\)", " ", stripped, flags=re.IGNORECASE)
        stripped = _SUBSECTION_OF_SECTION_PATTERN.sub(" ", stripped)
        stripped = _SUBSECTION_GROUP_PATTERN.sub(" ", stripped)
        stripped = _SUBSECTION_PATTERN.sub(" ", stripped)
        stripped = _SECTION_LIST_PATTERN.sub(" ", stripped)
        stripped = _SECTION_PATTERN.sub(" ", stripped)
        stripped = _NEPALI_ACT_PATTERN.sub(" ", stripped)
        stripped = _ENGLISH_ACT_PATTERN.sub(" ", stripped)
        return cls._extract_numbers(stripped)

    @staticmethod
    def _extract_markdown_table_rows(answer: str) -> tuple[list[dict[str, str]], str]:
        """
        Parse 10-field Markdown table rows and return ``(rows, answer_without_tables)``.
        Separates structured citation columns from prose columns so table cells verify
        against schema fields rather than triggering false numeric mismatches.
        """
        lines = answer.splitlines()
        rows: list[dict[str, str]] = []
        prose_lines: list[str] = []
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if (
                line.startswith("|")
                and i + 1 < len(lines)
                and re.match(r"^\|\s*:?-{2,}", lines[i + 1].strip())
            ):
                headers = [h.strip() for h in line.strip("|").split("|")]
                lower_headers = [h.lower() for h in headers]
                if "legal source" in lower_headers or "section" in lower_headers or "requirement" in lower_headers:
                    i += 2
                    while i < len(lines) and lines[i].strip().startswith("|"):
                        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                        row_dict = {
                            headers[idx]: cells[idx] if idx < len(cells) else ""
                            for idx in range(len(headers))
                        }
                        rows.append(row_dict)
                        i += 1
                    continue
            prose_lines.append(lines[i])
            i += 1
        return rows, "\n".join(prose_lines)

    @staticmethod
    def _table_row_citation_phrase(row: dict[str, str]) -> str:
        """Build a canonical Nepali citation phrase from a parsed legal table row."""
        low = {k.lower(): v.strip() for k, v in row.items()}
        src = low.get("legal source", "")
        sec = low.get("section", "")
        sub = low.get("subsection", "")
        clause = low.get("clause", "")
        parts: list[str] = []
        if src and src not in {"-", "—", "N/A", "छैन"}:
            parts.append(src)
        if sec and re.search(r"[०-९\d]+", sec):
            sec_num = re.search(r"[०-९\d]+", sec).group(0)  # type: ignore[union-attr]
            cite = f"दफा {sec_num}"
            if sub and re.search(r"[०-९\d]+", sub):
                sub_num = re.search(r"[०-९\d]+", sub).group(0)  # type: ignore[union-attr]
                cite += f" उपदफा ({sub_num})"
            if clause and clause not in {"-", "—", "N/A", "छैन"}:
                cl_clean = clause.strip("() ")
                if re.match(r"^[क-हa-zA-Z०-९\d]+$", cl_clean):
                    cite += f" खण्ड ({cl_clean})"
            parts.append(cite)
        return " ".join(parts)

    @classmethod
    def _collect_citation_failures(
        cls,
        text: str,
        ctx: _GroundingContext,
    ) -> list[str]:
        """Collect ungrounded Section, Subsection, Clause, Sub-clause, and Act citations in *text*."""
        bad: list[str] = [
            raw for sec, raw in cls._extract_cited_sections(text) if sec not in ctx.sections
        ]
        for sec, sub, raw in cls._extract_cited_subsections(text):
            if sec in ctx.sections and (sec, sub) not in ctx.subsections:
                bad.append(raw)
        for sec, sub, cl, raw in cls._extract_cited_clauses(text):
            if sec not in ctx.sections:
                continue
            if sub is not None:
                if (sec, sub, cl) not in ctx.clauses:
                    bad.append(raw)
            elif not any(s == sec and c == cl for s, _, c in ctx.clauses):
                bad.append(raw)
        for sec, _sub, cl, subcl, raw in cls._extract_cited_subclauses(text):
            if sec in ctx.sections and (sec, cl, subcl) not in ctx.subclauses:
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
        table_rows, prose_only = self._extract_markdown_table_rows(answer)
        candidate_sentences: list[tuple[str, str]] = [
            (s, s) for s in self._split_claim_sentences(prose_only)
        ]
        for row in table_rows:
            low = {k.lower(): v.strip() for k, v in row.items()}
            prose_cells = " ".join(
                v for k in ("requirement", "applicability", "exception", "interpretation")
                for v in [low.get(k, "")] if v and v not in {"-", "—", "N/A", "None", "छैन"}
            )
            if prose_cells:
                cite_phrase = self._table_row_citation_phrase(row)
                candidate_sentences.append((prose_cells, f"{cite_phrase} {prose_cells}".strip()))

        for sent, cite_text in candidate_sentences:
            if _META_COMMENTARY_PATTERN.search(sent):
                continue
            if not self._is_legal_claim(sent) and not self._extract_cited_sections(cite_text):
                continue

            bad_cites = self._collect_citation_failures(cite_text, ctx)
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
                self._extract_cited_sections(cite_text)
                or self._extract_cited_subsections(cite_text)
                or self._extract_cited_acts(cite_text)
            )
            min_overlap = 1 if has_grounded_cite else 2
            if len(substantive_tokens) >= 3 and len(overlap) < min_overlap:
                ungrounded.append((sent, "claim lacks supporting terms in retrieved text"))

        return ungrounded

    @classmethod
    def _evaluate_authority_mismatch(
        cls,
        answer: str,
        provisions: list[dict[str, Any]],
    ) -> list[str]:
        """Flag answers that label subordinate/regulatory/administrative rules as Statutory."""
        tagged = [
            p for p in provisions
            if p.get("authority_tier") is not None or p.get("requirement_category")
        ]
        if not tagged:
            return []

        statutory_re = re.compile(
            r"\bStatutory\b|ऐनद्वारा अनिवार्य|कानूनी बाध्यता|statutory obligation|mandated by the Act",
            re.IGNORECASE,
        )
        mismatches: list[str] = []

        # Per-sentence check so mixed Act + Directive answers catch Directive->Statutory mislabeling
        for sent in cls._split_claim_sentences(answer):
            if not statutory_re.search(sent):
                continue
            for act_phrase in cls._extract_cited_acts(sent):
                tokens, year = _normalize_act_tokens(act_phrase)
                matched_tiers = [
                    p.get("authority_tier")
                    for p in tagged
                    if isinstance(p.get("authority_tier"), int)
                    and any(
                        _act_matches(tokens, year, _normalize_act_tokens(str(p.get(k) or "")))
                        for k in ("act_title", "act_source", "act_name")
                        if p.get(k)
                    )
                ]
                if matched_tiers and min(matched_tiers) >= 3:
                    mismatches.append(
                        f"'{act_phrase}' is subordinate Authority Tier {min(matched_tiers)}, not Statutory Act authority"
                    )

        if mismatches:
            return mismatches

        has_statutory = any(
            (isinstance(p.get("authority_tier"), int) and p["authority_tier"] <= 2)
            or p.get("requirement_category") == "Statutory"
            for p in tagged
        )
        all_non_statutory = all(
            (isinstance(p.get("authority_tier"), int) and p["authority_tier"] >= 3)
            or p.get("requirement_category") in ("Regulatory", "Administrative", "Practical recommendation")
            for p in tagged
        )
        if not has_statutory and all_non_statutory and statutory_re.search(answer):
            return [
                "Retrieved source is subordinate/administrative (Regulation/Directive/Notice), not Statutory Act authority"
            ]
        return []

    @classmethod
    def _evaluate_conditionality(
        cls,
        answer: str,
        provisions: list[dict[str, Any]],
    ) -> list[str]:
        """Flag answers that omit retrieved provisos or mark conditional rules as unconditionally Mandatory."""
        provisos = [
            prov.strip()
            for p in provisions
            for prov in (p.get("provisos") or [])
            if isinstance(prov, str) and prov.strip()
        ]
        table_rows, _ = cls._extract_markdown_table_rows(answer)
        if not provisos and table_rows:
            provisos = [
                str(p.get("text", "")).strip()
                for p in provisions
                if re.search(r"(?:^|\n|\s)तर\s+", str(p.get("text", "")))
            ]
        if not provisos:
            return []

        if table_rows:
            unconditional_rows = [
                r for r in table_rows
                if r.get("Conditionality", r.get("conditionality", "")).strip().lower() == "mandatory"
                and r.get("Exception", r.get("exception", "")).strip().lower() in {"", "none", "n/a", "छैन", "-", "—"}
            ]
            has_table_exception = any(
                r.get("Exception", r.get("exception", "")).strip().lower() not in {"", "none", "n/a", "छैन", "-", "—"}
                for r in table_rows
            )
            if unconditional_rows and not has_table_exception and not re.search(
                r"(?:तर|अपवाद|शर्त|बाहेक|प्रतिबन्धात्मक|\bproviso\b|\bexcept(?:ion)?\b|\bunless\b|\bexempt|\bconditional\b)",
                re.sub(r"\|[^\n]+", "", answer),
                re.IGNORECASE,
            ):
                return [
                    "Table marks Mandatory with no Exception despite retrieved proviso/conditional text"
                ]

        cleaned = re.sub(
            r"Exception\s*:\s*(?:None|N/?A|छैन)\b|Conditionality\s*:\s*Mandatory\b|\|\s*(?:Mandatory|None|N/?A|छैन|-)\s*\|",
            " ",
            answer,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"^\|\s*Requirement\s*\|[^\n]+",
            " ",
            cleaned,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        has_exception_signal = bool(
            re.search(
                r"(?:तर|अपवाद|शर्त|बाहेक|प्रतिबन्धात्मक|\bproviso\b|\bexcept(?:ion)?\b|\bunless\b|\bconditional\b|\bexempt)",
                cleaned,
                re.IGNORECASE,
            )
        )
        if not has_exception_signal:
            return [
                "Retrieved provision includes a proviso/exception not reflected in the answer"
            ]
        return []

    @classmethod
    def _detect_cross_instrument_conflicts(
        cls,
        answer: str,
        provisions: list[dict[str, Any]],
    ) -> list[str]:
        """Detect divergence across Authority Tiers (e.g. conflicting Act vs Directive figures) not noted in *answer*."""
        by_tier_group: dict[str, set[str]] = {"statutory": set(), "subordinate": set()}
        for p in provisions:
            tier = p.get("authority_tier")
            if not isinstance(tier, int):
                continue
            nums = cls._extract_numbers(str(p.get("text") or ""))
            if not nums:
                continue
            if tier <= 2:
                by_tier_group["statutory"].update(nums)
            elif tier >= 3:
                by_tier_group["subordinate"].update(nums)

        stat_nums = by_tier_group["statutory"]
        sub_nums = by_tier_group["subordinate"]
        if not stat_nums or not sub_nums or stat_nums == sub_nums:
            return []

        # Only flag if the answer itself asserts one tier's divergent number without acknowledging the higher/other tier or conflict
        answer_nums = cls._extract_non_citation_numbers(answer)
        divergent_sub_only = (sub_nums - stat_nums) & answer_nums
        divergent_stat_only = (stat_nums - sub_nums) & answer_nums
        if divergent_sub_only and not divergent_stat_only:
            has_reconciliation = bool(
                re.search(
                    r"(?:conflict|hierarchy|अधीन|विपरीत|बाझिएको|भिन्नता|अनुसार ऐन)",
                    answer,
                    re.IGNORECASE,
                )
            )
            if not has_reconciliation:
                return [
                    "Subordinate instrument states a different numeric figure than retrieved Statutory Act provision without noting the divergence"
                ]
        return []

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

        # Build citation list combining prose AND Markdown table rows cleanly
        table_rows, _ = self._extract_markdown_table_rows(answer)
        all_cite_text = answer
        if table_rows:
            row_cites = [self._table_row_citation_phrase(r) for r in table_rows]
            all_cite_text = answer + "\n" + "\n".join(c for c in row_cites if c)

        cited_sections = [sec for sec, _ in self._extract_cited_sections(all_cite_text)]
        cited_acts = self._extract_cited_acts(all_cite_text)
        ungrounded_citations = self._collect_citation_failures(all_cite_text, ctx)
        claim_failures = self._evaluate_claims(answer, ctx)
        ungrounded_claims = [claim for claim, _ in claim_failures]
        authority_mismatches = self._evaluate_authority_mismatch(answer, grounding_provisions)
        conditionality_warnings = self._evaluate_conditionality(answer, grounding_provisions)
        conflicts = self._detect_cross_instrument_conflicts(answer, grounding_provisions)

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

        for msg in authority_mismatches:
            warnings.append(f"⚠️ Authority Mismatch Warning: {msg}.")

        for msg in conditionality_warnings:
            warnings.append(f"⚠️ Conditionality Warning: {msg}.")

        for msg in conflicts:
            warnings.append(f"⚠️ Cross-Instrument Conflict Notice: {msg}.")

        reported_citations = set(ungrounded_citations)
        for claim, reason in claim_failures:
            # Skip duplicate per-row / per-sentence lines when the only failure is an
            # ungrounded citation already listed in Verification Notice.
            if reason.startswith("ungrounded citation(s): "):
                cite_list = [
                    c.strip()
                    for c in reason.removeprefix("ungrounded citation(s): ").split(",")
                    if c.strip()
                ]
                if cite_list and all(c in reported_citations for c in cite_list):
                    continue
            warnings.append(
                f"⚠️ Unsupported Claim [Unverified]: \"{claim}\" ({reason})."
            )

        verified_answer = answer
        if warnings:
            bullets = "\n".join(f"- {w}" for w in warnings)
            verified_answer = f"{answer.rstrip()}\n\n{bullets}"

        return VerificationResult(
            answer=verified_answer,
            is_valid=(
                not inactive_provisions
                and not ungrounded_citations
                and not ungrounded_claims
                and not authority_mismatches
                and not conditionality_warnings
                and not conflicts
            ),
            cited_sections=cited_sections,
            cited_acts=cited_acts,
            ungrounded_citations=ungrounded_citations,
            ungrounded_claims=ungrounded_claims,
            inactive_provisions=inactive_provisions,
            authority_mismatches=authority_mismatches,
            conditionality_warnings=conditionality_warnings,
            conflicts=conflicts,
            warnings=warnings,
        )
