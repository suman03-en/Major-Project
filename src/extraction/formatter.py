import logging
import re

from src.utils import nepali_to_int

logger = logging.getLogger(__name__)


def _format_provision_citation(
    act_title: str, chunk_type: str, hierarchy: dict
) -> str:
    """Build a canonical Nepali statutory citation string for a Provision."""
    base = act_title or ""
    if chunk_type == "preamble":
        return f"{base}, प्रस्तावना" if base else "प्रस्तावना"

    parts: list[str] = [base] if base else []
    ch = hierarchy.get("ch")
    sec = hierarchy.get("sec")
    sub = hierarchy.get("sub")
    clause = hierarchy.get("clause")

    if chunk_type.startswith("anusuchi"):
        if ch is not None:
            parts.append(f"अनुसूची {ch}")
        else:
            parts.append("अनुसूची")
    if sec is not None:
        sec_label = f"दफा {sec}{hierarchy.get('sec_suffix', '')}"
        parts.append(sec_label)
    elif ch is not None and not chunk_type.startswith("anusuchi"):
        parts.append(f"परिच्छेद {ch}")
    if sub is not None:
        parts.append(f"उपदफा ({sub})")
    if clause is not None:
        parts.append(f"खण्ड ({clause})")
    return ", ".join(parts)


def extract_references(text, slug_prefix):
    """
    Extract internal references like 'दफा २३', 'उपदफा (१)', 'परिच्छेद ५'.
    Returns a list of ref objects.
    """
    refs = []
    # Pattern to match reference type and the following number or (number/letter)
    pattern = r'(दफा|उपदफा|परिच्छेद|खण्ड)\s+([०-९\d]+|\([०-९\dक-ज्ञ]+\))'
    
    for match in re.finditer(pattern, text):
        ref_type_ne = match.group(1)
        ref_val_ne = match.group(2)
        exact_text = match.group(0)
        
        # Map to english types for the ID
        type_map = {
            'दफा': 'sec',
            'उपदफा': 'sub',
            'परिच्छेद': 'ch',
            'खण्ड': 'cl'
        }
        ref_type = type_map.get(ref_type_ne, 'sec')
        
        # Clean value
        val_clean = re.sub(r'[()\s]', '', ref_val_ne)
        if ref_type in ['sec', 'sub', 'ch']:
            val_int = nepali_to_int(val_clean)
            ref_id_part = f"{ref_type}{val_int}" if val_int is not None else f"{ref_type}{val_clean}"
        else:
            ref_id_part = f"{ref_type}{val_clean}"
            
        ref_id = f"{slug_prefix}-{ref_id_part}"
        
        refs.append({
            "type": "section" if ref_type == 'sec' else ("chapter" if ref_type == 'ch' else "subsection"),
            "id": ref_id,
            "text": exact_text
        })
    return refs

MAX_CHUNK_CHARS = 1200


def _split_at_whitespace(text: str, max_chars: int) -> list[str]:
    """Split a single block exceeding max_chars on whitespace near max_chars."""
    words = text.split()
    if len(words) <= 1:
        return [text]
    parts: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}" if current else word
        if current and len(candidate) > max_chars:
            parts.append(current)
            current = word
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def _split_oversized_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split text exceeding max_chars at Devanagari sentence boundaries ('।') or whitespace."""
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r'(?<=।)\s+', text)
    expanded: list[str] = []
    for sentence in sentences:
        if not sentence:
            continue
        if len(sentence) > max_chars:
            expanded.extend(_split_at_whitespace(sentence, max_chars))
        else:
            expanded.append(sentence)

    if len(expanded) <= 1:
        return expanded or [text]

    segments: list[str] = []
    current = ""
    for part in expanded:
        candidate = f"{current} {part}".strip() if current else part
        if current and len(candidate) > max_chars:
            segments.append(current)
            current = part
        else:
            current = candidate
    if current:
        segments.append(current)
    return segments or [text]


def _normalize_ocr_lines(lines: list[str]) -> list[str]:
    """
    Normalize common Surya OCR line-order artifacts before state-machine parsing:
    1. Strip stray marginal amendment glyphs ('म् ', 'म ') before markers.
    2. Pair a heading line (containing ':' or 'ः') with a bare section number
       on the immediately following line (e.g. 'नियमावली: (१) ...' + '२०.').
    """
    cleaned: list[str] = []
    for raw in lines:
        line = re.sub(r'^(?:म्|म)\s+(?=[\(\[*†‡०-९\d])', '', raw.strip())
        if ':' in line or 'ः' in line:
            line = re.sub(r'^[*†‡]?\s*द([०-९])\.\s+', r'८\1. ', line)
        cleaned.append(line)

    merged: list[str] = []
    i = 0
    bare_sec_re = re.compile(r'^[*†‡]?\s*([०-९\d]{1,3}[क-ज्ञ]?)\.\s*$')
    while i < len(cleaned):
        cur = cleaned[i]
        if (
            i + 1 < len(cleaned)
            and cur
            and (':' in cur or 'ः' in cur)
            and not re.match(r'^[*†‡]?\s*[०-९\d]+\.', cur)
            and not cur.startswith('(')
        ):
            nxt_m = bare_sec_re.match(cleaned[i + 1])
            if nxt_m:
                merged.append(f"{nxt_m.group(1)}. {cur}")
                i += 2
                continue
        merged.append(cur)
        i += 1
    return merged


class RegexFormatter:
    def __init__(self, act_metadata, act_slug):
        self.act_metadata = act_metadata
        self.act_slug = act_slug
        self.act_title = act_metadata.get("title") or act_slug
        bs_year = act_metadata.get("bs_year")
        self.slug_prefix = f"{act_slug}-{bs_year}" if bs_year is not None else act_slug
        self.chunks = []

        # State tracking
        self.current_ch = None
        self.current_ch_title = None
        self.current_sec = None
        self.current_sec_suffix = None
        self.current_sec_title = None
        self.current_sub = None
        self.current_clause = None
        self.is_anusuchi = False
        self._in_preamble = False
        self.current_page = 1
        self._block_start_page = 1
        self._seen_ids: set[str] = set()

    def process_text(self, full_text):
        # First normalize Surya OCR line-order artifacts (strip marginal glyphs, pair bare section numbers)
        full_text = "\n".join(_normalize_ocr_lines(full_text.split('\n')))
        # Pre-split mid-line section headers that follow a danda ('।')
        full_text = re.sub(
            r'([।])\s*([*†‡]?\s*[०-९\d]{1,3}[क-ज्ञ]?\.\s+[^।\n]{2,120}?[:ः])',
            r'\1\n\2',
            full_text,
        )
        # Pre-split mid-line subsection/clause markers that follow a boundary punctuation mark
        # (।, :, ः, ;) so OCR-merged lines split cleanly without breaking inline references.
        full_text = re.sub(
            r'([।:ः;])\s*(\(\s*(?:[०-९\d]+|[क-ज्ञ]{1,2}[०-९\d]?)\s*\))',
            r'\1\n\2',
            full_text,
        )
        lines = full_text.split('\n')
        current_text_block = []

        def start_block(initial_line=None):
            self._block_start_page = self.current_page
            if initial_line is not None:
                current_text_block.append(initial_line)

        def save_chunk(text_content):
            if not text_content.strip():
                return

            text = text_content.strip()

            # Skip bare section-title-only stubs (e.g. "संक्षिप्त नाम र प्रारम्भ:")
            if (
                not self._in_preamble
                and self.current_sec is not None
                and self.current_sub is None
                and self.current_clause is None
            ):
                stripped_no_colon = text.rstrip(':ः').strip()
                if self.current_sec_title and stripped_no_colon == self.current_sec_title.strip():
                    return
                if len(text) < 40 and text.endswith((':', 'ः')):
                    return

            # Title Deduplication
            if self.current_sec_title:
                pattern = r'^[*†‡]?\s*([०-९\d]+)\.?\s*' + re.escape(self.current_sec_title) + r'[:ः]?\s*'
                text = re.sub(pattern, '', text).strip()

            if self.current_sub is not None:
                # Strip the (१) part
                text = re.sub(r'^\(\s*[०-९\d]+\s*\)\s*', '', text)

            if self.current_clause is not None:
                # Strip the (क) / (क१) / (खख) part
                text = re.sub(r'^\(\s*[क-ज्ञ]{1,2}[०-९\d]?\s*\)\s*', '', text)

            if not text.strip():
                return

            provisos = []
            explanations = []

            # Split explanations (स्पष्टीकरणः …) first so they aren't swallowed into trailing provisos
            explanation_parts = re.split(r'स्पष्टीकरणः\s*', text)
            if len(explanation_parts) > 1:
                text = explanation_parts[0].strip()
                for part in explanation_parts[1:]:
                    if part.strip():
                        explanations.append('स्पष्टीकरणः ' + part.strip())

            # Split provisos (तर …) — handles multiple provisos in one clause
            proviso_parts = re.split(r'(?<=।)\s*तर\s+', text)
            if len(proviso_parts) > 1:
                text = proviso_parts[0].strip()
                for part in proviso_parts[1:]:
                    provisos.append('तर ' + part.strip())

            if self._in_preamble and self.current_ch is None and self.current_sec is None:
                chunk_type = 'preamble'
                chunk_id = f"{self.slug_prefix}-preamble"
                parent_id = None
                hierarchy = {}
            else:
                chunk_type = 'section'
                if self.current_sub is not None:
                    chunk_type = 'subsection'
                if self.current_clause is not None:
                    chunk_type = 'clause'

                if self.is_anusuchi:
                    if self.current_sec is None and self.current_sub is None and self.current_clause is None:
                        chunk_type = 'anusuchi'
                    else:
                        chunk_type = f"anusuchi_{chunk_type}"

                slug_parts = [self.slug_prefix]
                if self.is_anusuchi:
                    if self.current_ch is not None: slug_parts.append(f"anusuchi{self.current_ch}")
                    else: slug_parts.append("anusuchi")
                else:
                    if self.current_ch is not None: slug_parts.append(f"ch{self.current_ch}")

                if self.current_sec is not None:
                    sec_part = f"sec{self.current_sec}{self.current_sec_suffix or ''}"
                    slug_parts.append(sec_part)
                if self.current_sub is not None: slug_parts.append(f"sub{self.current_sub}")
                if self.current_clause is not None: slug_parts.append(f"cl{self.current_clause}")

                chunk_id = "-".join(slug_parts)

                has_parent = (
                    (self.current_clause is not None and (self.current_sub is not None or self.current_sec is not None))
                    or (self.current_sub is not None and self.current_sec is not None)
                )
                parent_id = "-".join(slug_parts[:-1]) if has_parent else None

                hierarchy = {}
                if self.current_ch is not None: hierarchy['ch'] = self.current_ch
                if self.current_ch_title: hierarchy['ch_title'] = self.current_ch_title
                if self.current_sec is not None: hierarchy['sec'] = self.current_sec
                if self.current_sec_suffix: hierarchy['sec_suffix'] = self.current_sec_suffix
                if self.current_sec_title: hierarchy['sec_title'] = self.current_sec_title
                if self.current_sub is not None: hierarchy['sub'] = self.current_sub
                if self.current_clause is not None: hierarchy['clause'] = self.current_clause

            segments = _split_oversized_text(text)
            for idx, seg_text in enumerate(segments, 1):
                part_id = chunk_id if len(segments) == 1 else f"{chunk_id}-p{idx}"
                if part_id in self._seen_ids:
                    dup_idx = 2
                    while f"{part_id}-dup{dup_idx}" in self._seen_ids:
                        dup_idx += 1
                    logger.warning("Duplicate chunk_id %s disambiguated to %s-dup%d", part_id, part_id, dup_idx)
                    part_id = f"{part_id}-dup{dup_idx}"
                self._seen_ids.add(part_id)

                is_last = idx == len(segments)
                self.chunks.append(
                    self._build_provision_chunk(
                        chunk_id=part_id,
                        chunk_type=chunk_type,
                        hierarchy=hierarchy,
                        parent_id=parent_id,
                        text=seg_text,
                        page=self._block_start_page,
                        provisos=provisos if is_last else None,
                        explanations=explanations if is_last else None,
                    )
                )

        def _to_nepali_digits(num: int) -> str:
            return "".join("०१२३४५६७८९"[int(d)] for d in str(num))

        in_front_matter = True
        seen_amendment_header = False
        non_empty_count = 0
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue

            page_match = re.match(r'^===\s*PAGE\s+(\d+)\s*===$', line)
            if page_match:
                self.current_page = int(page_match.group(1))
                continue

            if in_front_matter:
                non_empty_count += 1

                if line.startswith('संशोधन गर्ने ऐन'):      
                    seen_amendment_header = True
                    continue

                # Original act markers
                if (line.startswith(('प्रस्तावना', 'परिच्छेद')) or 'संक्षिप्त नाम' in line):
                    in_front_matter = False
                # Gazette / notification markers (scanned image PDFs)
                elif line in ('सूचना', 'आदेश', 'निर्देशिका', 'विज्ञप्ति',
                              'अधिसूचना', 'नियमावली'):
                    in_front_matter = False
                    start_block(line)
                    continue

                # Numbered section or subsection at the start means content has begun
                elif not seen_amendment_header and (
                    re.match(r'^[*†‡]?\s*[०-९\d]+\.', line)
                    or re.match(r'^[*†‡]?\s*[०-९\d]{1,3}\s+[^।]+[:ः]', line)
                    or re.match(r'^\(\s*[०-९\d]+\s*\)', line)
                ) or non_empty_count > 20:
                        in_front_matter = False
                else:
                    continue

            if line.startswith('प्रस्तावना') and self.current_ch is None and self.current_sec is None:
                self._in_preamble = True
                start_block(line)
                continue

            anusuchi_match = re.match(r'^अनुसूची\s*[-–]?\s*([०-९\d]*)', line)
            if anusuchi_match:
                save_chunk(" ".join(current_text_block))
                current_text_block = []
                self._in_preamble = False
                self.is_anusuchi = True

                anusuchi_val = anusuchi_match.group(1)
                self.current_ch = nepali_to_int(anusuchi_val) if anusuchi_val else 1
                self.current_ch_title = line
                self.current_sec = None
                self.current_sec_suffix = None
                self.current_sec_title = None
                self.current_sub = None
                self.current_clause = None
                start_block(line)
                continue

            ch_match = re.match(r'^परिच्छेद\s*[-–]?\s*([०-९\d]+)', line)
            if ch_match:
                save_chunk(" ".join(current_text_block))
                current_text_block = []
                self._in_preamble = False
                self.is_anusuchi = False
                self.current_ch = nepali_to_int(ch_match.group(1))
                self.current_ch_title = None 
                self.current_sec = None
                self.current_sec_suffix = None
                self.current_sec_title = None
                self.current_sub = None
                self.current_clause = None
                continue

            if self.is_anusuchi:
                if not current_text_block:
                    start_block(line)
                else:
                    current_text_block.append(line)
                continue

            if (
                self.current_ch is not None
                and self.current_ch_title is None
                and not re.match(r'^[*†‡]?\s*[०-९\d]+[क-ज्ञ]?\.', line)
                and not re.match(r'^[*†‡]?\s*[०-९\d]{1,3}\s+[^।]+[:ः]', line)
            ):
                self.current_ch_title = line
                continue

            # Handle missing '1.' on 'संक्षिप्त नाम र प्रारम्भ' (or OCR typo 'सोक्षेप्त नाम')
            if (
                self.current_ch == 1
                and self.current_sec is None
                and re.match(r'^(?:संक्षिप्त|सोक्षेप्त)\s+नाम', line)
                and (':' in line or 'ः' in line)
            ):
                line = f"१. {line}"

            sec_match = (
                re.match(r'^[*†‡]?\s*([०-९\d]{1,3})([क-ज्ञ])?\.\s*(.+?)(?:[:ः]|$)', line)
                or re.match(r'^[*†‡]?\s*([०-९\d]{1,3})([क-ज्ञ])?\s+([^।]+?)[:ः]', line)
            )
            if (
                not sec_match
                and self.current_sec is not None
                and not line.startswith('(')
                and not line.startswith(('तर ', 'स्पष्टीकरण', 'पुनश्च'))
                and not line.endswith((':-', 'ः-'))
                and line.rstrip(':ः').strip() != (self.current_sec_title or '').strip()
            ):
                # Recover section headings whose margin number was dropped or garbled by OCR
                next_non_empty = next(
                    (ln.strip() for ln in lines[i + 1 :] if ln.strip()),
                    "",
                )
                is_heading_before_sub = (
                    len(line) <= 100
                    and '।' not in line
                    and line.endswith((':', 'ः'))
                    and bool(re.match(r'^\(\s*[०-९\d]+\s*\)', next_non_empty))
                )
                is_garbled_heading = bool(
                    re.match(
                        r'^(?:[*†‡\w\u0900-\u097F]{1,4}\.?\s+)?'
                        r'[^।:\(\)]{4,80}?(?:पर्ने|हुने|सकिने|गर्ने|नहुने|सक्ने|रहने|पाउने|लाग्ने)'
                        r'[:ः](?:\s+.*)?$',
                        line,
                    )
                )
                if is_heading_before_sub or is_garbled_heading:
                    next_sec = self.current_sec + 1
                    cleaned_heading = re.sub(
                        r'^(?:[*†‡]|[^\u0900-\u097F\s]{1,3}|[०-९\d]{1,3}|द[०-९]|दर्भ|रू|छ|थ)\.\s+|^(?:w|रू|छ|थ)\s+',
                        '',
                        line,
                    )
                    line = f"{next_sec}. {cleaned_heading}"
                    sec_match = re.match(r'^([०-९\d]{1,3})([क-ज्ञ])?\.\s*(.+?)(?:[:ः]|$)', line)
            if sec_match:
                save_chunk(" ".join(current_text_block))
                current_text_block = []
                self._in_preamble = False
                self.current_sec = nepali_to_int(sec_match.group(1))
                self.current_sec_suffix = sec_match.group(2)
                sec_title = sec_match.group(3).strip()
                remainder = line[sec_match.end():].strip()

                # Handle same-line "(१) ..." immediately following section title (with or without colon)
                title_sub_match = re.search(r'\(\s*([०-९\d]+)\s*\)\s*.*$', sec_title)
                if title_sub_match and title_sub_match.start() > 0:
                    self.current_sec_title = sec_title[:title_sub_match.start()].strip()
                    self.current_sub = nepali_to_int(title_sub_match.group(1))
                    self.current_clause = None
                    sub_text = sec_title[title_sub_match.start():]
                    if remainder:
                        sub_text = f"{sub_text} {remainder}"
                    start_block(sub_text)
                elif remainder and re.match(r'^\(\s*([०-९\d]+)\s*\)', remainder):
                    rem_sub_match = re.match(r'^\(\s*([०-९\d]+)\s*\)', remainder)
                    self.current_sec_title = sec_title
                    self.current_sub = nepali_to_int(rem_sub_match.group(1))
                    self.current_clause = None
                    start_block(remainder)
                else:
                    self.current_sec_title = sec_title
                    self.current_sub = None
                    self.current_clause = None
                    start_block(line)
                continue

            # Handle margin section number embedded mid-sentence (e.g. "... देहायका १३. अवस्थामा ...")
            if self.current_sec is not None:
                expected_sec = self.current_sec + 1
                expected_ne = _to_nepali_digits(expected_sec)
                margin_pat = (
                    rf'(?<!दफा\s)(?<!उपदफा\s)(?<!परिच्छेद\s)(?<!रु\.\s)(?<!नं\.\s)'
                    rf'(?:^|\s)({re.escape(expected_ne)}|{expected_sec})\.\s+'
                )
                margin_m = re.search(margin_pat, line)
                if margin_m:
                    sub_inline = re.match(r'^\(\s*([०-९\d]+)\s*\)\s*(.*)', line)
                    if sub_inline:
                        save_chunk(" ".join(current_text_block))
                        current_text_block = []
                        self._in_preamble = False
                        self.current_sec = expected_sec
                        self.current_sec_title = None
                        self.current_sub = nepali_to_int(sub_inline.group(1))
                        self.current_clause = None
                        cleaned_line = re.sub(
                            rf'\s*(?:{re.escape(expected_ne)}|{expected_sec})\.\s+',
                            ' ',
                            line,
                            count=1,
                        )
                        start_block(cleaned_line)
                        continue

            sub_match = re.match(r'^\(\s*([०-९\d]+)\s*\)\s*(.*)', line)
            if sub_match:
                save_chunk(" ".join(current_text_block))
                current_text_block = []
                self.current_sub = nepali_to_int(sub_match.group(1))
                self.current_clause = None
                start_block(line)
                continue

            clause_match = re.match(r'^\(\s*([क-ज्ञ]{1,2}[०-९\d]?)\s*\)\s*(.*)', line)
            if clause_match:
                save_chunk(" ".join(current_text_block))
                current_text_block = []
                self.current_clause = clause_match.group(1)
                start_block(line)
                continue

            if not current_text_block:
                start_block(line)
            else:
                current_text_block.append(line)
            
        save_chunk(" ".join(current_text_block))
        self.chunks.extend(self._build_section_summaries())

        return {
            "act_metadata": self.act_metadata,
            "chunks": self.chunks
        }

    def _build_provision_chunk(
        self,
        chunk_id: str,
        chunk_type: str,
        hierarchy: dict,
        parent_id: str | None,
        text: str,
        page: int | None = None,
        provisos: list[str] | None = None,
        explanations: list[str] | None = None,
    ) -> dict:
        """Assemble a Provision dict with shared temporal metadata, citation, page, refs, and token stats."""
        effective_date = (
            self.act_metadata.get("effective_date")
            or self.act_metadata.get("date_commenced")
            or self.act_metadata.get("date_published")
        )
        chunk = {
            "id": chunk_id,
            "type": chunk_type,
            "act_slug": self.act_slug,
            "act_title": self.act_title,
            "hierarchy": hierarchy,
            "parent_id": parent_id,
            "citation": _format_provision_citation(self.act_title, chunk_type, hierarchy),
            "page": page,
            "status": self.act_metadata.get("status", "active"),
            "effective_date": effective_date,
            "bs_year": self.act_metadata.get("bs_year"),
            "text": text,
        }
        if provisos:
            chunk["provisos"] = provisos
        if explanations:
            chunk["explanations"] = explanations
        refs = extract_references(text, self.slug_prefix)
        if refs:
            chunk["refs"] = refs
        chunk["stats"] = {
            "characters": len(text),
            "tokens": max(1, len(text) // 3),  # Devanagari-aware estimate
        }
        return chunk

    def _build_section_summaries(self):
        """Build one deterministic section_summary provision per Section (दफा), including provisos and explanations."""
        groups = {}
        for chunk in self.chunks:
            if chunk["type"].startswith("anusuchi") or chunk["type"] in ("section_summary", "preamble"):
                continue
            hierarchy = chunk.get("hierarchy", {})
            sec = hierarchy.get("sec")
            if sec is None:
                continue
            ch = hierarchy.get("ch")
            key = (ch, sec)
            groups.setdefault(key, []).append(chunk)

        summaries = []
        for (ch, sec), group_chunks in groups.items():
            first_h = group_chunks[0]["hierarchy"]
            ch_title = first_h.get("ch_title")
            sec_title = first_h.get("sec_title")

            id_parts = [self.slug_prefix]
            if ch is not None:
                id_parts.append(f"ch{ch}")
            id_parts.append(f"sec{sec}")
            summary_id = f"{'-'.join(id_parts)}-summary"

            summary_hierarchy = {}
            if ch is not None:
                summary_hierarchy["ch"] = ch
            if ch_title:
                summary_hierarchy["ch_title"] = ch_title
            summary_hierarchy["sec"] = sec
            if sec_title:
                summary_hierarchy["sec_title"] = sec_title

            header = f"{sec}. {sec_title}" if sec_title else f"दफा {sec}"
            body_parts: list[str] = []
            for c in group_chunks:
                h = c.get("hierarchy", {})
                label = ""
                if h.get("sub") is not None:
                    label += f"({h['sub']})"
                if h.get("clause"):
                    label += f"({h['clause']})"
                body_parts.append(f"{label} {c['text']}" if label else c["text"])
                body_parts.extend(c.get("provisos", []))
                body_parts.extend(c.get("explanations", []))
            body = "\n".join(body_parts)
            summary_text = f"{header}\n{body}"

            summaries.append(
                self._build_provision_chunk(
                    chunk_id=summary_id,
                    chunk_type="section_summary",
                    hierarchy=summary_hierarchy,
                    parent_id=None,
                    text=summary_text,
                    page=group_chunks[0].get("page"),
                )
            )
        return summaries
