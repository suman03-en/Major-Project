import re
import unicodedata

# Minimal curated dictionary for irregular Nepali legal OCR typos that cannot
# be expressed as general morphological/diacritic rules.
NEPALI_LEGAL_OCR_FIXES: dict[str, str] = {
    "भुन्नाले": "भन्नाले",
    "कम्त्रीमा": "कम्तीमा",
    "पनिछ": "पर्नेछ",
    "कम्पर्नी": "कम्पनी",
    "प्रचेलित": "प्रचलित",
    "परामशे": "परामर्श",
    "सम्झनुपछे": "सम्झनुपर्छ",
    "दतो शुल्क": "दर्ता शुल्क",
    "क्नै": "कुनै",
    "परिवर्नन": "परिवर्तन",
    "सस्थापना": "संस्थापना",
    "का गजात": "कागजात",
    "विवणहरु": "विवरणहरु",
    "शेयरथनी": "शेयरधनी",
    "समयममा": "समयमा",
    "जानरी": "जारी",
    "जाकारी": "जानकारी",
    "पने गएकोमा": "पर्न गएकोमा",
    "नभएको क्रा": "नभएको कुरा",
    "रहेको क्रा": "रहेको कुरा",
    "मेरो-हाम्रो छ": "मेरो÷हाम्रो मञ्जुरी छ",
}

_OCR_FIX_PATTERN = re.compile(
    "|".join(re.escape(k) for k in sorted(NEPALI_LEGAL_OCR_FIXES, key=len, reverse=True))
)

# General morphological & diacritic OCR normalization rules for Surya Devanagari output
_GENERAL_DEVANAGARI_OCR_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Double/misplaced reph or anusvara in 'पर्ने' verb forms (e.g. गर्नुर्पर्ने, हुनुर्पनें, हुनुपनेछ, पनेछ)
    (re.compile(r"र्प(?:र्)?न[ेै]ं?"), "पर्ने"),
    (re.compile(r"गनुपने"), "गर्नुपर्ने"),
    (re.compile(r"(?<![क-ह])पनेछ"), "पर्नेछ"),
    (re.compile(r"([ननु])पने(छ|छन|छन्)?"), r"\1पर्ने\2"),
    (re.compile(r"गराउनुपर्न(?=\s)"), "गराउनुपर्ने"),
    (re.compile(r"गनुे"), "गर्ने"),
    # Missing 'ु' matra in '-नु' infinitives before पर्छ/पर्ने/पर्न (preserve valid copula 'हुन्')
    (re.compile(r"(सम्झ|गर्|सक्|अपनाउ|गरिसक्)न्(?=\s*(?:पर्छ|पर्ने|पर्न)|$)"), r"\1नु"),
    (re.compile(r"(हु)न्(?=\s+(?:पर्छ|पर्ने|पर्न))"), r"\1नु"),
    # Trailing halanta / missing halanta on '-नेछ' / '-नेछन्'
    (re.compile(r"सक्नेछ्(?=\s|[।,]|$)"), "सक्नेछ"),
    (re.compile(r"सक्नेछन(?=\s|[।,]|$)"), "सक्नेछन्"),
    # Systematic amendment & legal stem confusions
    (re.compile(r"सं[शस]ोधन(?:द्ध|द्द|द्व)ारा"), "संशोधनद्वारा"),
    (re.compile(r"र्दाश्रो"), "दोश्रो"),
    (re.compile(r"रजिष्टार"), "रजिष्ट्रार"),
    (re.compile(r"उद्घघोषण"), "उद्घोषण"),
    (re.compile(r"सङख्या"), "सङ्ख्या"),
    (re.compile(r"पहुुंच"), "पहुँच"),
    (re.compile(r"पारिश्रामिक"), "पारिश्रमिक"),
    (re.compile(r"विषयवस्त्रु"), "विषयवस्तु"),
)


class TextCleaner:
    def clean(self, text):
        """
        Cleans the raw extracted text by removing unwanted artifacts like
        headers, footers, page numbers, garbage Unicode, and excessive whitespace.

        Applies Unicode NFC normalization and a curated Nepali legal OCR
        confusion-pair dictionary with zero LLM calls.
        Handles both OCR output and native PDF text extraction artifacts.
        """
        if not text:
            return ""

        text = unicodedata.normalize("NFC", text)

        # ── Garbage Unicode Cleanup ──────────────────────────────────────
        # Remove Private Use Area characters (U+E000–U+F8FF) — common in
        # legacy-font Nepali PDFs where glyphs are mapped to PUA codepoints
        text = re.sub(r'[\uE000-\uF8FF]+', '', text)

        # Remove zero-width and invisible Unicode characters that break
        # Devanagari text processing
        text = re.sub(r'[\u200B-\u200F\u202A-\u202E\uFEFF\u00AD]+', '', text)

        # Remove control characters (except newline \n and tab \t)
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)

        # Remove isolated runs of Latin characters that are clearly not
        # part of Nepali legal text (but keep short English abbreviations
        # like "PDF", "OCR", section letters like "A", "B")
        text = re.sub(r'(?<!\w)[A-Za-z]{8,}(?!\w)', '', text)

        # Remove bare CID/glyph-ID patterns from broken font extraction
        # e.g., "(cid:123)" or "CID+45"
        text = re.sub(r'\(cid:\d+\)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'CID\+\d+', '', text, flags=re.IGNORECASE)

        # Strip intermediate page-marker lines if present
        text = re.sub(r"^===\s*PAGE\s+\d+\s*===\s*$", "", text, flags=re.MULTILINE)

        # Collapse horizontal runs of spaces before OCR normalization so multi-word
        # dictionary keys (e.g. "दतो शुल्क") match even with double spaces.
        text = re.sub(r" +", " ", text)

        # Apply general morphological OCR rules and irregular fix map (zero-LLM)
        # before footnote/line-level regexes so fixed tokens match cleanly.
        for pattern, replacement in _GENERAL_DEVANAGARI_OCR_RULES:
            text = pattern.sub(replacement, text)
        text = _OCR_FIX_PATTERN.sub(lambda m: NEPALI_LEGAL_OCR_FIXES[m.group(0)], text)

        # ── Standard Cleanup (OCR + digital) ─────────────────────────────
        # Remove the lawcommission header/footer URL
        text = re.sub(r"www\.lawcommission\.gov\.np", "", text, flags=re.IGNORECASE)

        # Remove recurring amendment footnotes (may wrap across lines)
        # e.g. "...सम्बन्धी केही नेपाल ऐनलाई संशोधन गर्ने ऐन, २०८१ द्वारा थप।"
        text = re.sub(
            r"(?:लगानी सहजीकरण|आर्थिक तथा व्यावसायिक)[^।]{0,150}सम्[बव]न्धी\s*केही\s*नेपाल\s*ऐनलाई\s*संशोधन\s*गर्न[े]?\s*ऐन\s*,?\s*[०-९\d]{4}\s*द्वारा\s*[^।]{0,20}।",
            "",
            text,
        )

        # Remove standalone page numbers (e.g., lines with just a number)
        # Nepali numbers range is \u0966-\u096F, English is 0-9
        text = re.sub(r"^\s*[\d०-९]+\s*$", "", text, flags=re.MULTILINE)

        # Remove lines that are only punctuation, symbols, or whitespace
        # (residual artifacts from cleaned garbage)
        text = re.sub(r"^\s*[^\u0900-\u097F\dA-Za-z]{1,5}\s*$", "", text, flags=re.MULTILINE)

        # Replace multiple spaces with a single space
        text = re.sub(r" +", " ", text)

        # Replace 3 or more newlines with double newlines
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()
