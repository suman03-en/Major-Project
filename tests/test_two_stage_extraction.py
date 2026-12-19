import unittest
from types import SimpleNamespace

from src.cli.pdf_extractor import (
    extract_metadata_from_text,
    format_paged_text,
    parse_paged_text,
)
from src.extraction.cleaner import TextCleaner
from src.extraction.extractor import _sort_ocr_lines_by_row
from src.extraction.formatter import RegexFormatter
from src.extraction.validator import validate_dataset


class TestTwoStageExtraction(unittest.TestCase):
    def test_paged_text_roundtrip_and_cleaner_strips_markers(self):
        raw_pages = [(1, "कम्पनी ऐन, २०६३"), (2, "प्रस्तावनाः ...")]
        serialized = format_paged_text(raw_pages)
        parsed = parse_paged_text(serialized)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0][0], 1)
        self.assertEqual(parsed[1][0], 2)

        cleaned = TextCleaner().clean(serialized + "\n=== PAGE 99 ===\n")
        self.assertNotIn("=== PAGE 1 ===", cleaned)
        self.assertNotIn("=== PAGE 2 ===", cleaned)
        self.assertNotIn("=== PAGE 99 ===", cleaned)

    def test_metadata_skips_amendment_footnote_for_act_title(self):
        front_matter = (
            "१. केही नेपाल ऐनलाई संशोधन गर्ने ऐन, २०६४\n"
            "प्रमाणीकरण मिति: २०६३।०७।२४\n"
            "कम्पनी ऐन, २०६३\n"
        )
        meta = extract_metadata_from_text(front_matter)
        self.assertEqual(meta["title"], "कम्पनी ऐन, २०६३")
        self.assertEqual(meta["bs_year"], 2063)

    def test_formatter_handles_preamble_asterisk_midline_margin_and_citation(self):
        meta = {"title": "कम्पनी ऐन, २०६३", "bs_year": 2063, "date_commenced": "२०६३।०७।२४"}
        text = (
            "=== PAGE 1 ===\n"
            "प्रस्तावनाः कम्पनीको संस्थापना र सञ्चालन गर्न वाञ्छनीय भएकोले ।\n"
            "परिच्छेद १\n"
            "प्रारम्भिक\n"
            "१. संक्षिप्त नाम र प्रारम्भ:\n"
            "संक्षिप्त नाम र प्रारम्भ:\n"
            "(१) यस ऐनको नाम कम्पनी ऐन, २०६३ रहेको छ ।\n"
            "२. परिभाषा:\n"
            "(१) विषय वा प्रसङ्गले अर्को अर्थ नलागेमा यस ऐनमा कम्पनी भन्नाले संस्थापित कम्पनी सम्झनु पर्छ ।\n"
            "=== PAGE 2 ===\n"
            "परिच्छेद २\n"
            "कम्पनीको संस्थापना\n"
            "३. संस्थापना:\n"
            "(१) कम्पनी स्थापना गर्न सकिनेछ । *४. कम्पनी संस्थापनाको लागि निवेदन दिनु पर्ने:\n"
            "(१) निवेदन दिनु पर्नेछ । तर समयावधि नाघेमा जरिवाना लाग्नेछ ।\n"
            "स्पष्टीकरणः यस दफाको प्रयोजनको लागि कार्यालय भन्नाले रजिष्ट्रारको कार्यालय सम्झनु पर्छ ।\n"
            "(१) कुनै प्राइभेट कम्पनी देहायका ५. अवस्थामा पब्लिक कम्पनीमा परिणत हुनेछः-\n"
        )
        formatter = RegexFormatter(meta, "company_act_2063")
        dataset = formatter.process_text(text)
        report = validate_dataset(dataset)
        self.assertTrue(report["is_clean"], report)

        chunks = dataset["chunks"]
        by_id = {c["id"]: c for c in chunks}

        # Preamble typed properly with page 1
        preamble = by_id["company_act_2063-2063-preamble"]
        self.assertEqual(preamble["type"], "preamble")
        self.assertEqual(preamble["page"], 1)
        self.assertEqual(preamble["citation"], "कम्पनी ऐन, २०६३, प्रस्तावना")

        # Asterisk mid-line section 4 captured on page 2 with citation & act_title
        sec4_sub1 = by_id["company_act_2063-2063-ch2-sec4-sub1"]
        self.assertEqual(sec4_sub1["page"], 2)
        self.assertEqual(sec4_sub1["act_title"], "कम्पनी ऐन, २०६३")
        self.assertEqual(sec4_sub1["citation"], "कम्पनी ऐन, २०६३, दफा 4, उपदफा (1)")

        # Margin-embedded section 5 captured
        self.assertIn("company_act_2063-2063-ch2-sec5-sub1", by_id)

        # section_summary includes provisos & explanations
        sec4_summary = by_id["company_act_2063-2063-ch2-sec4-summary"]
        self.assertIn("तर समयावधि नाघेमा", sec4_summary["text"])
        self.assertIn("स्पष्टीकरणः", sec4_summary["text"])

    def test_bbox_row_sorting_keeps_left_margin_numbers_first(self):
        # Surya returned the heading first and the left-margin "२०." second on the same y-band
        lines = [
            SimpleNamespace(text="नियमावली: (१) कम्पनीले नियमावली बनाउनु पर्नेछ ।", bbox=[120, 200, 500, 224]),
            SimpleNamespace(text="२०.", bbox=[40, 204, 70, 226]),
        ]
        sorted_lines = _sort_ocr_lines_by_row(lines)
        self.assertEqual(sorted_lines, ["२०. नियमावली: (१) कम्पनीले नियमावली बनाउनु पर्नेछ ।"])

    def test_nextline_bare_section_suffixed_section_and_cohesive_anusuchi(self):
        meta = {"title": "कम्पनी ऐन, २०६३", "bs_year": 2063}
        text = (
            "परिच्छेद १\n"
            "प्रारम्भिक\n"
            "संक्षिप्त नाम र प्रारम्भ: (१) यस ऐनको नाम कम्पनी ऐन, २०६३ रहेको छ ।\n"
            "परिभाषाः विषय वा प्रसङ्गले अर्को अर्थ नलागेमा,-\n"
            "२.\n"
            "(क) कम्पनी भन्नाले संस्थापित कम्पनी सम्झनु पर्छ ।\n"
            "म् २क. विशेष व्यवस्थाः यो दफा संशोधित व्यवस्था हो ।\n"
            "अनुसूची १\n"
            "कम्पनी दर्ता निवेदन फाराम\n"
            "(१) कम्पनीको नामः ............\n"
            "(क) ठेगानाः ............\n"
        )
        dataset = RegexFormatter(meta, "company_act_2063").process_text(text)
        by_id = {c["id"]: c for c in dataset["chunks"]}

        self.assertIn("company_act_2063-2063-ch1-sec1-sub1", by_id)
        self.assertIn("company_act_2063-2063-ch1-sec2-clक", by_id)
        sec2a = by_id["company_act_2063-2063-ch1-sec2क"]
        self.assertEqual(sec2a["hierarchy"]["sec"], 2)
        self.assertEqual(sec2a["hierarchy"]["sec_suffix"], "क")
        self.assertEqual(sec2a["citation"], "कम्पनी ऐन, २०६३, दफा 2क")

        # Anusuchi form stays one cohesive provision without fragmenting (1)/(क) fields
        anu = by_id["company_act_2063-2063-anusuchi1"]
        self.assertEqual(anu["type"], "anusuchi")
        self.assertIn("कम्पनीको नामः", anu["text"])
        self.assertIn("ठेगानाः", anu["text"])

    def test_recovers_ocr_garbled_margin_digits(self):
        meta = {"title": "कम्पनी ऐन, २०६३", "bs_year": 2063}
        text = (
            "परिच्छेद २\n"
            "कम्पनीको संस्थापना\n"
            "४. निवेदन दिनु पर्ने:\n"
            "(१) निवेदन दिनु पर्नेछ ।\n"
            "रू कम्पनी दर्ता गर्नु पर्ने: (१) दर्ता गर्नु पर्नेछ ।\n"
            "द६. सञ्चालक समिति: (१) सञ्चालक समिति रहनेछ ।\n"
        )
        dataset = RegexFormatter(meta, "company_act_2063").process_text(text)
        by_id = {c["id"]: c for c in dataset["chunks"]}
        self.assertIn("company_act_2063-2063-ch2-sec5-sub1", by_id)
        self.assertIn("company_act_2063-2063-ch2-sec86-sub1", by_id)

    def test_section_summary_prefixes_subsection_and_clause_labels(self):
        meta = {"title": "कम्पनी ऐन, २०६३", "bs_year": 2063}
        text = (
            "परिच्छेद २\n"
            "कम्पनीको संस्थापना\n"
            "१०. विशेष व्यवस्था:\n"
            "(१) पहिलो उपदफाको पाठ हो ।\n"
            "(क) पहिलो खण्डको पाठ हो ।\n"
            "(२) दोस्रो उपदफाको पाठ हो ।\n"
        )
        dataset = RegexFormatter(meta, "company_act_2063").process_text(text)
        by_id = {c["id"]: c for c in dataset["chunks"]}
        summary = by_id["company_act_2063-2063-ch2-sec10-summary"]["text"]
        self.assertIn("(1) पहिलो उपदफाको पाठ हो ।", summary)
        self.assertIn("(1)(क) पहिलो खण्डको पाठ हो ।", summary)
        self.assertIn("(2) दोस्रो उपदफाको पाठ हो ।", summary)


if __name__ == "__main__":
    unittest.main()
