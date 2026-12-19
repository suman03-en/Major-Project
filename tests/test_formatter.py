import unittest

from src.extraction.formatter import RegexFormatter


class TestRegexFormatter(unittest.TestCase):
    def setUp(self):
        self.act_metadata = {
            "title": "कम्पनी ऐन, २०६३",
            "bs_year": 2063,
            "date_commenced": "२०६३/०६/२०",
        }
        self.act_slug = "company-act"

    def test_midline_markers_split_into_separate_provisions_preserving_inline_refs(self):
        text = (
            "परिच्छेद १\n"
            "प्रारम्भिक\n"
            "१. संक्षिप्त नाम र प्रारम्भः\n"
            "(१) यस ऐनको नाम कम्पनी ऐन, २०६३ रहेको छ । (२) उपदफा (१) बमोजिम यो ऐन तुरुन्त प्रारम्भ हुनेछ । "
            "(क) पहिलो खण्ड लागू हुनेछ । (ख) खण्ड (क) अनुसार दोस्रो खण्ड लागू हुनेछ ।"
        )
        formatter = RegexFormatter(self.act_metadata, self.act_slug)
        result = formatter.process_text(text)
        chunks = result["chunks"]

        sub_chunks = [c for c in chunks if c["type"] == "subsection"]
        clause_chunks = [c for c in chunks if c["type"] == "clause"]

        self.assertEqual(len(sub_chunks), 2)
        self.assertEqual(sub_chunks[0]["hierarchy"]["sub"], 1)
        self.assertIn("कम्पनी ऐन, २०६३ रहेको छ", sub_chunks[0]["text"])
        self.assertEqual(sub_chunks[1]["hierarchy"]["sub"], 2)
        # Inline reference "उपदफा (१)" must stay intact inside sub 2
        self.assertIn("उपदफा (१) बमोजिम", sub_chunks[1]["text"])

        self.assertEqual(len(clause_chunks), 2)
        self.assertEqual(clause_chunks[0]["hierarchy"]["clause"], "क")
        self.assertEqual(clause_chunks[1]["hierarchy"]["clause"], "ख")
        # Inline reference "खण्ड (क)" must stay intact inside clause ख
        self.assertIn("खण्ड (क) अनुसार", clause_chunks[1]["text"])

    def test_section_with_same_line_subsection_splits_into_sub1(self):
        text = (
            "परिच्छेद २\n"
            "कम्पनीको संस्थापना\n"
            "३. कम्पनीको संस्थापनाः (१) कुनै व्यक्तिले एकल शेयरधनी भएको प्राइभेट कम्पनी स्थापना गर्न सक्नेछ ।\n"
            "४. कम्पनीको प्रकार (१) प्रचलित कानून बमोजिम पब्लिक वा प्राइभेट कम्पनी दर्ता हुनेछ ।"
        )
        formatter = RegexFormatter(self.act_metadata, self.act_slug)
        result = formatter.process_text(text)
        chunks = result["chunks"]

        sub_chunks = [c for c in chunks if c["type"] == "subsection"]
        sec_chunks = [c for c in chunks if c["type"] == "section"]

        self.assertEqual(len(sec_chunks), 0)
        self.assertEqual(len(sub_chunks), 2)
        self.assertEqual(sub_chunks[0]["hierarchy"]["sec"], 3)
        self.assertEqual(sub_chunks[0]["hierarchy"]["sec_title"], "कम्पनीको संस्थापना")
        self.assertEqual(sub_chunks[0]["hierarchy"]["sub"], 1)
        self.assertIn("प्राइभेट कम्पनी स्थापना", sub_chunks[0]["text"])

        self.assertEqual(sub_chunks[1]["hierarchy"]["sec"], 4)
        self.assertEqual(sub_chunks[1]["hierarchy"]["sec_title"], "कम्पनीको प्रकार")
        self.assertEqual(sub_chunks[1]["hierarchy"]["sub"], 1)
        self.assertIn("पब्लिक वा प्राइभेट कम्पनी", sub_chunks[1]["text"])

    def test_widened_clause_markers_and_missing_dot_after_section_number(self):
        text = (
            "परिच्छेद २\n"
            "कम्पनीको नाम\n"
            "५ कम्पनीको नामः\n"
            "(१) प्रत्येक कम्पनीको नाम देहाय बमोजिम हुनेछः\n"
            "(क१) थप गरिएको उपखण्डको व्यवस्था लागू हुनेछ ।\n"
            "( खख ) अर्को विशेष खण्डको व्यवस्था लागू हुनेछ ।\n"
            "२०६३ सालको ऐन बमोजिम अन्य व्यवस्था यथावत रहनेछ ।"
        )
        formatter = RegexFormatter(self.act_metadata, self.act_slug)
        result = formatter.process_text(text)
        chunks = result["chunks"]

        sub_chunks = [c for c in chunks if c["type"] == "subsection"]
        clause_chunks = [c for c in chunks if c["type"] == "clause"]

        self.assertEqual(len(sub_chunks), 1)
        self.assertEqual(sub_chunks[0]["hierarchy"]["sec"], 5)
        self.assertEqual(sub_chunks[0]["hierarchy"]["sec_title"], "कम्पनीको नाम")

        self.assertEqual(len(clause_chunks), 2)
        self.assertEqual(clause_chunks[0]["hierarchy"]["clause"], "क१")
        self.assertTrue(clause_chunks[0]["text"].startswith("थप गरिएको"))
        self.assertEqual(clause_chunks[1]["hierarchy"]["clause"], "खख")
        self.assertIn("२०६३ सालको ऐन", clause_chunks[1]["text"])

    def test_oversized_provision_splits_at_sentence_boundary(self):
        sentence = "यो एक लामो कानूनी वाक्य हो जसमा कम्पनी दर्ता सम्बन्धी विस्तृत नियम र प्रक्रिया उल्लेख गरिएको छ ।"
        # Repeat sentence enough times to exceed 1200 chars (~90 chars * 20 = ~1800 chars)
        long_body = " ".join([sentence] * 20)
        text = (
            "परिच्छेद २\n"
            "कम्पनी दर्ता\n"
            "६. दर्ता सम्बन्धी व्यवस्थाः\n"
            f"(१) {long_body}"
        )
        formatter = RegexFormatter(self.act_metadata, self.act_slug)
        result = formatter.process_text(text)
        sub_chunks = [c for c in result["chunks"] if c["type"] == "subsection"]

        self.assertGreaterEqual(len(sub_chunks), 2)
        ids = [c["id"] for c in sub_chunks]
        self.assertEqual(len(ids), len(set(ids)), "Split chunks must have unique IDs")
        for c in sub_chunks:
            self.assertLessEqual(len(c["text"]), 1200)
            self.assertTrue(c["text"].endswith("।"))

    def test_oversized_ocr_block_without_danda_splits_on_whitespace(self):
        words = ["कम्पनीदर्ताप्रक्रियासम्बन्धीविवरण"] * 80  # ~32 chars each -> > 2500 chars, no '।'
        long_ocr_block = " ".join(words)
        text = (
            "परिच्छेद २\n"
            "कम्पनी दर्ता\n"
            "६. दर्ता सम्बन्धी व्यवस्थाः\n"
            f"(१) {long_ocr_block}"
        )
        formatter = RegexFormatter(self.act_metadata, self.act_slug)
        result = formatter.process_text(text)
        sub_chunks = [c for c in result["chunks"] if c["type"] == "subsection"]

        self.assertGreaterEqual(len(sub_chunks), 2)
        ids = [c["id"] for c in sub_chunks]
        self.assertEqual(len(ids), len(set(ids)))
        for c in sub_chunks:
            self.assertLessEqual(len(c["text"]), 1200)

    def test_parent_id_and_temporal_metadata_on_provisions(self):
        text = (
            "परिच्छेद २\n"
            "कम्पनीको संस्थापना\n"
            "७. दायित्वः\n"
            "कम्पनीको दायित्व सीमित हुनेछ ।\n"
            "(१) शेयरधनीको दायित्व देहाय बमोजिम हुनेछः\n"
            "(क) निजले खरिद गरेको शेयरको रकमसम्म सीमित रहनेछ ।"
        )
        formatter = RegexFormatter(self.act_metadata, self.act_slug)
        result = formatter.process_text(text)
        chunks = result["chunks"]

        sec_chunk = next(c for c in chunks if c["type"] == "section")
        sub_chunk = next(c for c in chunks if c["type"] == "subsection")
        cl_chunk = next(c for c in chunks if c["type"] == "clause")

        self.assertIsNone(sec_chunk["parent_id"])
        self.assertEqual(sub_chunk["parent_id"], "company-act-2063-ch2-sec7")
        self.assertEqual(cl_chunk["parent_id"], "company-act-2063-ch2-sec7-sub1")

        for c in (sec_chunk, sub_chunk, cl_chunk):
            self.assertEqual(c["status"], "active")
            self.assertEqual(c["effective_date"], "२०६३/०६/२०")
            self.assertEqual(c["bs_year"], 2063)

        # Custom status from act_metadata should propagate
        repealed_meta = {**self.act_metadata, "status": "repealed", "effective_date": "2063-10-06"}
        repealed_res = RegexFormatter(repealed_meta, self.act_slug).process_text(text)
        for c in repealed_res["chunks"]:
            self.assertEqual(c["status"], "repealed")
            self.assertEqual(c["effective_date"], "2063-10-06")

    def test_section_summary_provision_generated_per_section(self):
        text = (
            "परिच्छेद २\n"
            "कम्पनीको संस्थापना\n"
            "८. कम्पनीको प्रकारः\n"
            "(१) प्राइभेट कम्पनी दर्ता गर्न सकिनेछ ।\n"
            "(क) शेयरधनी संख्या सीमित हुनेछ ।\n"
            "(२) पब्लिक कम्पनी दर्ता गर्न सकिनेछ ।\n"
            "९. उद्देश्यः\n"
            "(१) प्रबन्धपत्रमा उद्देश्य उल्लेख हुनेछ ।"
        )
        formatter = RegexFormatter(self.act_metadata, self.act_slug)
        result = formatter.process_text(text)
        summaries = [c for c in result["chunks"] if c["type"] == "section_summary"]

        self.assertEqual(len(summaries), 2)

        sec8 = summaries[0]
        self.assertEqual(sec8["id"], "company-act-2063-ch2-sec8-summary")
        self.assertEqual(sec8["hierarchy"]["sec"], 8)
        self.assertEqual(sec8["hierarchy"]["sec_title"], "कम्पनीको प्रकार")
        self.assertIsNone(sec8["parent_id"])
        self.assertEqual(sec8["status"], "active")
        self.assertEqual(sec8["bs_year"], 2063)
        self.assertIn("प्राइभेट कम्पनी दर्ता गर्न सकिनेछ", sec8["text"])
        self.assertIn("शेयरधनी संख्या सीमित हुनेछ", sec8["text"])
        self.assertIn("पब्लिक कम्पनी दर्ता गर्न सकिनेछ", sec8["text"])

        sec9 = summaries[1]
        self.assertEqual(sec9["id"], "company-act-2063-ch2-sec9-summary")
        self.assertEqual(sec9["hierarchy"]["sec"], 9)
        self.assertIn("प्रबन्धपत्रमा उद्देश्य उल्लेख हुनेछ", sec9["text"])

    def test_normalizes_marginal_amendment_symbols_and_ocr_prefixes(self):
        text = (
            "परिच्छेद २\n"
            "कम्पनीको संस्थापना\n"
            "■ ८क. अनुमति वा इजाजत पेश गर्नु पर्ने:\n"
            "(१) कम्पनीले इजाजत पेश गर्नुपर्नेछ ।\n"
            "● ११. शेयरधनीको सङ्ख्याः\n"
            "(१) प्राइभेट कम्पनीको शेयरधनी सङ्ख्या १०१ भन्दा बढी हुनु हुँदैन ।\n"
            "१० (२) थप व्यवस्था लागू हुनेछ ।\n"
            "१० ९५घ. विदेशी शेयरधनी:\n"
            "(१) मृत्यु पछि हक हस्तान्तरण हुनेछ ।"
        )
        formatter = RegexFormatter(self.act_metadata, self.act_slug)
        result = formatter.process_text(text)
        chunks = result["chunks"]
        secs = {(c["hierarchy"]["sec"], c["hierarchy"].get("sec_suffix", "")) for c in chunks if c["hierarchy"].get("sec")}
        self.assertIn((8, "क"), secs)
        self.assertIn((11, ""), secs)
        self.assertIn((95, "घ"), secs)
        subs_11 = [c["hierarchy"]["sub"] for c in chunks if c["hierarchy"].get("sec") == 11 and c["type"] == "subsection"]
        self.assertEqual(subs_11, [1, 2])

    def test_extracts_and_attaches_amendment_footnote_notes(self):
        text = (
            "=== PAGE 3 ===\n"
            "परिच्छेद २\n"
            "कम्पनीको संस्थापना\n"
            "४. सर्वसम्मत सम्झौताः\n"
            "(१) मूल व्यवस्था लागू हुनेछ ।\n"
            "● (२) संशोधित व्यवस्था लागू हुनेछ ।\n"
            "● दोश्रो संशोधनद्वारा संशोधित\n"
            "=== PAGE 6 ===\n"
            "■ १०क. जारी पुँजी विवरणः\n"
            "(१) विवरण पेश गर्नु पर्नेछ ।\n"
            "दफा (१०क) पहिलो संशोधनद्वारा थपिएको ।\n"
            "=== PAGE 44 ===\n"
            "१० ९५घ. विदेशी शेयरधनी:\n"
            "(१) मृत्यु पछि हक हस्तान्तरण हुनेछ ।\n"
            "दोश्रो संशोधनद्वारा थप\n"
        )
        formatter = RegexFormatter(self.act_metadata, self.act_slug)
        result = formatter.process_text(text)
        chunks = [c for c in result["chunks"] if c["type"] != "section_summary"]

        sec4_sub1 = next(c for c in chunks if c["hierarchy"].get("sec") == 4 and c["hierarchy"].get("sub") == 1)
        sec4_sub2 = next(c for c in chunks if c["hierarchy"].get("sec") == 4 and c["hierarchy"].get("sub") == 2)
        sec10k_sub1 = next(c for c in chunks if c["hierarchy"].get("sec") == 10 and c["hierarchy"].get("sec_suffix") == "क")
        sec95gh_sub1 = next(c for c in chunks if c["hierarchy"].get("sec") == 95 and c["hierarchy"].get("sec_suffix") == "घ")

        self.assertNotIn("amendment_note", sec4_sub1)
        self.assertEqual(sec4_sub2.get("amendment_note"), "दोश्रो संशोधनद्वारा संशोधित")
        self.assertNotIn("दोश्रो संशोधनद्वारा संशोधित", sec4_sub2["text"])
        self.assertEqual(sec10k_sub1.get("amendment_note"), "दफा (१०क) पहिलो संशोधनद्वारा थपिएको")
        self.assertEqual(sec95gh_sub1.get("amendment_note"), "दोश्रो संशोधनद्वारा थप")

    def test_provisions_inherit_authority_tier_source_type_and_requirement_category(self):
        cases = [
            ({"title": "कम्पनी ऐन, २०६३", "bs_year": 2063}, "company-act", 2, "act", "Statutory"),
            ({"title": "कम्पनी नियमावली, २०६४", "bs_year": 2064}, "company-reg", 3, "regulation", "Regulatory"),
            ({"title": "कम्पनी निर्देशिका, २०७२", "bs_year": 2072, "type": "procedure"}, "company-dir", 5, "directive", "Administrative"),
        ]
        sample_text = (
            "प्रस्तावनाः परीक्षण प्रस्तावना ।\n"
            "परिच्छेद १\n"
            "प्रारम्भिक\n"
            "१. संक्षिप्त नामः (१) यो व्यवस्था लागू हुनेछ ।\n"
        )
        for meta, slug, exp_tier, exp_source_type, exp_category in cases:
            with self.subTest(slug=slug):
                dataset = RegexFormatter(meta, slug).process_text(sample_text)
                self.assertEqual(dataset["act_metadata"]["authority_tier"], exp_tier)
                self.assertEqual(dataset["act_metadata"]["source_type"], exp_source_type)
                self.assertEqual(dataset["act_metadata"]["requirement_category"], exp_category)
                self.assertGreaterEqual(len(dataset["chunks"]), 3)
                for chunk in dataset["chunks"]:
                    self.assertEqual(chunk["authority_tier"], exp_tier)
                    self.assertEqual(chunk["source_type"], exp_source_type)
                    self.assertEqual(chunk["requirement_category"], exp_category)

    def test_parses_sub_clauses_under_clauses_without_confusing_subsections(self):
        sample_text = (
            "परिच्छेद १\n"
            "सञ्चालक\n"
            "१०. अयोग्यताः (१) देहायको व्यक्ति सञ्चालक हुन सक्ने छैनः–\n"
            "(क) पच्चीस वर्ष उमेर पूरा नभएको,\n"
            "(ख) समान उद्देश्य भएको अर्को कम्पनीमा संलग्न रहेको,\n"
            "तर,-\n"
            "(१) प्राइभेट कम्पनीमा सञ्चालक हुन सक्नेछ।\n"
            "(२) सहायक कम्पनीमा सञ्चालक हुन सक्नेछ।\n"
            "(ग) दामासाहीमा परेको व्यक्ति।\n"
            "(२) उपदफा (१) विपरीत नियुक्त व्यक्ति पदबाट मुक्त हुनेछ।\n"
        )
        dataset = RegexFormatter({"title": "कम्पनी ऐन, २०६३", "bs_year": 2063}, "company-act").process_text(sample_text)
        by_id = {c["id"]: c for c in dataset["chunks"]}

        self.assertIn("company-act-2063-ch1-sec10-sub1-clख-subcl1", by_id)
        self.assertIn("company-act-2063-ch1-sec10-sub1-clख-subcl2", by_id)
        subcl1 = by_id["company-act-2063-ch1-sec10-sub1-clख-subcl1"]
        self.assertEqual(subcl1["type"], "sub_clause")
        self.assertEqual(subcl1["hierarchy"]["sub"], 1)
        self.assertEqual(subcl1["hierarchy"]["clause"], "ख")
        self.assertEqual(subcl1["hierarchy"]["sub_cl"], 1)
        self.assertEqual(subcl1["parent_id"], "company-act-2063-ch1-sec10-sub1-clख")
        self.assertIn("उपखण्ड (1)", subcl1["citation"])

        # Subsequent clause (ग) and subsection (२) must keep proper hierarchy
        self.assertIn("company-act-2063-ch1-sec10-sub1-clग", by_id)
        self.assertIn("company-act-2063-ch1-sec10-sub2", by_id)

    def test_extracts_ocr_amendment_footnote_with_ddhara_variant(self):
        sample_text = (
            "=== PAGE 1 ===\n"
            "परिच्छेद १\n"
            "दर्ता\n"
            "● ३. दर्ता प्रक्रियाः (१) कम्पनी दर्ताको लागि निवेदन दिनु पर्नेछ।\n"
            "● दोश्रो संशोधनद्धारा संशोधित त्र\n"
        )
        dataset = RegexFormatter({"title": "कम्पनी निर्देशिका, २०७२", "bs_year": 2072, "type": "procedure"}, "dir").process_text(sample_text)
        sub1 = next(c for c in dataset["chunks"] if c["type"] == "subsection")
        self.assertIn("संशोधित", sub1.get("amendment_note", ""))


if __name__ == "__main__":
    unittest.main()
