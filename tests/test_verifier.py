import unittest
from types import SimpleNamespace
from typing import Any

from src.agent.agent import LegalAgent
from src.rag.rag_pipeline import RAGPipeline
from src.rag.verifier import VerificationLayer


class _FakeVec(list):
    def tolist(self) -> list[float]:
        return list(self)


class _FakeEmbedder:
    def embed_texts(self, texts: list[str]) -> dict[str, Any]:
        return {
            "dense_vecs": [_FakeVec([0.1] * 4) for _ in texts],
            "lexical_weights": [{1: 0.5} for _ in texts],
        }


class _FakeQdrantClient:
    def scroll(self, **kwargs: Any) -> tuple[list[SimpleNamespace], None]:
        return [], None


class _FakeVectorStore:
    def __init__(self, search_results: list[dict[str, Any]]) -> None:
        self.collection_name = "nepali_legal_chunks"
        self.client = _FakeQdrantClient()
        self._search_results = search_results

    def search(self, **kwargs: Any) -> list[dict[str, Any]]:
        return list(self._search_results)


class _FakeLLMClient:
    model = "fake-model"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float | None = None,
    ) -> str:
        self.calls.append((system_prompt, user_message))
        return self._responses.pop(0)

    def stream(self, system_prompt: str, user_message: str, temperature: float | None = None):
        yield self.generate(system_prompt, user_message, temperature)


class TestVerificationLayerTemporal(unittest.TestCase):
    def test_flags_inactive_provisions_and_leaves_active_untouched(self) -> None:
        verifier = VerificationLayer()

        active_chunks = [
            {
                "chunk_id": "c-1",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 3},
                "status": "active",
                "text": "कम्पनीको संस्थापना।",
            },
            {
                "chunk_id": "c-2",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 4},
                "text": "निजी कम्पनी।",
            },
        ]
        res_ok = verifier.verify("दफा ३ अनुसार कम्पनी स्थापना हुन्छ।", chunks=active_chunks)
        self.assertTrue(res_ok.is_valid)
        self.assertEqual(res_ok.inactive_provisions, [])
        self.assertEqual(res_ok.answer, "दफा ३ अनुसार कम्पनी स्थापना हुन्छ।")

        mixed_chunks = active_chunks + [
            {
                "chunk_id": "c-old",
                "act_source": "company_act_2053",
                "hierarchy": {"sec": 10},
                "status": "repealed",
                "text": "पुरानो व्यवस्था।",
            },
            {
                "chunk_id": "c-amended",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 12},
                "status": "amended",
                "text": "संशोधित व्यवस्था।",
            },
        ]
        res_warn = verifier.verify("दफा ३ अनुसार कम्पनी स्थापना हुन्छ।", chunks=mixed_chunks)
        self.assertFalse(res_warn.is_valid)
        self.assertEqual(len(res_warn.inactive_provisions), 2)
        self.assertEqual(
            [p["status"] for p in res_warn.inactive_provisions],
            ["repealed", "amended"],
        )
        self.assertIn("repealed", res_warn.answer.lower())
        self.assertIn("amended", res_warn.answer.lower())


class TestVerificationLayerCitations(unittest.TestCase):
    def test_grounded_and_ungrounded_section_citations(self) -> None:
        verifier = VerificationLayer()
        chunks = [
            {
                "chunk_id": "c-3",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 3},
                "status": "active",
                "text": "कम्पनीको संस्थापना।",
            },
            {
                "chunk_id": "c-166",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 166},
                "status": "active",
                "text": "मुनाफा वितरण नगर्ने कम्पनी।",
            },
        ]
        graph = [
            {
                "process_name": "Company Registration",
                "steps": [{"step_number": 1, "action": "Apply under Section 4", "section": 4}],
            }
        ]

        valid_answer = "दफा ३, Section 4, र दफा १६६ अनुसार कम्पनी दर्ता गर्न सकिन्छ।"
        res_valid = verifier.verify(valid_answer, chunks=chunks, graph=graph)
        self.assertTrue(res_valid.is_valid)
        self.assertEqual(res_valid.cited_sections, [3, 4, 166])
        self.assertEqual(res_valid.ungrounded_citations, [])
        self.assertEqual(res_valid.answer, valid_answer)

        hallucinated_answer = "दफा ३ र दफा ९९ तथा Section 420 अनुसार आवेदन दिनुपर्छ।"
        res_bad = verifier.verify(hallucinated_answer, chunks=chunks, graph=graph)
        self.assertFalse(res_bad.is_valid)
        self.assertEqual(res_bad.cited_sections, [3, 99, 420])
        self.assertEqual(len(res_bad.ungrounded_citations), 2)
        self.assertIn("९९", " ".join(res_bad.ungrounded_citations))
        self.assertIn("420", " ".join(res_bad.ungrounded_citations))
        self.assertIn("Verification Notice", res_bad.answer)
        self.assertTrue(res_bad.answer.startswith(hallucinated_answer))

    def test_grounded_and_ungrounded_act_citations(self) -> None:
        verifier = VerificationLayer()
        chunks = [
            {
                "chunk_id": "c-3",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 3},
                "status": "active",
                "text": "कम्पनीको संस्थापना।",
            },
        ]

        # Grounded Nepali and English Act citations matching company_act_2063
        valid_ne = "कम्पनी ऐन, २०६३ को दफा ३ अनुसार कम्पनी स्थापना हुन्छ।"
        res_ne = verifier.verify(valid_ne, chunks=chunks)
        self.assertTrue(res_ne.is_valid)
        self.assertEqual(res_ne.ungrounded_citations, [])
        self.assertEqual(res_ne.answer, valid_ne)

        valid_en = "Under Section 3 of the Companies Act, 2063, a company may be incorporated."
        res_en = verifier.verify(valid_en, chunks=chunks)
        self.assertTrue(res_en.is_valid)
        self.assertEqual(res_en.ungrounded_citations, [])
        self.assertEqual(res_en.answer, valid_en)

        # Ungrounded Act citation (Labor Act, 2074 / श्रम ऐन, २०७४ not in context)
        bad_act = "श्रम ऐन, २०७४ र Labor Act, 2074 को दफा ३ अनुसार दर्ता हुन्छ।"
        res_bad = verifier.verify(bad_act, chunks=chunks)
        self.assertFalse(res_bad.is_valid)
        self.assertIn("श्रम ऐन, २०७४", res_bad.ungrounded_citations)
        self.assertIn("Labor Act, 2074", res_bad.ungrounded_citations)
        self.assertIn("Verification Notice", res_bad.answer)

    def test_nepali_act_extraction_stops_at_danda_sentence_boundary(self) -> None:
        verifier = VerificationLayer()
        chunks = [
            {
                "chunk_id": "c-3",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"sec": 3},
                "status": "active",
                "text": "कम्पनीको संस्थापना।",
            },
        ]

        answer = (
            "जानकारी उपलब्ध छैन। कम्पनी ऐन, २०६३ को दफा ३ अनुसार। "
            "अनिवार्य छ। कम्पनी ऐन, २०६३।"
        )
        res = verifier.verify(answer, chunks=chunks)
        self.assertEqual(res.cited_acts, ["कम्पनी ऐन, २०६३"])
        self.assertEqual(res.ungrounded_citations, [])

        # Real ungrounded Act after a danda must still be flagged accurately
        bad = "यस्तो व्यवस्था छैन। श्रम ऐन, २०७४ अनुसार लागू हुन्छ।"
        res_bad = verifier.verify(bad, chunks=chunks)
        self.assertEqual(res_bad.ungrounded_citations, ["श्रम ऐन, २०७४"])

    def test_act_grounding_rejects_empty_tokens_and_single_shared_generic_token(self) -> None:
        verifier = VerificationLayer()
        grounded = [({"company"}, "2063")]

        # Empty normalized tokens (only generic word "ऐन" -> stripped to empty set) must return False
        self.assertFalse(verifier._is_act_grounded("ऐन, २०६३", grounded))
        # Multi-token cited act ("Private Company Act") must NOT match single-token grounded act ("company")
        self.assertFalse(verifier._is_act_grounded("Private Company Act, 2063", grounded))
        # Exact subset match (1 token <= 1 token) still succeeds
        self.assertTrue(verifier._is_act_grounded("Companies Act, 2063", grounded))
        # >= 2 overlapping tokens when cited has >= 2 tokens succeeds
        grounded_multi = [({"foreign", "investment"}, "2075")]
        self.assertTrue(
            verifier._is_act_grounded("Foreign Investment and Technology Act, 2075", grounded_multi)
        )

    def test_shorthand_multi_section_and_cross_act_section_citations(self) -> None:
        verifier = VerificationLayer()
        chunks = [
            {
                "chunk_id": "c-3",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"sec": 3},
                "status": "active",
                "text": "कम्पनीको संस्थापना।",
            },
            {
                "chunk_id": "ind-10",
                "act_source": "industrial_enterprises_act_2076",
                "act_title": "औद्योगिक व्यवसाय ऐन, २०७६",
                "hierarchy": {"sec": 10},
                "status": "active",
                "text": "उद्योग दर्ता प्रमाणपत्र।",
            },
        ]

        # Multi-section list (including Oxford comma) + shorthand Sec. must catch ungrounded 5, 99 and 210
        multi = verifier.verify(
            "Sec. 3, Sections 10, 5, and 99, र दफा ३ र २१० अनुसार दर्ता हुन्छ।",
            chunks=chunks,
        )
        self.assertFalse(multi.is_valid)
        self.assertEqual(multi.cited_sections, [3, 10, 5, 99, 210])
        self.assertTrue(any("5" in c for c in multi.ungrounded_citations))
        self.assertTrue(any("99" in c for c in multi.ungrounded_citations))
        self.assertTrue(any("२१०" in c for c in multi.ungrounded_citations))

        # Citing Section 10 specifically under Company Act 2063 (when Sec 10 is only in Industrial Act) must fail
        cross_act = verifier.verify(
            "कम्पनी ऐन, २०६३ को दफा १० अनुसार दर्ता हुन्छ।",
            chunks=chunks,
        )
        self.assertFalse(cross_act.is_valid)
        self.assertTrue(cross_act.ungrounded_citations)


class TestVerificationPipelineIntegration(unittest.TestCase):
    def test_rag_pipeline_verifies_with_zero_extra_llm_calls(self) -> None:
        from unittest.mock import patch

        from src.config import Settings

        chunks = [
            {
                "chunk_id": "c-3",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 3},
                "status": "repealed",
                "text": "कम्पनीको संस्थापना सम्बन्धी पुरानो व्यवस्था।",
            }
        ]
        llm = _FakeLLMClient(["दफा ३ र दफा ९९ अनुसार दर्ता हुन्छ।"])
        rag = RAGPipeline(
            embedder=_FakeEmbedder(),
            vector_store=_FakeVectorStore(chunks),
            llm_client=llm,
            use_graph=False,
        )

        with patch(
            "src.rag.rag_pipeline.get_settings",
            return_value=Settings(_env_file=None, ENABLE_CLAIM_VERIFICATION=False),
        ):
            result = rag.answer("कम्पनी दर्ता कसरी हुन्छ?")
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("Temporal Warning", result["answer"])
        self.assertIn("Verification Notice", result["answer"])
        self.assertIn("९९", result["answer"])
        self.assertFalse(result["verification"].is_valid)

    def test_legal_agent_verifies_iterative_rag_with_zero_extra_llm_calls(self) -> None:
        chunks = [
            {
                "chunk_id": "c-3",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 3},
                "status": "active",
                "text": "कम्पनीको संस्थापना सम्बन्धी व्यवस्था।",
            }
        ]
        llm = _FakeLLMClient([
            '{"sufficient": true, "missing": "", "next_actions": []}',
            "दफा ३ र दफा ४०४ अनुसार कम्पनी दर्ता हुन्छ।",
        ])
        rag = RAGPipeline(
            embedder=_FakeEmbedder(),
            vector_store=_FakeVectorStore(chunks),
            llm_client=llm,
            use_graph=False,
        )
        agent = LegalAgent(
            rag_pipeline=rag,
            graph_store=None,
            llm_client=llm,
            translate_backoff_sec=0.0,
        )

        events: list[tuple[str, str]] = []
        resp = agent.respond(
            "What is section 3?",
            on_step=lambda s, m: events.append((s, m)),
        )
        # 1 completeness check + 1 answer generation = 2 LLM calls (0 for verification)
        self.assertEqual(len(llm.calls), 2)
        self.assertIn("Verification Notice", resp.answer)
        self.assertIn("४०४", resp.answer)
        self.assertIn("verify", [s for s, _ in events])

    def test_inactive_provisions_excluded_from_context_but_flagged_in_warning(self) -> None:
        chunks = [
            {
                "chunk_id": "c-active",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 3},
                "status": "active",
                "text": "सक्रिय दफा ३ को पाठ।",
            },
            {
                "chunk_id": "c-repealed",
                "act_source": "company_act_2053",
                "hierarchy": {"sec": 10},
                "status": "repealed",
                "text": "खारेज भएको दफा १० को पाठ।",
            },
        ]
        llm_rag = _FakeLLMClient(["दफा ३ अनुसार कम्पनी स्थापना हुन्छ।"])
        rag = RAGPipeline(
            embedder=_FakeEmbedder(),
            vector_store=_FakeVectorStore(chunks),
            llm_client=llm_rag,
            use_graph=False,
        )
        res = rag.answer("कम्पनी स्थापना")
        # Context sent to LLM must exclude the repealed chunk text
        self.assertIn("सक्रिय दफा ३ को पाठ", res["context"])
        self.assertNotIn("खारेज भएको दफा १० को पाठ", res["context"])
        # Temporal Warning must still flag the repealed provision
        self.assertIn("Temporal Warning", res["answer"])
        self.assertIn("repealed", res["answer"].lower())

        # Same behavior in LegalAgent._run_iterative_rag()
        llm_agent = _FakeLLMClient([
            '{"sufficient": true, "missing": "", "next_actions": []}',
            "दफा ३ अनुसार कम्पनी स्थापना हुन्छ।",
        ])
        rag_agent = RAGPipeline(
            embedder=_FakeEmbedder(),
            vector_store=_FakeVectorStore(chunks),
            llm_client=llm_agent,
            use_graph=False,
        )
        agent = LegalAgent(
            rag_pipeline=rag_agent,
            graph_store=None,
            llm_client=llm_agent,
            translate_backoff_sec=0.0,
        )
        resp = agent.respond("What does section 3 say?")
        self.assertNotIn("खारेज भएको दफा १० को पाठ", llm_agent.calls[-1][1])
        self.assertIn("Temporal Warning", resp.answer)

    def test_ignores_generic_rules_headings_and_accepts_verbatim_cross_references(self) -> None:
        chunks = [
            {
                "chunk_id": "c-132",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 132},
                "status": "active",
                "text": "दामासाही ऐन बमोजिम नियुक्त लिक्वीडेटरको प्रतिवेदन र दफा ८० अनुसार वार्षिक विवरण।",
            }
        ]
        answer = (
            "5. Conversion Rules (Private vs. Public)\n"
            "दामासाही ऐन र दफा ८० र दफा १३२ बमोजिम (कम्पनी ऐन, २०६३, दफा 132)।"
        )
        res = VerificationLayer().verify(answer, chunks=chunks)
        self.assertEqual(res.ungrounded_citations, [])
        self.assertNotIn("Verification Notice", res.answer)

    def test_subsection_citation_verification_and_eval_scoring(self) -> None:
        from src.evaluation.evaluate_legal_qa import score_eval_case

        chunks = [
            {
                "chunk_id": "sec43-sub4",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"sec": 43, "sub": 4},
                "status": "active",
                "text": "हस्तान्तरण गरी दिनेले खरिदकर्ताको सहीछाप भएको लिखत संलग्न गरी निवेदन दिन सक्नेछ।",
            }
        ]
        # Citing 43(3) when only 43(4) is retrieved must be flagged
        wrong = VerificationLayer().verify("दफा ४३(३) अनुसार बिक्रीकर्ताले निवेदन दिन सक्छ।", chunks=chunks)
        self.assertFalse(wrong.is_valid)
        self.assertIn("दफा ४३(३)", wrong.ungrounded_citations)

        # Citing 43(4) passes verification and eval scoring (both compact and comma-separated citation forms)
        good_answer = "कम्पनी ऐन, २०६३, दफा 43, उपदफा (4) अनुसार बिक्रीकर्ताले शेयरको दाखिल खारेज गराउन नियमावली बमोजिम निवेदन दिन सक्छ।"
        ok = VerificationLayer().verify(good_answer, chunks=chunks)
        self.assertTrue(ok.is_valid)
        self.assertEqual(ok.ungrounded_citations, [])

        scored = score_eval_case(
            {
                "id": "sec43_q2",
                "expected_section": 43,
                "expected_subsections": [4],
                "forbidden_subsections": [3],
            },
            good_answer,
            chunks,
        )
        self.assertTrue(scored["passed"])
        self.assertEqual(scored["cited_subs"], [4])

    def test_subsection_validation_without_sub_chunks_and_extended_patterns(self) -> None:
        verifier = VerificationLayer()

        # 1. Section summary chunk (no sub in hierarchy, no (3) definition in text)
        # Citing subsection 43(3) must STILL be flagged (not silently bypassed!)
        summary_only = [
            {
                "chunk_id": "sec43-summary",
                "act_source": "company_act_2063",
                "type": "section_summary",
                "hierarchy": {"sec": 43},
                "status": "active",
                "text": "दफा ४३ शेयर हस्तान्तरण सम्बन्धी सारांश।",
            }
        ]
        res_summary = verifier.verify(
            "subsection (3) of Section 43 र Sec. 43(3) अनुसार निवेदन दिनु पर्नेछ।",
            chunks=summary_only,
        )
        self.assertFalse(res_summary.is_valid)
        self.assertTrue(res_summary.ungrounded_citations)

        # 2. Section-level chunk containing (१) and (२) text + multi-subsection list "दफा ४३ को उपदफा (१) र (३)"
        full_sec = [
            {
                "chunk_id": "sec43-full",
                "act_source": "company_act_2063",
                "type": "section",
                "hierarchy": {"sec": 43},
                "status": "active",
                "text": "(१) शेयर हस्तान्तरण गर्न सकिनेछ।\n(२) निवेदन साथ लिखत संलग्न गर्नुपर्नेछ।",
            }
        ]
        res_valid = verifier.verify(
            "Sec. 43(1) र subsection (2) of Section 43 अनुसार निवेदन दिन सकिनेछ।",
            chunks=full_sec,
        )
        self.assertTrue(res_valid.is_valid)
        self.assertEqual(res_valid.ungrounded_citations, [])

        res_multi_sub = verifier.verify(
            "दफा ४३ को उपदफा (१) र (३) र subsections (1) and (3) of Section 43 अनुसार निवेदन दिनुपर्नेछ।",
            chunks=full_sec,
        )
        self.assertFalse(res_multi_sub.is_valid)
        self.assertTrue(any("3" in c or "३" in c for c in res_multi_sub.ungrounded_citations))

        res_unparen = verifier.verify(
            "Section 43, subsection 3 र दफा ४३ को उपदफा ३ अनुसार निवेदन दिनुपर्नेछ।",
            chunks=full_sec,
        )
        self.assertFalse(res_unparen.is_valid)
        self.assertTrue(any("3" in c or "३" in c for c in res_unparen.ungrounded_citations))

    def test_opt_in_claim_audit_flags_mismatch(self) -> None:
        chunks = [
            {
                "chunk_id": "sec43-sub4",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 43, "sub": 4},
                "status": "active",
                "text": "बिक्रीकर्ताले निवेदन दिन सक्ने व्यवस्था।",
            }
        ]
        fake_llm = _FakeLLMClient(["दफा ४३(३) को सट्टा दफा ४३(४) हुनुपर्छ।"])
        notice = VerificationLayer.audit_claims("दफा ४३(३) अनुसार...", chunks=chunks, llm_client=fake_llm)
        self.assertIsNotNone(notice)
        self.assertIn("Claim Verification Notice", notice or "")

    def test_claim_verification_enabled_by_default_and_fails_open_on_rate_limit(self) -> None:
        from unittest.mock import patch

        from src.config import Settings

        default_settings = Settings(_env_file=None)
        self.assertTrue(default_settings.ENABLE_CLAIM_VERIFICATION)

        chunks = [
            {
                "chunk_id": "sec43-sub4",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 43, "sub": 4},
                "status": "active",
                "text": "बिक्रीकर्ताले निवेदन दिन सक्ने व्यवस्था।",
            }
        ]

        # 1. HTTP 429 in-band error string from audit LLM must fail open (no false warning)
        rate_limited_helper = _FakeLLMClient([
            '[Error: LLM generation failed — HTTP 429: {"error":{"message":"TPM limit"}}]'
        ])
        self.assertIsNone(
            VerificationLayer.audit_claims("दफा ४३(४) अनुसार।", chunks=chunks, llm_client=rate_limited_helper)
        )

        # 2. Exception (e.g. IndexError / RuntimeError) must fail open cleanly
        empty_helper = _FakeLLMClient([])
        self.assertIsNone(
            VerificationLayer.audit_claims("दफा ४३(४) अनुसार।", chunks=chunks, llm_client=empty_helper)
        )

        # 3. RAGPipeline.answer() invokes audit_claims via helper_llm_client when ENABLE_CLAIM_VERIFICATION=True
        primary_llm = _FakeLLMClient(["दफा ४३(४) अनुसार निवेदन दिन सकिन्छ।"])
        helper_llm = _FakeLLMClient(["दफा ४३(३) को सट्टा दफा ४३(४) हुनुपर्छ।"])
        with patch("src.rag.rag_pipeline.get_settings", return_value=default_settings):
            rag = RAGPipeline(
                embedder=_FakeEmbedder(),
                vector_store=_FakeVectorStore(chunks),
                llm_client=primary_llm,
                helper_llm_client=helper_llm,
                use_graph=False,
            )
            res = rag.answer("दफा ४३(४) के भन्छ?")
        self.assertEqual(len(primary_llm.calls), 1)
        self.assertEqual(len(helper_llm.calls), 1)
        self.assertIn("Claim Verification Notice", res["answer"])
        self.assertFalse(res["verification"].is_valid)


class TestVerificationLayerRetrievalGrounding(unittest.TestCase):
    def test_legal_claims_without_supporting_retrieved_text_are_flagged(self) -> None:
        verifier = VerificationLayer()

        # 1. No retrieved context at all -> substantive legal claim must fail grounding
        res_empty = verifier.verify(
            "निजी कम्पनी दर्ता गर्न रु. १०,००० दस्तुर बुझाउनु पर्नेछ।",
            chunks=[],
            graph=[],
        )
        self.assertFalse(res_empty.is_valid)
        self.assertEqual(len(res_empty.ungrounded_claims), 1)
        self.assertIn("रु. १०,०००", res_empty.ungrounded_claims[0])

        # 2. Retrieved context has different duration/fee than claimed -> flagged
        chunks = [
            {
                "chunk_id": "c-5",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 5},
                "status": "active",
                "text": "निवेदन प्राप्त भएको १५ दिनभित्र कम्पनी रजिष्ट्रारको कार्यालयले दर्ता प्रमाणपत्र दिनेछ।",
            }
        ]
        res_mismatch = verifier.verify(
            "निवेदन प्राप्त भएको ३५ दिनभित्र कार्यालयले दर्ता प्रमाणपत्र दिनेछ।",
            chunks=chunks,
        )
        self.assertFalse(res_mismatch.is_valid)
        self.assertEqual(len(res_mismatch.ungrounded_claims), 1)

        # 3. Retrieved context supports the claim -> valid
        res_ok = verifier.verify(
            "निवेदन प्राप्त भएको १५ दिनभित्र कार्यालयले दर्ता प्रमाणपत्र दिनेछ।",
            chunks=chunks,
        )
        self.assertTrue(res_ok.is_valid)
        self.assertEqual(res_ok.ungrounded_claims, [])

    def test_mixed_supported_and_unsupported_claims_are_marked_explicitly(self) -> None:
        provisions = [
            {
                "chunk_id": "c-3",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 3, "sub": 1},
                "status": "active",
                "text": "कुनै व्यक्तिले एक्लै वा अन्य व्यक्तिसँग मिली कम्पनी संस्थापना गर्न सक्नेछ।",
            }
        ]
        answer = (
            "दफा ३(१) अनुसार कम्पनी संस्थापना गर्न सकिनेछ। "
            "कम्पनी दर्ता गर्दा Rs. 50,000 जरिवाना बुझाउनु पर्नेछ।"
        )
        res = VerificationLayer().verify(answer, chunks=provisions)
        self.assertFalse(res.is_valid)
        self.assertEqual(len(res.ungrounded_claims), 1)
        self.assertIn("Rs. 50,000", res.ungrounded_claims[0])
        self.assertIn("[Unverified]", res.answer)
        self.assertNotIn("संस्थापना गर्न सकिनेछ", res.ungrounded_claims[0])

        # Valid citation attached to fabricated ungrounded rule must also be flagged
        fabricated = VerificationLayer().verify(
            "दफा ३(१) अनुसार विदेशी नागरिकले सरकारी जग्गा निःशुल्क प्राप्त गर्नेछन्।",
            chunks=provisions,
        )
        self.assertFalse(fabricated.is_valid)
        self.assertEqual(len(fabricated.ungrounded_claims), 1)

        # Procedure graph step grounds fee/duration claim without vector chunks
        graph_ok = VerificationLayer().verify(
            "कम्पनी दर्ता गर्न रु. ५,००० दस्तुर लाग्नेछ।",
            chunks=[],
            graph=[
                {
                    "process_name": "कम्पनी दर्ता",
                    "steps": [{"action": "दर्ता शुल्क बुझाउने", "fees": ["रु. ५,०००"]}],
                }
            ],
        )
        self.assertTrue(graph_ok.is_valid)
        self.assertEqual(graph_ok.ungrounded_claims, [])

        # End-to-end via LegalAgent (0 extra LLM calls)
        llm = _FakeLLMClient([
            '{"sufficient": true, "missing": "", "next_actions": []}',
            answer,
        ])
        rag = RAGPipeline(
            embedder=_FakeEmbedder(),
            vector_store=_FakeVectorStore(provisions),
            llm_client=llm,
            use_graph=False,
        )
        agent = LegalAgent(
            rag_pipeline=rag,
            graph_store=None,
            llm_client=llm,
            translate_backoff_sec=0.0,
        )
        resp = agent.respond("कम्पनी संस्थापना?")
        self.assertIn("[Unverified]", resp.answer)
        self.assertIn("50,000", resp.answer)

    def test_clause_and_subclause_validation_flags_fabricated_clauses(self) -> None:
        provisions = [
            {
                "chunk_id": "c-5-1-a",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"sec": 5, "sub": 1, "clause": "क"},
                "status": "active",
                "text": "प्राइभेट कम्पनी दर्ता सम्बन्धी व्यवस्था।",
            },
            {
                "chunk_id": "c-5-1-b-1",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"sec": 5, "sub": 1, "clause": "ख", "sub_cl": "१"},
                "status": "active",
                "text": "पब्लिक कम्पनीको न्यूनतम शेयरधनी संख्या।",
            },
        ]
        verifier = VerificationLayer()
        ok = verifier.verify(
            "दफा ५ को उपदफा (१) को खण्ड (ख) को उपखण्ड (१) अनुसार न्यूनतम शेयरधनी हुनुपर्छ।",
            chunks=provisions,
        )
        self.assertTrue(ok.is_valid)
        self.assertEqual(ok.ungrounded_citations, [])

        bad_cl = verifier.verify(
            "दफा ५ को उपदफा (१) को खण्ड (घ) अनुसार न्यूनतम शेयरधनी हुनुपर्छ।",
            chunks=provisions,
        )
        self.assertFalse(bad_cl.is_valid)
        self.assertTrue(any("घ" in c for c in bad_cl.ungrounded_citations))

        bad_subcl = verifier.verify(
            "दफा ५(१) को खण्ड (ख) को उपखण्ड (३) अनुसार शेयरधनी चाहिन्छ।",
            chunks=provisions,
        )
        self.assertFalse(bad_subcl.is_valid)
        self.assertTrue(any("३" in c for c in bad_subcl.ungrounded_citations))

    def test_authority_category_mismatch_flags_directive_claimed_as_statutory(self) -> None:
        provisions = [
            {
                "chunk_id": "dir-4",
                "act_source": "company_nirdesika_2072",
                "act_title": "कम्पनी निर्देशिका, २०७२",
                "hierarchy": {"sec": 4},
                "authority_tier": 5,
                "source_type": "Directive",
                "requirement_category": "Administrative",
                "status": "active",
                "text": "कम्पनी दर्ता गर्दा अनलाइन फाराम र पासपोर्ट साइजको फोटो अपलोड गर्नुपर्नेछ।",
            }
        ]
        verifier = VerificationLayer()
        bad = verifier.verify(
            "कम्पनी निर्देशिका, २०७२ को दफा ४ अनुसार फोटो अपलोड गर्नु Statutory ऐनद्वारा अनिवार्य व्यवस्था हो।",
            chunks=provisions,
        )
        self.assertFalse(bad.is_valid)
        self.assertTrue(bad.authority_mismatches)
        self.assertTrue(any("Authority" in w or "Administrative" in w for w in bad.warnings))

    def test_conditionality_warning_when_proviso_omitted(self) -> None:
        provisions = [
            {
                "chunk_id": "c-6-1",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"sec": 6, "sub": 1},
                "provisos": ["तर विदेशी कम्पनीको हकमा पूर्व स्वीकृति लिनु पर्नेछ।"],
                "status": "active",
                "text": "कम्पनीले शेयर जारी गर्न सक्नेछ।",
            }
        ]
        verifier = VerificationLayer()
        bad = verifier.verify(
            "दफा ६(१) अनुसार कम्पनीले शेयर जारी गर्न सक्नेछ। Conditionality: Mandatory. Exception: None.",
            chunks=provisions,
        )
        self.assertFalse(bad.is_valid)
        self.assertTrue(bad.conditionality_warnings)

        ok = verifier.verify(
            "दफा ६(१) अनुसार कम्पनीले शेयर जारी गर्न सक्नेछ, तर विदेशी कम्पनीको हकमा पूर्व स्वीकृति लिनु पर्नेछ। Conditionality: Conditional.",
            chunks=provisions,
        )
        self.assertTrue(ok.is_valid)
        self.assertEqual(ok.conditionality_warnings, [])

    def test_ten_field_markdown_table_grounding_citations_and_conditionality(self) -> None:
        provisions = [
            {
                "chunk_id": "act-43-1-a",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "authority_tier": 2,
                "requirement_category": "Statutory",
                "hierarchy": {"sec": 43, "sub": 1, "clause": "क"},
                "provisos": ["तर धितोपत्र कानूनले नचाहिने भनेमा लिखत आवश्यक पर्दैन।"],
                "amendment_note": "दोश्रो संशोधनद्वारा संशोधित",
                "status": "active",
                "text": "शेयर हस्तान्तरण गर्दा निवेदन र शुल्क पेश गर्नुपर्नेछ।",
            }
        ]
        verifier = VerificationLayer()
        good_table = (
            "कम्पनी ऐन, २०६३ अनुसार शेयर दाखिल खारेज गर्दा निवेदन दिनुपर्छ।\n\n"
            "| Requirement | Legal source | Section | Subsection | Clause | Applicability | Conditionality | Exception | Source verification | Interpretation |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| निवेदन र शुल्क पेश गर्ने | कम्पनी ऐन, २०६३ | ४३ | १ | क | शेयर खरिदकर्ता | Conditional | तर धितोपत्र कानूनले नचाहिने भनेमा लिखत आवश्यक पर्दैन | Verified | सामान्यतया लिखत चाहिन्छ |\n"
        )
        res_ok = verifier.verify(good_table, chunks=provisions)
        self.assertTrue(res_ok.is_valid, f"Unexpected warnings: {res_ok.warnings}")
        self.assertEqual(res_ok.ungrounded_claims, [])
        self.assertEqual(res_ok.ungrounded_citations, [])
        self.assertEqual(res_ok.conditionality_warnings, [])

        bad_table_cite = (
            "| Requirement | Legal source | Section | Subsection | Clause | Applicability | Conditionality | Exception | Source verification | Interpretation |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| शुल्क पेश गर्ने | कम्पनी ऐन, २०६३ | ४३ | ९ | क | खरिदकर्ता | Mandatory | None | Verified | गलत उपदफा |\n"
        )
        res_bad = verifier.verify(bad_table_cite, chunks=provisions)
        self.assertFalse(res_bad.is_valid)
        self.assertTrue(res_bad.ungrounded_citations)
        self.assertTrue(res_bad.conditionality_warnings)

    def test_clause_mismatch_under_wrong_subsection_and_mixed_authority_and_conflict(self) -> None:
        provisions = [
            {
                "chunk_id": "act-5-1-a",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "authority_tier": 2,
                "requirement_category": "Statutory",
                "hierarchy": {"sec": 5, "sub": 1, "clause": "क"},
                "status": "active",
                "text": "प्राइभेट कम्पनी दर्ता दस्तुर रु. १,००० लाग्नेछ।",
            },
            {
                "chunk_id": "dir-4",
                "act_source": "company_nirdesika_2072",
                "act_title": "कम्पनी निर्देशिका, २०७२",
                "authority_tier": 5,
                "requirement_category": "Administrative",
                "hierarchy": {"sec": 4},
                "status": "active",
                "text": "अनलाइन फाराम दस्तुर रु. २,००० पेश गर्नुपर्नेछ।",
            },
        ]
        verifier = VerificationLayer()
        wrong_sub = verifier.verify(
            "दफा ५ को उपदफा (२) को खण्ड (क) अनुसार दस्तुर लाग्नेछ।",
            chunks=provisions,
        )
        self.assertFalse(wrong_sub.is_valid)
        self.assertTrue(wrong_sub.ungrounded_citations)

        mixed_bad = verifier.verify(
            "कम्पनी निर्देशिका, २०७२ को दफा ४ अनुसार रु. २,००० शुल्क बुझाउनु Statutory ऐनद्वारा अनिवार्य व्यवस्था हो।",
            chunks=provisions,
        )
        self.assertFalse(mixed_bad.is_valid)
        self.assertTrue(mixed_bad.authority_mismatches)
        self.assertTrue(mixed_bad.conflicts)

    def test_upadafa_not_parsed_as_dafa_and_inline_clause_grounded(self) -> None:
        provisions = [
            {
                "chunk_id": "act-4-2",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "authority_tier": 2,
                "requirement_category": "Statutory",
                "hierarchy": {"sec": 4, "sub": 2},
                "status": "active",
                "text": "उपदफा (१) बमोजिम निवेदकले विद्युतीय माध्यमबाट देहायका लिखत पेश गर्नुपर्नेछ।",
            },
            {
                "chunk_id": "act-4-2-jha",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "authority_tier": 2,
                "requirement_category": "Statutory",
                "hierarchy": {"sec": 4, "sub": 2, "clause": "ज"},
                "status": "active",
                "text": "विदेशी व्यक्ति संस्थापक भएमा प्रमाणित गर्ने लिखत, (झ) विदेशी कम्पनी संस्थापक भएमा दर्ता प्रमाणपत्र।",
            },
        ]
        verifier = VerificationLayer()
        answer = (
            "| Requirement | Legal source | Section | Subsection | Clause | Applicability | Conditionality | Exception | Source verification | Interpretation |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| Foreign Company Incorporation Docs | कम्पनी ऐन, २०६३ | 4 | 2 | (झ) | Foreign companies | Conditional | Only for foreign companies | Verified | Statutory requirement |\n\n"
            "**Electronic Submission:** All documents must be uploaded via the electronic computer system (कम्पनी ऐन, २०६३, दफा 4, उपदफा 2)."
        )
        res = verifier.verify(answer, chunks=provisions)
        self.assertNotIn("दफा 2", res.ungrounded_citations)
        self.assertNotIn("दफा 4 खण्ड (झ)", res.ungrounded_citations)
        self.assertEqual(res.ungrounded_citations, [])

    def test_deduplicates_citation_warnings_and_skips_meta_and_table_exceptions(self) -> None:
        provisions = [
            {
                "chunk_id": "act-4-1",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "authority_tier": 2,
                "requirement_category": "Statutory",
                "hierarchy": {"sec": 4, "sub": 1},
                "provisos": ["तर एकल शेयरधनी भएको कम्पनीको हकमा नियमावली पेश गर्न आवश्यक छैन।"],
                "status": "active",
                "text": "दफा ३ बमोजिम कम्पनी संस्थापना गर्न चाहने व्यक्तिले निवेदन दिनुपर्नेछ।",
            },
        ]
        verifier = VerificationLayer()
        answer = (
            "| Requirement | Legal source | Section | Subsection | Clause | Applicability | Conditionality | Exception | Source verification | Interpretation |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| MOA | कम्पनी ऐन, २०६३ | 4 | 2 | (क) | All private companies | Mandatory | None | Verified | Statutory requirement |\n"
            "| AOA | कम्पनी ऐन, २०६३ | 4 | 2 | (ख) | All private companies | Mandatory | Single-shareholder exception | Verified | Statutory requirement |\n\n"
            "**Source Verification:** Regarding the specific list of documents, the provided text from the *Company Act, 2063* is sufficient. The `[Retrieval Gap]` is noted."
        )
        res = verifier.verify(answer, chunks=provisions)
        self.assertFalse(res.is_valid)
        self.assertEqual(res.conditionality_warnings, [])
        # Detailed field retains ungrounded claims for evaluation/debugging
        self.assertTrue(res.ungrounded_claims)
        # User-facing warnings should NOT repeat per-row Unsupported Claim lines for citations
        # already reported in Verification Notice, nor flag the Source Verification meta-note.
        unsupported_lines = [w for w in res.warnings if "Unsupported Claim [Unverified]" in w]
        self.assertEqual(unsupported_lines, [])
        notice_lines = [w for w in res.warnings if "Verification Notice:" in w]
        self.assertEqual(len(notice_lines), 1)
        self.assertNotIn("दफा 2", notice_lines[0])

    def test_verbatim_section_summary_grounds_present_markers_only(self) -> None:
        summary_chunk = [
            {
                "chunk_id": "company_act_2063-2063-ch2-sec4-summary",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "type": "section_summary",
                "authority_tier": 2,
                "requirement_category": "Statutory",
                "hierarchy": {"sec": 4},
                "status": "active",
                "text": (
                    "4. कम्पनी संस्थापनाको लागि निवेदन दिनु पर्ने\n"
                    "(1) प्रस्तावित नाम स्वीकृतिको लागि निवेदन दिनु पर्नेछ।\n"
                    "(2) देहायका कागजात विद्युतीय माध्यमबाट अपलोड गर्नु पर्नेछ:-\n"
                    "(2)(क) प्रस्तावित कम्पनीको प्रबन्धपत्र,\n"
                    "(2)(ख) प्रस्तावित कम्पनीको नियमावली,\n"
                    "(2)(ज) नागरिकता प्रमाणित लिखत, (झ) विदेशी कम्पनीको संस्थापनाको प्रमाणपत्र।\n"
                    "(3) एकल शेयरधनी भएको कम्पनीको हकमा नियमावली पेश गर्न आवश्यक छैन।"
                ),
            }
        ]
        verifier = VerificationLayer()
        good = (
            "| Requirement | Legal source | Section | Subsection | Clause | Applicability | Conditionality | Exception | Source verification | Interpretation |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| Memorandum of Association | कम्पनी ऐन, २०६३ | 4 | (2) | (क) | All | Mandatory | None | Verified | Statutory requirement |\n"
            "| Articles of Association | कम्पनी ऐन, २०६३ | 4 | (2) | (ख) | All | Mandatory | Single-shareholder exception | Verified | Statutory requirement |\n"
            "| Foreign entity incorporation | कम्पनी ऐन, २०६३ | 4 | (2) | (झ) | Foreign entities | Conditional | None | Verified | Statutory requirement |\n\n"
            "Electronic submission per (कम्पनी ऐन, २०६३, दफा 4, उपदफा (2)). "
            "Single shareholder exception per (कम्पनी ऐन, २०६३, दफा 4, उपदफा (3))."
        )
        res_ok = verifier.verify(good, chunks=summary_chunk)
        self.assertEqual(res_ok.ungrounded_citations, [])
        self.assertEqual(res_ok.conditionality_warnings, [])

        bad = verifier.verify(
            "कम्पनी ऐन, २०६३, दफा 4, उपदफा (9) र दफा 4, उपदफा (2) खण्ड (ट) अनुसार निवेदन दिनुपर्छ।",
            chunks=summary_chunk,
        )
        self.assertFalse(bad.is_valid)
        self.assertIn("दफा 4(9)", bad.ungrounded_citations)
        self.assertIn("दफा 4 खण्ड (ट)", bad.ungrounded_citations)


if __name__ == "__main__":
    unittest.main()
