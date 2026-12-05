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


if __name__ == "__main__":
    unittest.main()
