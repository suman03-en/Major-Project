import unittest
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import numpy as np

from src.embedding.vector_store import QdrantVectorStore
from src.rag.rag_pipeline import RAGPipeline


class FakeEmbedder:
    def embed_texts(self, texts: list[str]) -> dict[str, Any]:
        return {
            "dense_vecs": np.zeros((len(texts), 4), dtype=np.float32),
            "lexical_weights": [{"1": 0.5} for _ in texts],
        }


class FakeVectorStore:
    def __init__(self, results: list[dict[str, Any]]) -> None:
        self._results = results

    def search(self, **kwargs: Any) -> list[dict[str, Any]]:
        return self._results[: kwargs.get("top_k", 5)]


class FakeGraphStore:
    def find_relevant_processes(
        self, query: str, chunks: list[dict[str, Any]], max_processes: int = 3
    ) -> list[dict[str, Any]]:
        return [
            {
                "process_name": "कम्पनी दर्ता",
                "steps": [
                    {
                        "step_number": 1,
                        "action": "अनलाइन आवेदन दिनुहोस्",
                        "office": "कम्पनी रजिष्ट्रारको कार्यालय",
                        "duration": "७ दिन",
                        "documents": ["प्रबन्धपत्र"],
                        "fees": ["रु. १,०००"],
                    }
                ],
                "documents": ["प्रबन्धपत्र"],
                "offices": ["कम्पनी रजिष्ट्रारको कार्यालय"],
            }
        ]

    def close(self) -> None:
        pass


class FakeLLMClient:
    model = "fake-model"

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float | None = None,
    ) -> str:
        return f"MOCK_ANSWER: {len(user_message)} chars"

    def stream(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float | None = None,
    ) -> Iterator[str]:
        yield "MOCK_"
        yield "STREAM"


class TestRAGPipelineSeams(unittest.TestCase):
    def test_answer_uses_injected_adapters(self) -> None:
        fake_chunks = [
            {
                "score": 0.9,
                "chunk_id": "company_act-2063-sec3-sub1",
                "act_source": "company_act",
                "type": "subsection",
                "hierarchy": {"sec": 3, "sec_title": "संस्थापना", "sub": 1},
                "text": "कुनै व्यक्तिले कम्पनी संस्थापना गर्न सक्नेछ।",
            },
            {
                "score": 0.8,
                "chunk_id": "stub",
                "act_source": "company_act",
                "type": "section",
                "hierarchy": {},
                "text": "छोटो",  # Should be filtered out (< MIN_CHUNK_TEXT_LEN)
            },
        ]

        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore(fake_chunks),  # type: ignore[arg-type]
            graph_store=FakeGraphStore(),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=True,
            use_reranker=False,
        )

        result = rag.answer("कम्पनी दर्ता कसरी गर्ने?")
        self.assertTrue(result["answer"].startswith("MOCK_ANSWER:"))
        self.assertEqual(len(result["chunks"]), 1)
        self.assertEqual(len(result["graph"]), 1)
        self.assertEqual(result["graph"][0]["process_name"], "कम्पनी दर्ता")

    def test_vector_store_upsert_chunks_in_memory(self) -> None:
        store = QdrantVectorStore(url=":memory:", collection_name="test_col", vector_dim=4)
        store.ensure_collection()
        chunks = [
            {
                "id": "act-1-sec1",
                "type": "section",
                "hierarchy": {"sec": 1},
                "text": "परीक्षण पाठ यहाँ छ।",
            }
        ]
        count = store.upsert_chunks(
            chunks=chunks,
            dense_vecs=np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32),
            sparse_vecs=[{"10": 0.75}],
            act_source="test_act",
        )
        self.assertEqual(count, 1)
        info = store.get_collection_info()
        self.assertEqual(info["points_count"], 1)

    def test_vector_store_preserves_and_filters_authority_and_subclause_payloads(self) -> None:
        from src.extraction.formatter import RegexFormatter

        store = QdrantVectorStore(url=":memory:", collection_name="test_auth_col", vector_dim=4)
        store.ensure_collection()

        act_dataset = RegexFormatter(
            {"title": "कम्पनी ऐन, २०६३", "bs_year": 2063}, "company_act_2063"
        ).process_text(
            "परिच्छेद १\nदर्ता\n१०. अयोग्यताः (१) अयोग्य व्यक्ति:\n"
            "(क) उमेर नपुगेको,\n"
            "तर,-\n"
            "(१) प्राइभेट कम्पनीमा सञ्चालक हुन सक्नेछ।\n"
        )
        dir_dataset = RegexFormatter(
            {"title": "कम्पनी निर्देशिका, २०७२", "bs_year": 2072, "type": "procedure"},
            "company_nirdesika_2072",
        ).process_text(
            "परिच्छेद १\nप्रक्रिया\n१. निवेदनः (१) निवेदन अनलाइन पेश गर्नु पर्नेछ।\n"
        )

        act_subcl = next(c for c in act_dataset["chunks"] if c["type"] == "sub_clause")
        dir_sub = next(c for c in dir_dataset["chunks"] if c["type"] == "subsection")

        store.upsert_chunks(
            chunks=[act_subcl],
            dense_vecs=np.array([[0.9, 0.1, 0.0, 0.0]], dtype=np.float32),
            sparse_vecs=[{"1": 0.9}],
            act_source="company_act_2063",
        )
        store.upsert_chunks(
            chunks=[dir_sub],
            dense_vecs=np.array([[0.85, 0.15, 0.0, 0.0]], dtype=np.float32),
            sparse_vecs=[{"1": 0.8}],
            act_source="company_nirdesika_2072",
        )

        hits = store.search(
            query_dense=[0.9, 0.1, 0.0, 0.0],
            query_sparse={"1": 0.9},
            search_type="dense",
            top_k=5,
            authority_tiers=[2],
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["authority_tier"], 2)
        self.assertEqual(hits[0]["requirement_category"], "Statutory")
        self.assertEqual(hits[0]["hierarchy"]["sub_cl"], 1)

        admin_hits = store.search(
            query_dense=[0.9, 0.1, 0.0, 0.0],
            query_sparse={"1": 0.9},
            search_type="dense",
            top_k=5,
            requirement_category="Administrative",
        )
        self.assertEqual(len(admin_hits), 1)
        self.assertEqual(admin_hits[0]["authority_tier"], 5)
        self.assertEqual(admin_hits[0]["source_type"], "directive")

    def test_relevance_gate_skips_llm_when_reranker_score_low(self) -> None:
        fake_chunks = [
            {
                "score": 0.03,
                "chunk_id": "low-score-chunk",
                "act_source": "company_act",
                "type": "subsection",
                "hierarchy": {"sec": 1},
                "text": "यो असम्बन्धित पाठ हो जुन सन्दर्भमा मिल्दैन।",
            }
        ]

        class FakeReranker:
            def rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
                return candidates[:top_k]

        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore(fake_chunks),  # type: ignore[arg-type]
            reranker=FakeReranker(),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
            use_reranker=True,
        )

        result = rag.answer("what is public company in nepal", response_language="en")
        self.assertEqual(result["chunks"], [])
        self.assertNotIn("MOCK_ANSWER:", result["answer"])
        self.assertIn("could not find sufficient", result["answer"])

    def test_graph_match_bypasses_low_reranker_score_gate(self) -> None:
        fake_chunks = [
            {
                "score": 0.03,
                "chunk_id": "indirect-chunk",
                "act_source": "company_act",
                "type": "subsection",
                "hierarchy": {"sec": 4, "sub": 1},
                "text": "पब्लिक कम्पनी संस्थापनाको लागि निवेदन दिनुपर्नेछ।",
            }
        ]

        class FakeReranker:
            def rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
                return candidates[:top_k]

        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore(fake_chunks),  # type: ignore[arg-type]
            graph_store=FakeGraphStore(),  # type: ignore[arg-type]
            reranker=FakeReranker(),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=True,
            use_reranker=True,
        )

        result = rag.answer("nepal ma public company register garne tarika kk hun")
        self.assertTrue(result["answer"].startswith("MOCK_ANSWER:"))
        self.assertEqual(len(result["graph"]), 1)

    def test_estimate_tokens_weights_devanagari_higher_than_ascii(self) -> None:
        from src.rag.rag_pipeline import estimate_tokens

        nepali = "कम्पनी ऐन २०६३ को दफा ३ बमोजिम संस्थापना गर्न सकिनेछ।"
        english = "a" * len(nepali)
        self.assertGreater(estimate_tokens(nepali), estimate_tokens(english) * 2)

    def test_assemble_context_caps_section_siblings_and_prioritizes_primary(self) -> None:
        from types import SimpleNamespace

        primary_chunks = [
            {
                "score": 0.95,
                "chunk_id": "act-sec43-sub1",
                "act_source": "company_act_2063",
                "type": "subsection",
                "hierarchy": {"ch": 3, "sec": 43, "sub": 1},
                "text": "प्राथमिक दफा ४३ उपदफा १ को मुख्य व्यवस्था यहाँ छ।",
            },
            {
                "score": 0.90,
                "chunk_id": "act-sec99-sub1",
                "act_source": "company_act_2063",
                "type": "subsection",
                "hierarchy": {"ch": 5, "sec": 99, "sub": 1},
                "text": "दोस्रो प्राथमिक दफा ९९ को मुख्य व्यवस्था यहाँ छ।",
            },
        ]
        sibling_payloads = [
            SimpleNamespace(
                payload={
                    "chunk_id": f"act-sec43-sib{i}",
                    "act_source": "company_act_2063",
                    "type": "subsection",
                    "hierarchy": {"ch": 3, "sec": 43, "sub": i + 2},
                    "text": f"दफा ४३ को अतिरिक्त उपदफा {i + 2} को पाठ।",
                }
            )
            for i in range(6)
        ]

        class FakeScrollVectorStore(FakeVectorStore):
            def __init__(self, results):
                super().__init__(results)
                self.collection_name = "nepali_legal_chunks"
                self.client = self

            def scroll(self, scroll_filter=None, **kwargs):
                must = getattr(scroll_filter, "must", []) or []
                sec_vals = [c.match.value for c in must if c.key == "hierarchy.sec"]
                if sec_vals and sec_vals[0] != 43:
                    return [], None
                return sibling_payloads, None

        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeScrollVectorStore(primary_chunks),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
            max_context_tokens=3500,
            max_siblings_per_section=2,
        )

        ctx = rag.assemble_context("दफा ४३ र ९९ के भन्छ?", primary_chunks, [])
        self.assertIn("प्राथमिक दफा ४३ उपदफा १", ctx)
        self.assertIn("दोस्रो प्राथमिक दफा ९९", ctx)
        self.assertIn("📌 उद्धृत गर्नुहोस्:", ctx)
        included_siblings = [i for i in range(6) if f"अतिरिक्त उपदफा {i + 2}" in ctx]
        self.assertLessEqual(len(included_siblings), 2)

    def test_assemble_context_enforces_token_budget_on_dense_devanagari(self) -> None:
        from src.rag.rag_pipeline import estimate_tokens

        big_chunks = [
            {
                "score": 0.9 - i * 0.1,
                "chunk_id": f"c-{i}",
                "act_source": "company_act_2063",
                "type": "section",
                "hierarchy": {"sec": i + 1},
                "text": ("कम्पनी दर्ता र सञ्चालन सम्बन्धी विस्तृत कानूनी व्यवस्था " * 25),
                "explanations": ["लामो स्पष्टीकरण विवरण " * 15],
            }
            for i in range(6)
        ]
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore(big_chunks),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
            max_context_tokens=900,
            max_siblings_per_section=2,
        )

        ctx = rag.assemble_context("कम्पनी दर्ता", big_chunks, [])
        self.assertLessEqual(estimate_tokens(ctx), 950)
        self.assertIn("दफा 1", ctx)
        self.assertNotIn("दफा 6", ctx)

    def test_assemble_context_omits_duplicate_procedure_rollups(self) -> None:
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore([]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
        )
        graph = [
            {
                "process_name": "कम्पनी दर्ता",
                "steps": [
                    {
                        "step_number": 1,
                        "action": "अनलाइन आवेदन दिनुहोस्",
                        "office": "कम्पनी रजिष्ट्रारको कार्यालय",
                        "documents": ["प्रबन्धपत्र"],
                        "fees": ["रु. १,०००"],
                    }
                ],
                "documents": ["प्रबन्धपत्र"],
                "offices": ["कम्पनी रजिष्ट्रारको कार्यालय"],
            }
        ]
        ctx = rag.assemble_context("कम्पनी दर्ता", [], graph)
        self.assertIn("कम्पनी रजिष्ट्रारको कार्यालय", ctx)
        self.assertIn("प्रबन्धपत्र", ctx)
        self.assertNotIn("सम्पूर्ण आवश्यक कागजातहरू", ctx)
        self.assertNotIn("सम्बन्धित कार्यालयहरू", ctx)

    def test_answer_and_stream_return_clean_message_on_rate_limit(self) -> None:
        class RateLimitedLLMClient(FakeLLMClient):
            def generate(self, system_prompt: str, user_message: str, temperature=None) -> str:
                return '[Error: LLM generation failed — HTTP 429: {"error":{"message":"TPM limit"}}]'

            def stream(self, system_prompt: str, user_message: str, temperature=None):
                yield '\n[Error: streaming failed — HTTP 429: {"error":{"message":"TPM limit"}}]'

        fake_chunks = [
            {
                "score": 0.9,
                "chunk_id": "c-1",
                "act_source": "company_act",
                "type": "subsection",
                "hierarchy": {"sec": 3, "sub": 1},
                "text": "कुनै व्यक्तिले कम्पनी संस्थापना गर्न सक्नेछ।",
            }
        ]
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore(fake_chunks),  # type: ignore[arg-type]
            llm_client=RateLimitedLLMClient(),
            use_graph=False,
        )
        res = rag.answer("What is section 3?", response_language="en")
        self.assertNotIn("[Error:", res["answer"])
        self.assertIn("rate", res["answer"].lower())

        streamed = "".join(rag.answer_stream("दफा ३ के हो?", response_language="ne"))
        self.assertNotIn("[Error:", streamed)
        self.assertIn("मिनेट", streamed)

        res_inferred_en = rag.answer("What is section 3?")
        self.assertIn("rate", res_inferred_en["answer"].lower())

    def test_assemble_context_truncates_oversized_first_procedure_and_stops_sibling_scroll(self) -> None:
        from src.rag.rag_pipeline import estimate_tokens

        scroll_calls = 0

        class CountingVectorStore(FakeVectorStore):
            def __init__(self, results):
                super().__init__(results)
                self.collection_name = "nepali_legal_chunks"
                self.client = self

            def scroll(self, **kwargs):
                nonlocal scroll_calls
                scroll_calls += 1
                return [], None

        big_proc = [
            {
                "process_name": "लामो प्रक्रिया",
                "steps": [
                    {
                        "step_number": i,
                        "action": "कम्पनी दर्ताको लागि अनलाइन फारम भर्नुहोस् र आवश्यक कागजात पेश गर्नुहोस्।",
                        "office": "कम्पनी रजिष्ट्रारको कार्यालय",
                    }
                    for i in range(1, 15)
                ],
            }
        ]
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=CountingVectorStore([]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
            max_context_tokens=200,
            max_siblings_per_section=2,
        )
        ctx = rag.assemble_context("कम्पनी दर्ता?", [], big_proc)
        self.assertLessEqual(estimate_tokens(ctx), 220)

        tight_chunks = [
            {
                "score": 0.9,
                "chunk_id": f"c-{i}",
                "act_source": "company_act_2063",
                "type": "subsection",
                "hierarchy": {"ch": 1, "sec": i + 1, "sub": 1},
                "text": "कम्पनी संस्थापना सम्बन्धी व्यवस्था " * 12,
            }
            for i in range(3)
        ]
        rag2 = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=CountingVectorStore(tight_chunks),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
            max_context_tokens=300,
            max_siblings_per_section=2,
        )
        rag2.assemble_context("कम्पनी", tight_chunks, [])
        self.assertEqual(scroll_calls, 0)

    def test_assemble_context_includes_bounded_conversation_history(self) -> None:
        from src.rag.rag_pipeline import estimate_tokens

        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore([]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
            max_context_tokens=400,
        )
        history = [
            {"role": "user", "content": "पहिलो पुरानो प्रश्न " * 20},
            {"role": "assistant", "content": "पहिलो पुरानो जवाफ " * 20},
            {"role": "user", "content": "दफा ४३ के भन्छ?"},
            {"role": "assistant", "content": "दफा ४३ मा कम्पनी दर्ता व्यवस्था छ।"},
        ]
        ctx = rag.assemble_context(
            "त्यसको दस्तुर कति हो?",
            [],
            [],
            conversation_history=history,
        )
        self.assertIn("दफा ४३ मा कम्पनी दर्ता व्यवस्था छ।", ctx)
        self.assertLessEqual(estimate_tokens(ctx), 420)

    def test_format_citations_deduplicates_and_formats_readable_labels(self) -> None:
        from src.rag.rag_pipeline import RAG_SYSTEM_PROMPT

        self.assertIn("inline", RAG_SYSTEM_PROMPT.lower())
        self.assertNotIn('end with a "स्रोत"', RAG_SYSTEM_PROMPT)

        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore([]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
        )
        chunks = [
            {
                "chunk_id": "c1",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 3, "sub": 1},
                "text": "कम्पनी संस्थापना सम्बन्धी व्यवस्था।",
                "status": "active",
            },
            {
                "chunk_id": "c1-dup",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 3, "sub": 1},
                "text": "कम्पनी संस्थापना सम्बन्धी व्यवस्था।",
                "status": "active",
            },
        ]
        citations = rag.format_citations(chunks)
        self.assertEqual(len(citations), 1)
        self.assertIn("दफा 3", citations[0]["label"])
        self.assertEqual(citations[0]["status"], "active")
        self.assertIn("कम्पनी संस्थापना", citations[0]["excerpt"])

    def test_format_citations_filters_to_only_used_sources_in_answer(self) -> None:
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore([]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
        )
        chunks = [
            {
                "chunk_id": "c1",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 3, "sub": 1},
                "text": "कम्पनी संस्थापना सम्बन्धी व्यवस्था।",
                "status": "active",
            },
            {
                "chunk_id": "c2",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 43},
                "text": "अर्को दफाको व्यवस्था।",
                "status": "active",
            },
            {
                "chunk_id": "c3",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 99},
                "text": "असम्बन्धित दफा।",
                "status": "active",
            },
        ]
        answer = "कम्पनी ऐन, २०६३, दफा ३(१) अनुसार कम्पनी संस्थापना गर्न सकिन्छ।"
        citations = rag.format_citations(chunks, answer=answer)
        self.assertEqual(len(citations), 1)
        self.assertIn("दफा 3", citations[0]["label"])

        no_cite_answer = "उपलब्ध सन्दर्भमा यस प्रश्नको पर्याप्त जानकारी छैन।"
        self.assertEqual(rag.format_citations(chunks, answer=no_cite_answer), [])

    def test_retrieve_chunks_prepends_exact_section_and_bypasses_reranker_drop(self) -> None:
        from unittest.mock import MagicMock

        vec_chunk = {
            "chunk_id": "c-15",
            "act_source": "company_act_2063",
            "hierarchy": {"sec": 15},
            "text": "दफा १५ को पाठ।",
            "score": 0.5,
        }
        sec43_chunk = {
            "chunk_id": "c-43",
            "act_source": "company_act_2063",
            "hierarchy": {"sec": 43},
            "text": "शेयर दाखिल खारेज सम्बन्धी व्यवस्था।",
            "score": 0.01,
        }
        fake_reranker = MagicMock()
        # Simulate cross-encoder dropping sec43 because of English vs Nepali mismatch
        fake_reranker.rerank.return_value = [vec_chunk]

        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore([vec_chunk]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            reranker=fake_reranker,
            use_graph=False,
        )
        rag.fetch_section = MagicMock(return_value=[sec43_chunk])  # type: ignore[method-assign]

        results = rag.retrieve_chunks("What does Section 43 of the Companies Act say?", top_k=5)
        self.assertEqual(results[0]["chunk_id"], "c-43")
        self.assertGreaterEqual(results[0]["score"], 1.0)
        rag.fetch_section.assert_called()

    def test_answer_passes_low_temperature_and_strict_grounding_prompt(self) -> None:
        from unittest.mock import MagicMock

        from src.rag.rag_pipeline import RAG_SYSTEM_PROMPT

        self.assertIn("verbatim", RAG_SYSTEM_PROMPT.lower())
        llm = MagicMock()
        llm.generate.return_value = "दफा ३ अनुसार।"
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore([  # type: ignore[arg-type]
                {"chunk_id": "c-3", "act_source": "company_act_2063", "hierarchy": {"sec": 3}, "text": "कम्पनी संस्थापना।", "score": 0.9}
            ]),
            llm_client=llm,
            use_graph=False,
        )
        rag.answer("दफा ३ के भन्छ?")
        self.assertEqual(llm.generate.call_args_list[0].kwargs.get("temperature"), 0.1)

    def test_assemble_context_skips_section_summary_when_child_provision_present(self) -> None:
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore([]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
            use_reranker=False,
            max_siblings_per_section=0,
        )
        chunks = [
            {
                "chunk_id": "company_act-2063-ch2-sec10-summary",
                "act_source": "company_act",
                "type": "section_summary",
                "hierarchy": {"ch": 2, "sec": 10, "sec_title": "विशेष व्यवस्था"},
                "text": "SUM10_UNIQUE_TEXT",
                "score": 0.95,
            },
            {
                "chunk_id": "company_act-2063-ch2-sec10-sub1",
                "act_source": "company_act",
                "type": "subsection",
                "hierarchy": {"ch": 2, "sec": 10, "sub": 1},
                "text": "SUB10_UNIQUE_TEXT",
                "score": 0.90,
            },
            {
                "chunk_id": "company_act-2063-ch2-sec11-summary",
                "act_source": "company_act",
                "type": "section_summary",
                "hierarchy": {"ch": 2, "sec": 11, "sec_title": "अन्य व्यवस्था"},
                "text": "SUM11_UNIQUE_TEXT",
                "score": 0.85,
            },
        ]
        ctx = rag.assemble_context("दफा १० र ११ के भन्छ?", chunks, [])
        self.assertNotIn("SUM10_UNIQUE_TEXT", ctx)
        self.assertIn("SUB10_UNIQUE_TEXT", ctx)
        self.assertIn("SUM11_UNIQUE_TEXT", ctx)

    def test_assemble_context_defaults_to_one_sibling_and_caps_at_top_two_sections(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        from src.config import Settings

        default_settings = Settings(_env_file=None)
        self.assertEqual(default_settings.MAX_SIBLINGS_PER_SECTION, 3)

        scrolled_sections: list[int] = []

        class ThreeSectionScrollStore(FakeVectorStore):
            def __init__(self, results):
                super().__init__(results)
                self.collection_name = "nepali_legal_chunks"
                self.client = self

            def scroll(self, scroll_filter=None, **kwargs):
                must = getattr(scroll_filter, "must", []) or []
                sec_vals = [c.match.value for c in must if c.key == "hierarchy.sec"]
                sec = sec_vals[0] if sec_vals else None
                if sec is not None:
                    scrolled_sections.append(sec)
                return [
                    SimpleNamespace(
                        payload={
                            "chunk_id": f"sib-{sec}-a",
                            "act_source": "company_act_2063",
                            "type": "subsection",
                            "hierarchy": {"ch": 1, "sec": sec, "sub": 2},
                            "text": f"SIBLING_{sec}_A_TEXT",
                        }
                    ),
                    SimpleNamespace(
                        payload={
                            "chunk_id": f"sib-{sec}-b",
                            "act_source": "company_act_2063",
                            "type": "subsection",
                            "hierarchy": {"ch": 1, "sec": sec, "sub": 3},
                            "text": f"SIBLING_{sec}_B_TEXT",
                        }
                    ),
                ], None

        primary_chunks = [
            {
                "score": 0.95 - i * 0.05,
                "chunk_id": f"p-{sec}",
                "act_source": "company_act_2063",
                "type": "subsection",
                "hierarchy": {"ch": 1, "sec": sec, "sub": 1},
                "text": f"PRIMARY_{sec}_TEXT",
            }
            for i, sec in enumerate((43, 44, 45))
        ]

        with patch("src.rag.rag_pipeline.get_settings", return_value=default_settings):
            rag = RAGPipeline(
                embedder=FakeEmbedder(),  # type: ignore[arg-type]
                vector_store=ThreeSectionScrollStore(primary_chunks),  # type: ignore[arg-type]
                llm_client=FakeLLMClient(),
                use_graph=False,
                max_context_tokens=3500,
            )
        self.assertEqual(rag.max_siblings_per_section, 3)

        ctx = rag.assemble_context("दफा ४३, ४४, ४५ के भन्छ?", primary_chunks, [])
        self.assertEqual(scrolled_sections, [43, 44])
        self.assertIn("SIBLING_43_A_TEXT", ctx)
        self.assertIn("SIBLING_43_B_TEXT", ctx)
        self.assertIn("SIBLING_44_A_TEXT", ctx)
        self.assertIn("SIBLING_44_B_TEXT", ctx)
        self.assertNotIn("SIBLING_45_A_TEXT", ctx)

    def test_format_citations_prefers_chunk_citation_field(self) -> None:
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore([]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
        )
        chunks = [
            {
                "chunk_id": "c-custom",
                "act_source": "company_act_2063",
                "citation": "कम्पनी ऐन, २०६३, दफा ४३, उपदफा (४)",
                "hierarchy": {"sec": 43, "sub": 4},
                "text": "शेयर हस्तान्तरण सम्बन्धी व्यवस्था।",
                "status": "active",
            },
            {
                "chunk_id": "c-fallback",
                "act_source": "company_act_2063",
                "citation": "",
                "hierarchy": {"sec": 3, "sub": 1},
                "text": "कम्पनी संस्थापना सम्बन्धी व्यवस्था।",
                "status": "active",
            },
        ]
        citations = rag.format_citations(chunks)
        self.assertEqual(len(citations), 2)
        self.assertEqual(citations[0]["label"], "कम्पनी ऐन, २०६३, दफा ४३, उपदफा (४)")
        self.assertIn("दफा 3", citations[1]["label"])

    def test_sibling_fetch_skips_summary_sorts_by_sub_and_updates_chunks(self) -> None:
        primary = [
            {
                "chunk_id": "sec43-sub3",
                "type": "subsection",
                "act_source": "company_act_2063",
                "hierarchy": {"ch": 4, "sec": 43, "sub": 3},
                "text": "उपदफा ३ को व्यवस्था।",
                "status": "active",
            }
        ]

        class UnorderedScrollStore(FakeVectorStore):
            def __init__(self, results):
                super().__init__(results)
                self.collection_name = "nepali_legal_chunks"
                self.client = self

            def scroll(self, **kwargs):
                return [
                    SimpleNamespace(
                        payload={
                            "chunk_id": "sec43-summary",
                            "type": "section_summary",
                            "act_source": "company_act_2063",
                            "hierarchy": {"ch": 4, "sec": 43},
                            "text": "Summary blob should be skipped",
                            "status": "active",
                        }
                    ),
                    SimpleNamespace(
                        payload={
                            "chunk_id": "sec43-sub2",
                            "type": "subsection",
                            "act_source": "company_act_2063",
                            "hierarchy": {"ch": 4, "sec": 43, "sub": 2},
                            "text": "SIBLING_SUB_2",
                            "status": "active",
                        }
                    ),
                    SimpleNamespace(
                        payload={
                            "chunk_id": "sec43-sub1",
                            "type": "subsection",
                            "act_source": "company_act_2063",
                            "hierarchy": {"ch": 4, "sec": 43, "sub": 1},
                            "text": "SIBLING_SUB_1",
                            "status": "active",
                        }
                    ),
                ], None

        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=UnorderedScrollStore(primary),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
            max_siblings_per_section=2,
            max_context_tokens=3500,
        )
        ctx = rag.assemble_context("दफा ४३", primary, [])
        self.assertNotIn("Summary blob should be skipped", ctx)
        self.assertIn("SIBLING_SUB_1", ctx)
        self.assertIn("SIBLING_SUB_2", ctx)
        self.assertLess(ctx.index("SIBLING_SUB_1"), ctx.index("SIBLING_SUB_2"))
        chunk_ids = {c["chunk_id"] for c in primary}
        self.assertIn("sec43-sub1", chunk_ids)
        self.assertIn("sec43-sub2", chunk_ids)

    def test_sibling_expansion_from_sub_clause_preserves_order_and_explanations(self):
        class SubClauseStore:
            def __init__(self, initial_chunks):
                self._initial = initial_chunks
                self.collection_name = "test"
                self.client = self

            def search(self, *args, **kwargs):
                return self._initial

            def scroll(self, *args, **kwargs):
                pts = [
                    SimpleNamespace(
                        payload={
                            "chunk_id": "sec5-sub1-cl(ख)-subcl(२)",
                            "act_source": "company_act_2063",
                            "act_title": "कम्पनी ऐन, २०६३",
                            "type": "sub_clause",
                            "hierarchy": {"ch": 2, "sec": 5, "sub": 1, "clause": "ख", "sub_cl": "२"},
                            "text": "SUB_CL_2 text for test retrieval.",
                            "authority_tier": 2,
                            "requirement_category": "Statutory",
                        }
                    ),
                    SimpleNamespace(
                        payload={
                            "chunk_id": "sec5-sub1-cl(ख)-subcl(१)",
                            "act_source": "company_act_2063",
                            "act_title": "कम्पनी ऐन, २०६३",
                            "type": "sub_clause",
                            "hierarchy": {"ch": 2, "sec": 5, "sub": 1, "clause": "ख", "sub_cl": "१"},
                            "text": "SUB_CL_1 text for test retrieval.",
                            "explanations": ["स्पष्टीकरण: यस उपदफाको प्रयोजनको लागि..."],
                            "provisos": ["तर सो म्याद थप गर्न सकिनेछ।"],
                            "authority_tier": 2,
                            "requirement_category": "Statutory",
                        }
                    ),
                ]
                return pts, None

        primary = [
            {
                "chunk_id": "sec5-sub1-cl(क)",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "type": "sub_clause",
                "hierarchy": {"ch": 2, "sec": 5, "sub": 1, "clause": "क", "sub_cl": "१"},
                "text": "PRIMARY_SUB_CL text for test retrieval.",
                "authority_tier": 2,
                "requirement_category": "Statutory",
                "score": 0.9,
            }
        ]
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=SubClauseStore(primary),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
            max_siblings_per_section=3,
            max_context_tokens=3500,
        )
        ctx = rag.assemble_context("दफा ५", primary, [])
        self.assertIn("SUB_CL_1", ctx)
        self.assertIn("SUB_CL_2", ctx)
        self.assertLess(ctx.index("SUB_CL_1"), ctx.index("SUB_CL_2"))
        self.assertIn("स्पष्टीकरण: यस उपदफाको प्रयोजनको लागि", ctx)
        self.assertIn("प्रतिबन्धात्मक वाक्यांश:", ctx)
        self.assertIn("उपखण्ड (१)", ctx)

    def test_authority_tier_prioritization_and_metadata_in_context(self):
        chunks = [
            {
                "chunk_id": "dir-sec3",
                "act_source": "company_nirdesika_2072",
                "act_title": "कम्पनी निर्देशिका, २०७२",
                "type": "section",
                "hierarchy": {"sec": 3},
                "text": "Directive procedure for registration of company.",
                "authority_tier": 5,
                "source_type": "Directive",
                "requirement_category": "Administrative",
                "amendment_note": "संशोधन २०७५",
                "score": 0.85,
            },
            {
                "chunk_id": "act-sec3",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "type": "section",
                "hierarchy": {"sec": 3},
                "text": "Statutory requirement for company incorporation.",
                "authority_tier": 2,
                "source_type": "Act",
                "requirement_category": "Statutory",
                "score": 0.83,
            },
        ]
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore([]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
            max_siblings_per_section=0,
            max_context_tokens=3500,
        )
        ctx = rag.assemble_context("कम्पनी दर्ता", chunks, [])
        self.assertLess(ctx.index("act-sec3" if "act-sec3" in ctx else "कम्पनी ऐन, २०६३"), ctx.index("कम्पनी निर्देशिका, २०७२"))
        self.assertIn("Authority Tier: 2", ctx)
        self.assertIn("Statutory", ctx)
        self.assertIn("Authority Tier: 5", ctx)
        self.assertIn("Administrative", ctx)
        self.assertIn("संशोधन २०७५", ctx)

    def test_bilingual_query_expansion_enriches_retrieval_query(self):
        class CapturingEmbedder:
            def __init__(self):
                self.queries = []

            def embed_texts(self, texts):
                self.queries.extend(texts)
                return {
                    "dense_vecs": np.array([[0.1] * 4 for _ in texts]),
                    "lexical_weights": [{"कम्पनी": 1.0} for _ in texts],
                }

        embedder = CapturingEmbedder()
        rag = RAGPipeline(
            embedder=embedder,  # type: ignore[arg-type]
            vector_store=FakeVectorStore([]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
        )
        rag.retrieve_chunks("private company incorporation section 5", top_k=3)
        self.assertTrue(embedder.queries)
        expanded = embedder.queries[0]
        self.assertIn("प्राइभेट कम्पनी", expanded)
        self.assertIn("दर्ता", expanded)
        self.assertIn("दफा ५", expanded)

    def test_rag_system_prompt_enforces_ten_field_structure_and_hierarchy(self):
        from src.rag.rag_pipeline import RAG_SYSTEM_PROMPT

        for field in (
            "Requirement",
            "Legal source",
            "Section",
            "Subsection",
            "Clause",
            "Applicability",
            "Conditionality",
            "Exception",
            "Source verification",
            "Interpretation",
        ):
            self.assertIn(field, RAG_SYSTEM_PROMPT, f"Missing 10-field entry: {field}")

        for cat in ("Statutory", "Regulatory", "Administrative", "Practical recommendation"):
            self.assertIn(cat, RAG_SYSTEM_PROMPT, f"Missing category: {cat}")

        self.assertIn("Partially verified", RAG_SYSTEM_PROMPT)
        self.assertIn("Unverified", RAG_SYSTEM_PROMPT)
        self.assertIn("conflict", RAG_SYSTEM_PROMPT.lower())

    def test_format_citations_distinguishes_subclauses_and_rrf_rank_preserves_high_relevance(self):
        chunks = [
            {
                "chunk_id": "subcl-1",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 5, "sub": 1, "clause": "ख", "sub_cl": "१"},
                "text": "पहिलो उपखण्डको व्यवस्था।",
                "status": "active",
            },
            {
                "chunk_id": "subcl-2",
                "act_source": "company_act_2063",
                "hierarchy": {"sec": 5, "sub": 1, "clause": "ख", "sub_cl": "२"},
                "text": "दोस्रो उपखण्डको व्यवस्था।",
                "status": "active",
            },
        ]
        rag = RAGPipeline(
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=FakeVectorStore([]),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),
            use_graph=False,
        )
        cites = rag.format_citations(chunks)
        self.assertEqual(len(cites), 2)
        self.assertIn("उपखण्ड (१)", cites[0]["label"])
        self.assertIn("उपखण्ड (२)", cites[1]["label"])

        from src.rag.rag_pipeline import _prioritize_by_authority

        rrf_ranked = _prioritize_by_authority([
            {"chunk_id": "dir-top", "authority_tier": 5, "score": 0.033},
            {"chunk_id": "act-low", "authority_tier": 2, "score": 0.005},
        ])
        self.assertEqual(rrf_ranked[0]["chunk_id"], "dir-top")


if __name__ == "__main__":
    unittest.main()
