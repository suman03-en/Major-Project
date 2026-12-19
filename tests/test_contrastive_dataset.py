import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.embedding.embedder import LegalChunkEmbedder
from src.training.contrastive_dataset import (
    BGEM3HybridScorer,
    LexicalFallbackScorer,
    build_contrastive_dataset,
    load_positive_pairs,
    load_provision_index,
    mine_hard_negatives,
    split_positive_pairs,
    validate_positive_pairs,
)


def _make_sample_act_dataset() -> dict:
    return {
        "act_metadata": {
            "act_slug": "company_act_2063",
            "title": "कम्पनी ऐन, २०६३",
        },
        "chunks": [
            {
                "id": "company_act_2063-2063-preamble",
                "type": "preamble",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {},
                "text": "प्रस्तावनाः कम्पनी सम्बन्धी कानून संशोधन र एकीकरण गर्न बनेको ऐन।",
            },
            {
                "id": "company_act_2063-2063-ch2-sec3-sub1",
                "type": "subsection",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {
                    "ch": 2,
                    "ch_title": "कम्पनीको संस्थापना",
                    "sec": 3,
                    "sec_title": "कम्पनीको संस्थापना",
                    "sub": 1,
                },
                "text": "मुनाफा गर्ने उद्देश्यले कुनै उद्यम गर्न चाहने व्यक्तिले कम्पनी संस्थापना गर्न सक्नेछ।",
            },
            {
                "id": "company_act_2063-2063-ch2-sec3-sub2",
                "type": "subsection",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {
                    "ch": 2,
                    "ch_title": "कम्पनीको संस्थापना",
                    "sec": 3,
                    "sec_title": "कम्पनीको संस्थापना",
                    "sub": 2,
                },
                "text": "प्राइभेट कम्पनी संस्थापना गर्दा एक जना मात्र शेयरधनी हुन सक्नेछ।",
            },
            {
                "id": "company_act_2063-2063-ch2-sec3-summary",
                "type": "section_summary",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {
                    "ch": 2,
                    "ch_title": "कम्पनीको संस्थापना",
                    "sec": 3,
                    "sec_title": "कम्पनीको संस्थापना",
                },
                "text": "दफा ३ को सारांश।",
            },
        ],
    }


class TestProvisionIndexAndValidation(unittest.TestCase):
    def test_load_provision_index_precomputes_embedding_text_and_group_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "company_act_2063_dataset.json"
            dataset = _make_sample_act_dataset()
            dataset_path.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")

            index = load_provision_index(tmpdir)

            self.assertEqual(len(index.provisions), 4)
            self.assertEqual(index.total_provisions, 4)
            self.assertEqual(index.acts, ["company_act_2063"])

            sub1 = index.get("company_act_2063-2063-ch2-sec3-sub1")
            self.assertEqual(
                sub1.embedding_text,
                LegalChunkEmbedder.build_embedding_text(dataset["chunks"][1]),
            )
            self.assertEqual(sub1.split_group_key, ("company_act_2063", "3"))
            self.assertEqual(sub1.sibling_group_key, ("company_act_2063", 2, "3", ""))
            self.assertFalse(sub1.is_summary)

            preamble = index.get("company_act_2063-2063-preamble")
            self.assertEqual(preamble.split_group_key, ("company_act_2063", "__preamble__"))
            self.assertEqual(preamble.sibling_group_key, ("company_act_2063", "__preamble__", "__preamble__", ""))

            summary = index.get("company_act_2063-2063-ch2-sec3-summary")
            self.assertTrue(summary.is_summary)

    def test_validate_positive_pairs_rejects_missing_empty_and_summary_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "company_act_2063_dataset.json"
            dataset_path.write_text(
                json.dumps(_make_sample_act_dataset(), ensure_ascii=False),
                encoding="utf-8",
            )
            index = load_provision_index(tmpdir)

            # Valid JSONL input with optional relevant_ids and query_type
            pairs_jsonl = Path(tmpdir) / "pairs.jsonl"
            pairs_jsonl.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "query": "कम्पनी संस्थापना गर्न कति व्यक्ति चाहिन्छ?",
                                "positive_id": "company_act_2063-2063-ch2-sec3-sub1",
                                "relevant_ids": ["company_act_2063-2063-ch2-sec3-sub2"],
                                "query_type": "legal_fact",
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "query": "ऐनको प्रस्तावना के हो?",
                                "positive_id": "company_act_2063-2063-preamble",
                            },
                            ensure_ascii=False,
                        ),
                    ]
                ),
                encoding="utf-8",
            )
            valid = load_positive_pairs(pairs_jsonl, index)
            self.assertEqual(len(valid), 2)
            self.assertEqual(valid[0].relevant_ids, ("company_act_2063-2063-ch2-sec3-sub2",))
            self.assertEqual(valid[0].query_type, "legal_fact")
            self.assertEqual(valid[1].relevant_ids, ())

            # Invalid: missing positive_id
            with self.assertRaisesRegex(ValueError, "nonexistent-id"):
                validate_positive_pairs(
                    [{"query": "प्रश्न", "positive_id": "nonexistent-id"}],
                    index,
                )

            # Invalid: missing relevant_ids entry
            with self.assertRaisesRegex(ValueError, "bad-rel-id"):
                validate_positive_pairs(
                    [
                        {
                            "query": "प्रश्न",
                            "positive_id": "company_act_2063-2063-ch2-sec3-sub1",
                            "relevant_ids": ["bad-rel-id"],
                        }
                    ],
                    index,
                )

            # Invalid: blank query
            with self.assertRaisesRegex(ValueError, "query"):
                validate_positive_pairs(
                    [{"query": "   ", "positive_id": "company_act_2063-2063-ch2-sec3-sub1"}],
                    index,
                )

            # Invalid: section_summary positive target rejected by default
            with self.assertRaisesRegex(ValueError, "section_summary"):
                validate_positive_pairs(
                    [
                        {
                            "query": "सारांश प्रश्न",
                            "positive_id": "company_act_2063-2063-ch2-sec3-summary",
                        }
                    ],
                    index,
                )

            # Opt-in allows section_summary positive target
            allowed = validate_positive_pairs(
                [
                    {
                        "query": "सारांश प्रश्न",
                        "positive_id": "company_act_2063-2063-ch2-sec3-summary",
                    }
                ],
                index,
                allow_summary_positives=True,
            )
            self.assertEqual(len(allowed), 1)

    def test_load_positive_pairs_reports_1_based_line_number_on_malformed_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "company_act_2063_dataset.json"
            dataset_path.write_text(
                json.dumps(_make_sample_act_dataset(), ensure_ascii=False),
                encoding="utf-8",
            )
            index = load_provision_index(tmpdir)

            bad_jsonl = Path(tmpdir) / "bad_pairs.jsonl"
            bad_jsonl.write_text(
                "\n"
                + json.dumps(
                    {
                        "query": "मान्य प्रश्न",
                        "positive_id": "company_act_2063-2063-ch2-sec3-sub1",
                    },
                    ensure_ascii=False,
                )
                + "\n{broken json\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "line 3"):
                load_positive_pairs(bad_jsonl, index)


def _make_multi_section_corpus(num_extra_sections: int = 20) -> dict:
    chunks = []
    # Reserved sections 3, 13, 43 plus extra sections 101..100+num_extra_sections
    section_nums = [3, 13, 43] + list(range(101, 101 + num_extra_sections))
    for sec in section_nums:
        for sub in (1, 2):
            chunks.append(
                {
                    "id": f"company_act_2063-2063-ch2-sec{sec}-sub{sub}",
                    "type": "subsection",
                    "act_slug": "company_act_2063",
                    "act_title": "कम्पनी ऐन, २०६३",
                    "hierarchy": {
                        "ch": 2,
                        "ch_title": "अध्याय २",
                        "sec": sec,
                        "sec_title": f"दफा {sec}",
                        "sub": sub,
                    },
                    "text": f"दफा {sec} उपदफा {sub} को व्यवस्था।",
                }
            )
    # Add an amended sec_suffix section sharing sec=101
    chunks.append(
        {
            "id": "company_act_2063-2063-ch2-sec101क-sub1",
            "type": "subsection",
            "act_slug": "company_act_2063",
            "act_title": "कम्पनी ऐन, २०६३",
            "hierarchy": {
                "ch": 2,
                "ch_title": "अध्याय २",
                "sec": 101,
                "sec_suffix": "क",
                "sec_title": "दफा १०१क",
                "sub": 1,
            },
            "text": "दफा १०१क को विशेष व्यवस्था।",
        }
    )
    return {
        "act_metadata": {"act_slug": "company_act_2063", "title": "कम्पनी ऐन, २०६३"},
        "chunks": chunks,
    }


class TestSectionGroupedSplit(unittest.TestCase):
    def test_split_forces_reserved_sections_to_test_with_zero_section_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "company_act_2063_dataset.json").write_text(
                json.dumps(_make_multi_section_corpus(20), ensure_ascii=False),
                encoding="utf-8",
            )
            # Second act also having sec 3 to confirm default reservation targets company_act_2063:3
            other_act = {
                "act_metadata": {"act_slug": "other_act_2074", "title": "अन्य ऐन, २०७४"},
                "chunks": [
                    {
                        "id": "other_act_2074-2074-ch1-sec3-sub1",
                        "type": "subsection",
                        "act_slug": "other_act_2074",
                        "act_title": "अन्य ऐन, २०७४",
                        "hierarchy": {"ch": 1, "ch_title": "परिच्छेद १", "sec": 3, "sec_title": "दफा ३", "sub": 1},
                        "text": "अन्य ऐन दफा ३ को व्यवस्था।",
                    }
                ],
            }
            (Path(tmpdir) / "other_act_2074_dataset.json").write_text(
                json.dumps(other_act, ensure_ascii=False),
                encoding="utf-8",
            )
            index = load_provision_index(tmpdir)

            rows = []
            for cid, rec in index.provisions.items():
                if not rec.is_summary:
                    rows.append({"query": f"प्रश्न {cid}", "positive_id": cid})
            pairs = validate_positive_pairs(rows, index)

            split_a = split_positive_pairs(pairs, index, seed=42)
            split_b = split_positive_pairs(pairs, index, seed=42)

            # Deterministic across runs
            self.assertEqual([p.positive_id for p in split_a.train], [p.positive_id for p in split_b.train])
            self.assertEqual([p.positive_id for p in split_a.val], [p.positive_id for p in split_b.val])
            self.assertEqual([p.positive_id for p in split_a.test], [p.positive_id for p in split_b.test])

            train_secs = {index.get(p.positive_id).split_group_key for p in split_a.train}
            val_secs = {index.get(p.positive_id).split_group_key for p in split_a.val}
            test_secs = {index.get(p.positive_id).split_group_key for p in split_a.test}

            # Zero (act_slug, sec) overlap across all splits
            self.assertTrue(train_secs.isdisjoint(val_secs))
            self.assertTrue(train_secs.isdisjoint(test_secs))
            self.assertTrue(val_secs.isdisjoint(test_secs))

            # Reserved sections in company_act_2063 must be in test
            for sec in ("3", "13", "43"):
                self.assertIn(("company_act_2063", sec), test_secs)
                self.assertNotIn(("company_act_2063", sec), train_secs)
                self.assertNotIn(("company_act_2063", sec), val_secs)

            # Non-empty train, val, test and ~20% held out
            self.assertGreater(len(split_a.train), 0)
            self.assertGreater(len(split_a.val), 0)
            self.assertGreater(len(split_a.test), 0)

            # Custom unqualified reservation forces sec across any act
            custom = split_positive_pairs(pairs, index, reserved_sections=["sec3"], seed=42)
            custom_test_secs = {index.get(p.positive_id).split_group_key for p in custom.test}
            self.assertIn(("company_act_2063", "3"), custom_test_secs)
            self.assertIn(("other_act_2074", "3"), custom_test_secs)

    def test_split_positive_pairs_fails_loudly_when_all_examples_are_reserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "company_act_2063_dataset.json").write_text(
                json.dumps(_make_sample_act_dataset(), ensure_ascii=False),
                encoding="utf-8",
            )
            index = load_provision_index(tmpdir)
            pairs = validate_positive_pairs(
                [
                    {
                        "query": "दफा ३ प्रश्न",
                        "positive_id": "company_act_2063-2063-ch2-sec3-sub1",
                    }
                ],
                index,
            )
            with self.assertRaisesRegex(ValueError, "reserved_sections"):
                split_positive_pairs(pairs, index, reserved_sections=["company_act_2063:3"])


class _StubHybridScorer:
    def __init__(self, scores_by_query: dict[str, dict[str, float]]) -> None:
        self.scores_by_query = scores_by_query

    def score_queries(self, queries, candidate_ids, candidate_texts):
        return [dict(self.scores_by_query.get(q, {})) for q in queries]


class TestHardNegativeMining(unittest.TestCase):
    def _build_mining_corpus(self, tmpdir: str):
        chunks = [
            {
                "id": "company_act_2063-2063-ch4-sec43-sub1",
                "type": "subsection",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"ch": 4, "ch_title": "शेयर र डिबेञ्चर", "sec": 43, "sec_title": "शेयर हस्तान्तरण", "sub": 1},
                "text": "खरिदकर्ताले लिखतसहित निवेदन दिनु पर्नेछ।",
            },
            {
                "id": "company_act_2063-2063-ch4-sec43-sub2",
                "type": "subsection",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"ch": 4, "ch_title": "शेयर र डिबेञ्चर", "sec": 43, "sec_title": "शेयर हस्तान्तरण", "sub": 2},
                "text": "निवेदनसाथ निर्धारित दस्तुर बुझाउनु पर्नेछ।",
            },
            {
                "id": "company_act_2063-2063-ch4-sec43-sub3",
                "type": "subsection",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"ch": 4, "ch_title": "शेयर र डिबेञ्चर", "sec": 43, "sec_title": "शेयर हस्तान्तरण", "sub": 3},
                "text": "धितोपत्र कानूनले लिखत आवश्यक नपर्ने व्यवस्था गरेमा सोही बमोजिम हुनेछ।",
            },
            {
                "id": "company_act_2063-2063-ch4-sec43-sub4",
                "type": "subsection",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"ch": 4, "ch_title": "शेयर र डिबेञ्चर", "sec": 43, "sec_title": "शेयर हस्तान्तरण", "sub": 4},
                "text": "बिक्रीकर्ताले खरिदकर्ताको सहीछाप भएको लिखतसहित निवेदन दिन सक्नेछ।",
            },
            {
                "id": "company_act_2063-2063-ch4-sec43-summary",
                "type": "section_summary",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"ch": 4, "ch_title": "शेयर र डिबेञ्चर", "sec": 43, "sec_title": "शेयर हस्तान्तरण"},
                "text": "दफा ४३ शेयर हस्तान्तरण सम्बन्धी सारांश।",
            },
            {
                "id": "company_act_2063-2063-ch4-sec43क-sub1",
                "type": "subsection",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"ch": 4, "ch_title": "शेयर र डिबेञ्चर", "sec": 43, "sec_suffix": "क", "sec_title": "संशोधित दफा ४३क", "sub": 1},
                "text": "दफा ४३क को विशेष व्यवस्था।",
            },
            {
                "id": "company_act_2063-2063-ch4-sec44-sub1",
                "type": "subsection",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"ch": 4, "ch_title": "शेयर र डिबेञ्चर", "sec": 44, "sec_title": "नामसारी", "sub": 1},
                "text": "शेयर नामसारी गर्ने प्रक्रिया।",
            },
            {
                "id": "company_act_2063-2063-ch4-sec45-sub1",
                "type": "subsection",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"ch": 4, "ch_title": "शेयर र डिबेञ्चर", "sec": 45, "sec_title": "शेयर प्रमाणपत्र", "sub": 1},
                "text": "शेयर प्रमाणपत्र जारी गर्ने व्यवस्था।",
            },
            {
                "id": "company_act_2063-2063-ch4-sec45-summary",
                "type": "section_summary",
                "act_slug": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "hierarchy": {"ch": 4, "ch_title": "शेयर र डिबेञ्चर", "sec": 45, "sec_title": "शेयर प्रमाणपत्र"},
                "text": "दफा ४५ को सारांश।",
            },
        ]
        dataset = {"act_metadata": {"act_slug": "company_act_2063"}, "chunks": chunks}
        (Path(tmpdir) / "company_act_2063_dataset.json").write_text(
            json.dumps(dataset, ensure_ascii=False),
            encoding="utf-8",
        )
        return load_provision_index(tmpdir)

    def test_mine_hard_negatives_blends_siblings_and_topk_and_enforces_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index = self._build_mining_corpus(tmpdir)
            pair = validate_positive_pairs(
                [
                    {
                        "query": "शेयर हस्तान्तरण लिखत सम्बन्धी व्यवस्था के छ?",
                        "positive_id": "company_act_2063-2063-ch4-sec43-sub1",
                        "relevant_ids": ["company_act_2063-2063-ch4-sec43-sub2"],
                    }
                ],
                index,
            )[0]

            # Stub scores intentionally score positive, relevant_id, and summaries high
            # to verify strict exclusion guardrails, and score non-siblings above siblings
            # to verify sibling quota blending.
            scorer = _StubHybridScorer(
                {
                    pair.query: {
                        "company_act_2063-2063-ch4-sec43-sub1": 0.99,
                        "company_act_2063-2063-ch4-sec43-sub2": 0.98,
                        "company_act_2063-2063-ch4-sec43-summary": 0.97,
                        "company_act_2063-2063-ch4-sec45-summary": 0.96,
                        "company_act_2063-2063-ch4-sec44-sub1": 0.90,
                        "company_act_2063-2063-ch4-sec45-sub1": 0.85,
                        "company_act_2063-2063-ch4-sec43क-sub1": 0.80,
                        "company_act_2063-2063-ch4-sec43-sub3": 0.40,
                        "company_act_2063-2063-ch4-sec43-sub4": 0.30,
                    }
                }
            )

            mined = mine_hard_negatives([pair], index, scorer, max_negs=4, sibling_share=0.5)
            self.assertEqual(len(mined), 1)
            ex = mined[0]

            # Strict exclusions
            self.assertNotIn("company_act_2063-2063-ch4-sec43-sub1", ex.neg_ids)
            self.assertNotIn("company_act_2063-2063-ch4-sec43-sub2", ex.neg_ids)
            self.assertNotIn("company_act_2063-2063-ch4-sec43-summary", ex.neg_ids)
            self.assertNotIn("company_act_2063-2063-ch4-sec45-summary", ex.neg_ids)

            # Blended: 2 siblings (sub3, sub4) + 2 corpus top-K false positives (sec44, sec45)
            # Note sec43क has a different sec_suffix so it is treated as corpus top-K, not sibling.
            self.assertEqual(len(ex.neg_ids), 4)
            self.assertEqual(
                set(ex.neg_ids),
                {
                    "company_act_2063-2063-ch4-sec43-sub3",
                    "company_act_2063-2063-ch4-sec43-sub4",
                    "company_act_2063-2063-ch4-sec44-sub1",
                    "company_act_2063-2063-ch4-sec45-sub1",
                },
            )
            self.assertEqual(ex.pos, [index.get(pair.positive_id).embedding_text])
            self.assertEqual(ex.neg, [index.get(nid).embedding_text for nid in ex.neg_ids])

    def test_mine_hard_negatives_pads_from_corpus_when_positive_has_no_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index = self._build_mining_corpus(tmpdir)
            pair = validate_positive_pairs(
                [
                    {
                        "query": "नामसारी प्रक्रिया के हो?",
                        "positive_id": "company_act_2063-2063-ch4-sec44-sub1",
                    }
                ],
                index,
            )[0]

            mined = mine_hard_negatives([pair], index, LexicalFallbackScorer(), max_negs=3)
            self.assertEqual(len(mined[0].neg_ids), 3)
            self.assertNotIn("company_act_2063-2063-ch4-sec44-sub1", mined[0].neg_ids)
            for nid in mined[0].neg_ids:
                self.assertFalse(index.get(nid).is_summary)

    def test_bge_m3_hybrid_scorer_combines_dense_and_sparse_scores(self) -> None:
        mock_model = MagicMock()
        # Query vector [1, 0]; cand A dense=[0.9, 0] sparse={"10": 0.5}; cand B dense=[0.2, 0] sparse={"10": 0.1}
        mock_model.encode.side_effect = [
            {
                "dense_vecs": np.array([[0.9, 0.0], [0.2, 0.0]], dtype=np.float32),
                "lexical_weights": [{"10": 0.5}, {"10": 0.1}],
            },
            {
                "dense_vecs": np.array([[1.0, 0.0]], dtype=np.float32),
                "lexical_weights": [{"10": 0.8}],
            },
        ]
        with patch("src.embedding.embedder.BGEM3FlagModel", return_value=mock_model) as mock_bgem3:
            scorer = BGEM3HybridScorer(model_name="checkpoints/custom-m3", device="cpu")
            scores = scorer.score_queries(
                queries=["कम्पनी दर्ता"],
                candidate_ids=["c1", "c2"],
                candidate_texts=["पाठ १", "पाठ २"],
            )

        mock_bgem3.assert_called_once_with("checkpoints/custom-m3", use_fp16=False, device="cpu")
        self.assertEqual(len(scores), 1)
        self.assertAlmostEqual(scores[0]["c1"], 1.0 * 0.9 + 0.3 * 0.4, places=5)
        self.assertAlmostEqual(scores[0]["c2"], 1.0 * 0.2 + 0.3 * 0.08, places=5)

    def test_bge_m3_hybrid_scorer_defaults_to_base_model_and_invalidates_cache_on_text_change(self) -> None:
        from src.config import get_settings
        from src.embedding.embedder import DEFAULT_MODEL_NAME

        mock_model = MagicMock()
        mock_model.encode.side_effect = [
            # First call: initial candidate_texts
            {
                "dense_vecs": np.array([[1.0, 0.0]], dtype=np.float32),
                "lexical_weights": [{"10": 0.5}],
            },
            # Second call: query
            {
                "dense_vecs": np.array([[1.0, 0.0]], dtype=np.float32),
                "lexical_weights": [{"10": 1.0}],
            },
            # Third call: updated candidate_texts with same candidate_ids must re-encode candidates!
            {
                "dense_vecs": np.array([[0.0, 1.0]], dtype=np.float32),
                "lexical_weights": [{"20": 0.5}],
            },
            # Fourth call: query
            {
                "dense_vecs": np.array([[1.0, 0.0]], dtype=np.float32),
                "lexical_weights": [{"10": 1.0}],
            },
        ]
        with (
            patch("src.embedding.embedder.BGEM3FlagModel", return_value=mock_model) as mock_bgem3,
            patch.dict("os.environ", {"EMBEDDING_MODEL": "checkpoints/should-not-mine-with-tuned"}),
        ):
            get_settings.cache_clear()
            scorer = BGEM3HybridScorer(device="cpu")
            get_settings.cache_clear()

        self.assertEqual(scorer.model_name, DEFAULT_MODEL_NAME)
        mock_bgem3.assert_called_once_with(DEFAULT_MODEL_NAME, use_fp16=False, device="cpu")

        first_scores = scorer.score_queries(["q"], ["c1"], ["original text"])
        second_scores = scorer.score_queries(["q"], ["c1"], ["updated text"])
        self.assertAlmostEqual(first_scores[0]["c1"], 1.15, places=5)
        self.assertAlmostEqual(second_scores[0]["c1"], 0.0, places=5)
        self.assertEqual(mock_model.encode.call_count, 4)


class TestExportPipelineAndCLI(unittest.TestCase):
    def _write_realistic_fixture(self, root: Path) -> tuple[Path, Path]:
        dataset_dir = root / "extracted_jsons"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        corpus = _make_multi_section_corpus(20)
        # Add section summaries and an extra sibling to ensure max_negs=7 is achievable
        for sec in (3, 13, 43, 101, 102, 103):
            corpus["chunks"].append(
                {
                    "id": f"company_act_2063-2063-ch2-sec{sec}-summary",
                    "type": "section_summary",
                    "act_slug": "company_act_2063",
                    "act_title": "कम्पनी ऐन, २०६३",
                    "hierarchy": {"ch": 2, "ch_title": "अध्याय २", "sec": sec, "sec_title": f"दफा {sec}"},
                    "text": f"दफा {sec} को सारांश।",
                }
            )
        (dataset_dir / "company_act_2063_dataset.json").write_text(
            json.dumps(corpus, ensure_ascii=False),
            encoding="utf-8",
        )

        # Build positive pairs across all non-summary provisions with alternating query_types
        pairs = []
        qtypes = ("legal_fact", "procedural", "exception")
        idx = 0
        for chunk in corpus["chunks"]:
            if chunk["type"] == "section_summary":
                continue
            pairs.append(
                {
                    "query": f"दफा {chunk['hierarchy']['sec']} बारे प्रश्न {idx}",
                    "positive_id": chunk["id"],
                    "query_type": qtypes[idx % len(qtypes)],
                }
            )
            idx += 1

        pairs_path = root / "positive_pairs.json"
        pairs_path.write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
        return dataset_dir, pairs_path

    def test_build_contrastive_dataset_writes_m3_jsonl_pilot_cap_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_dir, pairs_path = self._write_realistic_fixture(root)
            out_dir = root / "out"

            summary = build_contrastive_dataset(
                input_path=pairs_path,
                output_dir=out_dir,
                datasets_or_dir=dataset_dir,
                scorer=LexicalFallbackScorer(),
                max_negs=7,
                pilot_size=9,
                pilot_max_negs=3,
                seed=7,
            )

            self.assertTrue((out_dir / "train.jsonl").exists())
            self.assertTrue((out_dir / "val.jsonl").exists())
            self.assertTrue((out_dir / "test.jsonl").exists())
            self.assertTrue((out_dir / "pilot_train.jsonl").exists())
            self.assertTrue((out_dir / "split_summary.json").exists())

            train_rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            val_rows = [json.loads(line) for line in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            test_rows = [json.loads(line) for line in (out_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            pilot_rows = [json.loads(line) for line in (out_dir / "pilot_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

            self.assertGreater(len(train_rows), 0)
            self.assertGreater(len(val_rows), 0)
            self.assertGreater(len(test_rows), 0)
            self.assertEqual(len(pilot_rows), 9)

            for row in train_rows + val_rows + test_rows:
                self.assertEqual(set(row.keys()), {"query", "pos", "neg"})
                self.assertEqual(len(row["pos"]), 1)
                self.assertTrue(1 <= len(row["neg"]) <= 7)
                self.assertNotIn("सारांश", " ".join(row["neg"]))

            for row in pilot_rows:
                self.assertEqual(set(row.keys()), {"query", "pos", "neg"})
                self.assertTrue(1 <= len(row["neg"]) <= 3)

            persisted_summary = json.loads((out_dir / "split_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary, persisted_summary)
            self.assertTrue(persisted_summary["leakage_check"]["zero_section_overlap"])
            self.assertEqual(persisted_summary["splits"]["pilot_train"]["count"], 9)
            self.assertIn("company_act_2063:3", persisted_summary["held_out"]["test_sections"])
            self.assertIn("company_act_2063:13", persisted_summary["held_out"]["test_sections"])
            self.assertIn("company_act_2063:43", persisted_summary["held_out"]["test_sections"])

    def test_cli_prepare_training_data_end_to_end(self) -> None:
        import src.cli.prepare_training_data as cli_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_dir, pairs_path = self._write_realistic_fixture(root)
            out_dir = root / "cli_out"

            stdout_buf = StringIO()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "prepare_training_data.py",
                        "--input",
                        str(pairs_path),
                        "--output-dir",
                        str(out_dir),
                        "--datasets",
                        str(dataset_dir),
                        "--scorer",
                        "lexical",
                        "--pilot-size",
                        "6",
                        "--pilot-max-negs",
                        "3",
                        "--max-negs",
                        "7",
                    ],
                ),
                redirect_stdout(stdout_buf),
            ):
                cli_mod.main()

            self.assertTrue((out_dir / "pilot_train.jsonl").exists())
            pilot_lines = [line for line in (out_dir / "pilot_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(pilot_lines), 6)
            self.assertIn("Zero-leakage check", stdout_buf.getvalue())

    def test_cli_default_bge_m3_scorer_uses_base_model_and_allows_explicit_override(self) -> None:
        import src.cli.prepare_training_data as cli_mod
        from src.config import get_settings
        from src.embedding.embedder import DEFAULT_MODEL_NAME

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_dir, pairs_path = self._write_realistic_fixture(root)
            out_dir = root / "cli_m3_out"

            mock_model = MagicMock()

            def _fake_encode(texts, **kwargs):
                n = len(texts)
                return {
                    "dense_vecs": np.ones((n, 4), dtype=np.float32),
                    "lexical_weights": [{"1": 0.5} for _ in range(n)],
                }

            mock_model.encode.side_effect = _fake_encode

            stdout_buf = StringIO()
            with (
                patch("src.embedding.embedder.BGEM3FlagModel", return_value=mock_model) as mock_bgem3,
                patch.dict("os.environ", {"EMBEDDING_MODEL": "checkpoints/cli-tuned-m3"}),
                patch.object(
                    sys,
                    "argv",
                    [
                        "prepare_training_data.py",
                        "--input",
                        str(pairs_path),
                        "--output-dir",
                        str(out_dir),
                        "--datasets",
                        str(dataset_dir),
                        "--device",
                        "cpu",
                        "--pilot-size",
                        "5",
                    ],
                ),
                redirect_stdout(stdout_buf),
            ):
                get_settings.cache_clear()
                cli_mod.main()
                get_settings.cache_clear()

            mock_bgem3.assert_called_once_with(DEFAULT_MODEL_NAME, use_fp16=False, device="cpu")
            self.assertTrue((out_dir / "train.jsonl").exists())
            self.assertTrue((out_dir / "pilot_train.jsonl").exists())

            out_dir_override = root / "cli_m3_override"
            with (
                patch("src.embedding.embedder.BGEM3FlagModel", return_value=mock_model) as mock_bgem3_override,
                patch.dict("os.environ", {"EMBEDDING_MODEL": "checkpoints/cli-tuned-m3"}),
                patch.object(
                    sys,
                    "argv",
                    [
                        "prepare_training_data.py",
                        "--input",
                        str(pairs_path),
                        "--output-dir",
                        str(out_dir_override),
                        "--datasets",
                        str(dataset_dir),
                        "--model",
                        "checkpoints/explicit-mining-m3",
                        "--device",
                        "cpu",
                        "--pilot-size",
                        "5",
                    ],
                ),
                redirect_stdout(StringIO()),
            ):
                get_settings.cache_clear()
                cli_mod.main()
                get_settings.cache_clear()

            mock_bgem3_override.assert_called_once_with(
                "checkpoints/explicit-mining-m3",
                use_fp16=False,
                device="cpu",
            )


if __name__ == "__main__":
    unittest.main()
