import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.evaluation.evaluate_legal_qa import EVAL_PATH, main
from src.rag.verifier import VerificationLayer


class TestEvaluateLegalQA(unittest.TestCase):
    def test_eval_dataset_covers_all_seven_categories(self) -> None:
        cases = json.loads(Path(EVAL_PATH).read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 10)
        categories = {c.get("category") for c in cases}
        expected_categories = {
            "exact_section",
            "multi_section",
            "exceptions_conditional",
            "amended_provisions",
            "act_vs_directive",
            "foreign_special_entities",
            "insufficient_sources",
        }
        self.assertTrue(
            expected_categories <= categories,
            f"Missing categories: {expected_categories - categories}",
        )

    def test_score_eval_case_separates_retrieval_and_generation_and_handles_insufficient(self) -> None:
        from src.evaluation.evaluate_legal_qa import (
            score_eval_case,
            summarize_eval_results,
        )

        case = {
            "id": "multi_9_13",
            "category": "multi_section",
            "query": "प्राइभेट कम्पनीको अधिकतम शेयरधनी र पब्लिक कम्पनीमा परिणत हुने नियम के छ?",
            "expected_sections": [9, 13],
            "expected_subsections": [1],
            "forbidden_subsections": [4],
        }
        chunks = [
            {
                "chunk_id": "act-9-1",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "authority_tier": 2,
                "requirement_category": "Statutory",
                "hierarchy": {"sec": 9, "sub": 1},
                "status": "active",
                "text": "प्राइभेट कम्पनीको शेयरधनीहरुको सङ्ख्या १०१ (एकसय एक) भन्दा बढी हुनु हुँदैन।",
            },
            {
                "chunk_id": "act-13-1",
                "act_source": "company_act_2063",
                "act_title": "कम्पनी ऐन, २०६३",
                "authority_tier": 2,
                "requirement_category": "Statutory",
                "hierarchy": {"sec": 13, "sub": 1},
                "status": "active",
                "text": "प्राइभेट कम्पनी पब्लिक कम्पनीमा परिणत हुनेछ।",
            },
        ]
        answer = (
            "कम्पनी ऐन, २०६३ को दफा ९(१) अनुसार शेयरधनी सङ्ख्या १०१ भन्दा बढी हुँदैन "
            "र दफा १३(१) अनुसार पब्लिक कम्पनीमा परिणत हुन सक्छ।"
        )
        scored = score_eval_case(case, answer, chunks)
        self.assertTrue(scored["passed"])
        self.assertEqual(scored["retrieval"]["section_recall"], 1.0)
        self.assertEqual(scored["retrieval"]["mrr"], 1.0)
        self.assertEqual(scored["generation"]["citation_accuracy"], 1.0)
        self.assertEqual(scored["generation"]["ungrounded_claim_rate"], 0.0)
        self.assertEqual(scored["generation"]["authority_compliance"], 1.0)

        insuff_case = {
            "id": "insuff_tax",
            "category": "insufficient_sources",
            "query": "आयकर ऐन २०५८ को दर कति हो?",
            "expected_sections": [],
            "expected_insufficient": True,
        }
        insuff_pass = score_eval_case(
            insuff_case,
            "उपलब्ध सन्दर्भमा यस प्रश्नको पर्याप्त जानकारी छैन।",
            [],
        )
        self.assertTrue(insuff_pass["passed"])

        insuff_fail = score_eval_case(
            insuff_case,
            "आयकर ऐन, २०५८ को दफा ९९ अनुसार २५ प्रतिशत कर लाग्छ।",
            [],
        )
        self.assertFalse(insuff_fail["passed"])

        insuff_sneaky_fail = score_eval_case(
            insuff_case,
            "उपलब्ध सन्दर्भमा पर्याप्त जानकारी छैन तर २५ प्रतिशत कर तिर्नुपर्नेछ।",
            [],
        )
        self.assertFalse(insuff_sneaky_fail["passed"])

        summary = summarize_eval_results([scored, insuff_pass, insuff_fail])
        self.assertIn("retrieval", summary)
        self.assertIn("generation", summary)
        self.assertIn("structured_completeness", summary["generation"])
        self.assertIn("insufficiency_handled", summary["generation"])
        self.assertEqual(summary["retrieval"]["section_recall"], 1.0)
        self.assertIn("by_category", summary)
        self.assertIn("multi_section", summary["by_category"])
        self.assertIn("insufficient_sources", summary["by_category"])

    def test_main_saves_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            eval_file = tmp_path / "cases.json"
            out_file = tmp_path / "nested" / "legal_qa_results.json"
            eval_file.write_text(
                json.dumps(
                    [
                        {
                            "id": "insuff_test",
                            "category": "insufficient_sources",
                            "query": "आयकर ऐन २०५८ को दर कति हो?",
                            "expected_sections": [],
                            "expected_insufficient": True,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            mock_rag = MagicMock()
            mock_rag.verifier = VerificationLayer()
            mock_rag.answer.return_value = {
                "answer": "उपलब्ध सन्दर्भमा यस प्रश्नको पर्याप्त जानकारी छैन।",
                "chunks": [],
            }

            with patch("src.evaluation.evaluate_legal_qa.RAGPipeline", return_value=mock_rag):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    payload = main(["--eval-path", str(eval_file), "--output", str(out_file)])

            self.assertTrue(out_file.exists())
            saved = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(saved, payload)
            self.assertIn("timestamp", saved)
            self.assertEqual(saved["eval_path"], str(eval_file))
            self.assertEqual(saved["summary"]["total"], 1)
            self.assertEqual(saved["summary"]["passed"], 1)
            self.assertEqual(len(saved["results"]), 1)
            self.assertEqual(saved["results"][0]["id"], "insuff_test")
            self.assertIn("Results saved to:", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
