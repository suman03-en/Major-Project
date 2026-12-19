import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.config import get_settings
from src.embedding.embedder import LegalChunkEmbedder
from src.evaluation.evaluate_bge_m3 import (
    K_VALUES,
    compute_all_metrics,
    compute_baseline_deltas,
    detect_device,
    evaluate_retrieval,
    load_baseline_results,
    load_data,
    main,
)


class _StubEncoder:
    def __init__(self, mapping: dict[str, tuple[list[float], dict[str, float]]]) -> None:
        self.mapping = mapping

    def encode(self, texts: list[str], **_kwargs):
        import numpy as np

        dense = np.array([self.mapping[t][0] for t in texts], dtype=float)
        lexical = [self.mapping[t][1] for t in texts]
        return {"dense_vecs": dense, "lexical_weights": lexical}


class TestEvaluateBgeM3(unittest.TestCase):
    def setUp(self) -> None:
        get_settings.cache_clear()

    def tearDown(self) -> None:
        get_settings.cache_clear()

    def test_load_data_discovers_corpus_uses_enriched_text_and_does_not_mutate_gold(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            extracted_dir = tmp_path / "extracted_jsons"
            extracted_dir.mkdir()

            chunk = {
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
                "text": "मुनाफाको उद्देश्य लिई कम्पनी संस्थापना गर्न चाहने कुनै व्यक्तिले एकल वा सामूहिक रुपमा कम्पनी संस्थापना गर्न सक्नेछ।",
                "provisos": ["तर एकल शेयरधनी भएको पब्लिक कम्पनी संस्थापना हुन सक्ने छैन।"],
            }
            corpus_file = extracted_dir / "company_act_2063_dataset.json"
            corpus_file.write_text(
                json.dumps({"act_metadata": {"act_slug": "company_act_2063"}, "chunks": [chunk]}, ensure_ascii=False),
                encoding="utf-8",
            )

            gold_file = tmp_path / "gold_dataset.json"
            gold_entries = [
                {
                    "query": "कम्पनी संस्थापना कसले गर्न सक्छ?",
                    "relevant_part_in_doc": "company_act_2063-2063-ch2-sec3-sub1",
                },
                {
                    "query": "हराएको दफा सम्बन्धी प्रश्न",
                    "relevant_part_in_doc": "company_act_2063-2063-missing-id",
                },
            ]
            original_gold_text = json.dumps(gold_entries, indent=2, ensure_ascii=False)
            gold_file.write_text(original_gold_text, encoding="utf-8")

            with patch.dict(os.environ, {"EXTRACTED_JSONS_DIR": str(extracted_dir)}):
                get_settings.cache_clear()
                corpus, queries, qrels = load_data(
                    tmp_path,
                    gold_path=gold_file,
                )

            expected_enriched = LegalChunkEmbedder.build_embedding_text(chunk)
            self.assertEqual(LegalChunkEmbedder._build_embedding_text(chunk), expected_enriched)
            self.assertEqual(corpus[chunk["id"]], expected_enriched)
            self.assertEqual(len(queries), 1)
            self.assertEqual(list(queries.values()), ["कम्पनी संस्थापना कसले गर्न सक्छ?"])
            self.assertEqual(qrels["q_0"], {chunk["id"]: 1})
            # Critical: gold_dataset.json must NOT be overwritten when an ID is missing
            self.assertEqual(gold_file.read_text(encoding="utf-8"), original_gold_text)

            # Opting out via use_enriched_text=False yields raw chunk["text"]
            raw_corpus, _, _ = load_data(
                tmp_path,
                corpus_path=corpus_file,
                gold_path=gold_file,
                use_enriched_text=False,
            )
            self.assertEqual(raw_corpus[chunk["id"]], chunk["text"])

    def test_evaluate_retrieval_computes_dense_sparse_hybrid_and_reranker_metrics(self) -> None:
        corpus = {"d1": "doc_1", "d2": "doc_2", "d3": "doc_3"}
        queries = {"q_0": "query_0", "q_1": "query_1"}
        qrels = {"q_0": {"d1": 1}, "q_1": {"d3": 1}}

        encoder = _StubEncoder(
            {
                "doc_1": ([1.0, 0.0, 0.0], {"a": 1.0}),
                "doc_2": ([0.0, 1.0, 0.0], {"b": 1.0}),
                "doc_3": ([0.0, 0.0, 1.0], {"c": 1.0}),
                "query_0": ([0.9, 0.1, 0.0], {"a": 0.2, "b": 1.0}),
                "query_1": ([0.2, 0.8, 0.5], {"b": 1.0, "c": 0.5}),
            }
        )

        # Without reranker
        results_no_rerank = evaluate_retrieval(
            corpus,
            queries,
            qrels,
            encoder,
            k_values=[1, 3],
        )
        expected_metric_keys = {"Recall@1", "Recall@3", "MRR@3", "NDCG@3"}
        self.assertEqual(set(results_no_rerank.keys()), {"dense", "sparse", "hybrid"})
        for method_metrics in results_no_rerank.values():
            self.assertEqual(set(method_metrics.keys()), expected_metric_keys)
        self.assertAlmostEqual(results_no_rerank["dense"]["Recall@1"], 0.5)
        self.assertAlmostEqual(results_no_rerank["dense"]["Recall@3"], 1.0)
        self.assertAlmostEqual(results_no_rerank["dense"]["MRR@3"], 0.75)
        self.assertAlmostEqual(results_no_rerank["dense"]["NDCG@3"], round((1.0 + 1.0 / math.log2(3)) / 2, 6))
        self.assertAlmostEqual(results_no_rerank["sparse"]["Recall@1"], 0.0)
        self.assertAlmostEqual(results_no_rerank["sparse"]["Recall@3"], 1.0)
        self.assertAlmostEqual(results_no_rerank["sparse"]["MRR@3"], 0.5)
        self.assertAlmostEqual(results_no_rerank["hybrid"]["Recall@1"], 0.5)
        self.assertAlmostEqual(results_no_rerank["hybrid"]["Recall@3"], 1.0)
        self.assertAlmostEqual(results_no_rerank["hybrid"]["MRR@3"], 0.75)

        # With reranker (top_n=2 limits candidate list passed to reranker)
        seen_candidates: list[tuple[str, list[str]]] = []

        def stub_reranker(query_text: str, doc_texts: list[str]) -> list[float]:
            seen_candidates.append((query_text, list(doc_texts)))
            score_map = {
                ("query_0", "doc_1"): 0.9,
                ("query_0", "doc_2"): 0.1,
                ("query_1", "doc_2"): 0.1,
                ("query_1", "doc_3"): 0.95,
            }
            return [score_map[(query_text, dt)] for dt in doc_texts]

        results_with_rerank = evaluate_retrieval(
            corpus,
            queries,
            qrels,
            encoder,
            reranker=stub_reranker,
            k_values=[1, 3],
            reranker_top_n=2,
        )
        self.assertIn("reranker", results_with_rerank)
        self.assertEqual(set(results_with_rerank["reranker"].keys()), expected_metric_keys)
        self.assertAlmostEqual(results_with_rerank["reranker"]["Recall@1"], 1.0)
        self.assertAlmostEqual(results_with_rerank["reranker"]["MRR@3"], 1.0)
        self.assertAlmostEqual(results_with_rerank["reranker"]["NDCG@3"], 1.0)
        self.assertEqual(
            seen_candidates,
            [("query_0", ["doc_1", "doc_2"]), ("query_1", ["doc_2", "doc_3"])],
        )

    def test_cli_resolves_model_saves_report_and_computes_baseline_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            corpus_file = tmp_path / "company_act_2063_dataset.json"
            chunks = [
                {
                    "id": "doc_a",
                    "type": "subsection",
                    "hierarchy": {"sec": 3, "sub": 1},
                    "text": "company incorporation rule",
                },
                {
                    "id": "doc_b",
                    "type": "subsection",
                    "hierarchy": {"sec": 4, "sub": 1},
                    "text": "application procedure",
                },
            ]
            corpus_file.write_text(
                json.dumps({"act_metadata": {"act_slug": "company_act_2063"}, "chunks": chunks}),
                encoding="utf-8",
            )

            gold_file = tmp_path / "gold_dataset.json"
            gold_file.write_text(
                json.dumps([{"query": "incorporation rule", "relevant_part_in_doc": "doc_a"}]),
                encoding="utf-8",
            )

            baseline_file = tmp_path / "baseline.json"
            baseline_file.write_text(
                json.dumps(
                    {
                        "config": {"embedding_model": "BAAI/bge-m3"},
                        "results": {
                            "dense": {"MRR@10": 0.4, "Recall@10": 0.5},
                            "sparse": {"MRR@10": 0.3, "Recall@10": 0.4},
                            "hybrid": {"MRR@10": 0.5, "Recall@10": 0.6},
                        },
                    }
                ),
                encoding="utf-8",
            )
            output_file = tmp_path / "tuned_report.json"

            stub_encoder = _StubEncoder(
                {
                    "company incorporation rule": ([1.0, 0.0], {"inc": 1.0}),
                    "application procedure": ([0.0, 1.0], {"app": 1.0}),
                    "उपदफा: (1) | company incorporation rule": ([1.0, 0.0], {"inc": 1.0}),
                    "उपदफा: (1) | application procedure": ([0.0, 1.0], {"app": 1.0}),
                    "incorporation rule": ([1.0, 0.0], {"inc": 1.0}),
                }
            )

            stdout_buf = io.StringIO()
            with (
                patch("src.embedding.embedder.BGEM3FlagModel", return_value=stub_encoder) as mock_bgem3,
                patch(
                    "src.evaluation.evaluate_bge_m3.LegalChunkEmbedder",
                    wraps=LegalChunkEmbedder,
                ) as mock_embedder_cls,
                patch(
                    "src.evaluation.evaluate_bge_m3.detect_device",
                    return_value={"device": "cpu", "use_fp16": False, "batch_size": 8},
                ),
                patch.dict(os.environ, {"EMBEDDING_MODEL": "checkpoints/eval-from-settings"}),
                redirect_stdout(stdout_buf),
            ):
                get_settings.cache_clear()
                main(
                    [
                        "--corpus",
                        str(corpus_file),
                        "--gold",
                        str(gold_file),
                        "--output",
                        str(output_file),
                        "--baseline",
                        str(baseline_file),
                        "--skip-reranker",
                        "--raw-text",
                        "--top-n",
                        "50",
                    ]
                )

            mock_embedder_cls.assert_called_once_with(
                model_name="checkpoints/eval-from-settings",
                device="cpu",
                batch_size=8,
                show_progress=False,
            )
            self.assertEqual(mock_bgem3.call_args.args[0], "checkpoints/eval-from-settings")
            self.assertEqual(mock_bgem3.call_args.kwargs["device"], "cpu")
            saved = json.loads(output_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["config"]["embedding_model"], "checkpoints/eval-from-settings")
            self.assertTrue(saved["config"]["reranker_skipped"])
            self.assertEqual(saved["config"]["reranker_top_n"], 50)
            self.assertFalse(saved["config"]["use_enriched_text"])
            self.assertEqual(set(saved["results"].keys()), {"dense", "sparse", "hybrid"})
            self.assertEqual(saved["config"]["k_values"], [1, 3, 5, 10])
            self.assertEqual(
                set(saved["results"]["dense"].keys()),
                {"Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR@10", "NDCG@10"},
            )
            self.assertAlmostEqual(saved["delta_vs_baseline"]["dense"]["MRR@10"], 0.6)
            self.assertAlmostEqual(saved["delta_vs_baseline"]["hybrid"]["Recall@10"], 0.4)
            printed = stdout_buf.getvalue()
            self.assertIn("DELTA VS BASELINE", printed.upper())
            self.assertIn("Recall@1 (Top-1)", printed)
            for removed in ("HitRate", "MAP@", "Precision@"):
                self.assertNotIn(removed, printed)

            # Explicit --model overrides Settings.EMBEDDING_MODEL
            output_override = tmp_path / "override_report.json"
            with (
                patch("src.embedding.embedder.BGEM3FlagModel", return_value=stub_encoder) as mock_bgem3,
                patch.dict(os.environ, {"EMBEDDING_MODEL": "checkpoints/eval-from-settings"}),
                redirect_stdout(io.StringIO()),
            ):
                get_settings.cache_clear()
                main(
                    [
                        "--model",
                        "custom/explicit-eval-model",
                        "--corpus",
                        str(corpus_file),
                        "--gold",
                        str(gold_file),
                        "--output",
                        str(output_override),
                        "--skip-reranker",
                    ]
                )
            self.assertEqual(mock_bgem3.call_args.args[0], "custom/explicit-eval-model")

            # Unit test compute_baseline_deltas directly including reranker
            deltas = compute_baseline_deltas(
                {"reranker": {"MRR@10": 0.75, "NDCG@10": 0.80}},
                {"reranker": {"MRR@10": 0.50, "NDCG@10": 0.60}},
            )
            self.assertEqual(deltas["reranker"]["MRR@10"], 0.25)
            self.assertEqual(deltas["reranker"]["NDCG@10"], 0.20)

    def test_detect_device_handles_total_memory_and_total_mem_attributes(self) -> None:
        with (
            patch("src.evaluation.evaluate_bge_m3.torch.cuda.is_available", return_value=True),
            patch("src.evaluation.evaluate_bge_m3.torch.cuda.get_device_name", return_value="Mock GPU"),
            patch(
                "src.evaluation.evaluate_bge_m3.torch.cuda.get_device_properties",
                return_value=SimpleNamespace(total_memory=8 * (1024**3)),
            ),
            redirect_stdout(io.StringIO()) as buf_std,
        ):
            cfg = detect_device()
        self.assertEqual(cfg["device"], "cuda")
        self.assertIn("8.0 GB", buf_std.getvalue())

        with (
            patch("src.evaluation.evaluate_bge_m3.torch.cuda.is_available", return_value=True),
            patch("src.evaluation.evaluate_bge_m3.torch.cuda.get_device_name", return_value="Legacy GPU"),
            patch(
                "src.evaluation.evaluate_bge_m3.torch.cuda.get_device_properties",
                return_value=SimpleNamespace(total_mem=4 * (1024**3)),
            ),
            redirect_stdout(io.StringIO()) as buf_legacy,
        ):
            cfg_legacy = detect_device()
        self.assertEqual(cfg_legacy["device"], "cuda")
        self.assertIn("4.0 GB", buf_legacy.getvalue())

    def test_reranker_top_n_non_positive_raises_value_error(self) -> None:
        encoder = _StubEncoder({"d1": ([1.0], {"a": 1.0}), "q0": ([1.0], {"a": 1.0})})
        for invalid_n in (0, -5):
            with self.assertRaisesRegex(ValueError, "reranker_top_n"):
                evaluate_retrieval(
                    {"d1": "d1"},
                    {"q_0": "q0"},
                    {"q_0": {"d1": 1}},
                    encoder,
                    reranker_top_n=invalid_n,
                )
            with self.assertRaisesRegex(ValueError, "reranker_top_n"):
                main(["--top-n", str(invalid_n), "--skip-reranker"])

    def test_missing_or_malformed_baseline_reports_clean_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            corpus_file = tmp_path / "company_act_2063_dataset.json"
            corpus_file.write_text(
                json.dumps(
                    {
                        "act_metadata": {"act_slug": "company_act_2063"},
                        "chunks": [{"id": "doc_a", "type": "subsection", "hierarchy": {"sec": 3}, "text": "rule"}],
                    }
                ),
                encoding="utf-8",
            )
            gold_file = tmp_path / "gold_dataset.json"
            gold_file.write_text(
                json.dumps([{"query": "rule", "relevant_part_in_doc": "doc_a"}]),
                encoding="utf-8",
            )

            missing_baseline = tmp_path / "missing_baseline.json"
            with self.assertRaises(FileNotFoundError):
                load_baseline_results(missing_baseline)

            buf_missing = io.StringIO()
            with redirect_stdout(buf_missing), self.assertRaises(SystemExit) as ctx_missing:
                main(
                    [
                        "--corpus",
                        str(corpus_file),
                        "--gold",
                        str(gold_file),
                        "--baseline",
                        str(missing_baseline),
                        "--skip-reranker",
                    ]
                )
            self.assertEqual(ctx_missing.exception.code, 1)
            self.assertIn("ERROR:", buf_missing.getvalue())
            self.assertIn("Baseline report not found", buf_missing.getvalue())

            malformed_baseline = tmp_path / "malformed_baseline.json"
            malformed_baseline.write_text("{not valid json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Malformed baseline JSON"):
                load_baseline_results(malformed_baseline)

            buf_malformed = io.StringIO()
            with redirect_stdout(buf_malformed), self.assertRaises(SystemExit) as ctx_malformed:
                main(
                    [
                        "--corpus",
                        str(corpus_file),
                        "--gold",
                        str(gold_file),
                        "--baseline",
                        str(malformed_baseline),
                        "--skip-reranker",
                    ]
                )
            self.assertEqual(ctx_malformed.exception.code, 1)
            self.assertIn("ERROR:", buf_malformed.getvalue())
            self.assertIn("Malformed baseline JSON", buf_malformed.getvalue())

            bad_schema_baseline = tmp_path / "bad_schema_baseline.json"
            bad_schema_baseline.write_text(json.dumps({"results": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Malformed baseline report"):
                load_baseline_results(bad_schema_baseline)

    def test_compute_all_metrics_schema_and_edge_cases(self) -> None:
        self.assertEqual(K_VALUES, [1, 3, 5, 10])

        # Invalid k_values raise ValueError
        for bad_k in ([], [0], [-1, 5]):
            with self.assertRaisesRegex(ValueError, "k_values"):
                compute_all_metrics({}, {}, bad_k)

        # Unsorted / duplicate k_values are normalized cleanly and return zeros with no matched queries
        empty_metrics = compute_all_metrics({"q0": {"d1": 1.0}}, {}, [10, 1, 5, 1, 3])
        self.assertEqual(
            list(empty_metrics.keys()),
            ["Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR@10", "NDCG@10"],
        )
        self.assertTrue(all(v == 0.0 for v in empty_metrics.values()))

        # Graded relevance & multi-gold: NDCG and Recall work, removed metrics stay absent
        run = {"q0": {"d1": 0.9, "d2": 0.8, "d3": 0.1}}
        qrels = {"q0": {"d1": 1, "d2": 2}}
        graded = compute_all_metrics(run, qrels, [1, 3])
        self.assertEqual(set(graded.keys()), {"Recall@1", "Recall@3", "MRR@3", "NDCG@3"})
        expected_dcg = (2**1 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
        expected_idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
        self.assertAlmostEqual(graded["Recall@1"], 0.5)
        self.assertAlmostEqual(graded["Recall@3"], 1.0)
        self.assertAlmostEqual(graded["MRR@3"], 1.0)
        self.assertAlmostEqual(graded["NDCG@3"], round(expected_dcg / expected_idcg, 6))


if __name__ == "__main__":
    unittest.main()
