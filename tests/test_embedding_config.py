import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.config import Settings, get_settings
from src.embedding.embedder import DEFAULT_MODEL_NAME, LegalChunkEmbedder
from src.rag.rag_pipeline import RAGPipeline


class TestEmbeddingModelConfig(unittest.TestCase):
    def setUp(self) -> None:
        get_settings.cache_clear()

    def tearDown(self) -> None:
        get_settings.cache_clear()

    def test_settings_embedding_model_default_and_env_override(self) -> None:
        env_without_model = {
            k: v for k, v in os.environ.items() if k not in {"EMBEDDING_MODEL", "ENABLE_RERANK"}
        }
        with patch.dict(os.environ, env_without_model, clear=True):
            default_settings = Settings(_env_file=None)
            self.assertEqual(default_settings.EMBEDDING_MODEL, "BAAI/bge-m3")
            self.assertFalse(default_settings.ENABLE_RERANK)

        with patch.dict(os.environ, {"EMBEDDING_MODEL": "models/bge-m3-nepali-lora"}):
            get_settings.cache_clear()
            overridden = get_settings()
            self.assertEqual(overridden.EMBEDDING_MODEL, "models/bge-m3-nepali-lora")

        env_example = Path(__file__).resolve().parent.parent / ".env.example"
        self.assertIn("EMBEDDING_MODEL=", env_example.read_text(encoding="utf-8"))

    def test_embedder_uses_settings_embedding_model_and_allows_explicit_override(self) -> None:
        with patch("src.embedding.embedder.BGEM3FlagModel", return_value=MagicMock()) as mock_bgem3:
            with patch.dict(os.environ, {"EMBEDDING_MODEL": "checkpoints/bge-m3-nepali-lora"}):
                get_settings.cache_clear()
                embedder = LegalChunkEmbedder(device="cpu", show_progress=False)

            mock_bgem3.assert_called_once_with(
                "checkpoints/bge-m3-nepali-lora",
                use_fp16=False,
                device="cpu",
            )
            self.assertEqual(embedder.model_name, "checkpoints/bge-m3-nepali-lora")

        with patch("src.embedding.embedder.BGEM3FlagModel", return_value=MagicMock()) as mock_bgem3:
            with patch.dict(os.environ, {"EMBEDDING_MODEL": "checkpoints/bge-m3-nepali-lora"}):
                get_settings.cache_clear()
                embedder = LegalChunkEmbedder(
                    model_name="custom/explicit-override",
                    device="cpu",
                    show_progress=False,
                )

            mock_bgem3.assert_called_once_with(
                "custom/explicit-override",
                use_fp16=False,
                device="cpu",
            )
            self.assertEqual(embedder.model_name, "custom/explicit-override")

        with patch("src.embedding.embedder.BGEM3FlagModel", return_value=MagicMock()) as mock_bgem3:
            with patch.dict(os.environ, {"EMBEDDING_MODEL": ""}):
                get_settings.cache_clear()
                embedder = LegalChunkEmbedder(device="cpu", show_progress=False)

            mock_bgem3.assert_called_once_with(
                DEFAULT_MODEL_NAME,
                use_fp16=False,
                device="cpu",
            )
            self.assertEqual(embedder.model_name, DEFAULT_MODEL_NAME)

    def test_rag_pipeline_uses_configured_embedding_model_and_logs_active_model(self) -> None:
        mock_store = MagicMock()
        mock_llm = MagicMock()
        mock_verifier = MagicMock()
        with (
            patch("src.embedding.embedder.BGEM3FlagModel", return_value=MagicMock()) as mock_bgem3,
            patch.dict(os.environ, {"EMBEDDING_MODEL": "checkpoints/tuned-m3", "ENABLE_RERANK": "false"}),
            self.assertLogs("src.rag.rag_pipeline", level="INFO") as cm,
        ):
            get_settings.cache_clear()
            rag = RAGPipeline(
                vector_store=mock_store,
                llm_client=mock_llm,
                verifier=mock_verifier,
                use_graph=False,
                use_reranker=False,
                helper_llm_client=mock_llm,
            )

        self.assertEqual(rag.embedder.model_name, "checkpoints/tuned-m3")
        self.assertEqual(mock_bgem3.call_args.args[0], "checkpoints/tuned-m3")
        joined_logs = "\n".join(cm.output)
        self.assertIn("checkpoints/tuned-m3", joined_logs)
        self.assertNotIn("BGE-M3", joined_logs)

    def test_ingest_cli_honors_embedding_model_and_reports_active_model(self) -> None:
        import src.cli.ingest as ingest_cli

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "sample_act_dataset.json"
            dataset_path.write_text(
                json.dumps(
                    {
                        "act_metadata": {"act_slug": "sample_act"},
                        "chunks": [
                            {
                                "id": "sample-1-sec1",
                                "type": "section",
                                "hierarchy": {"sec": 1},
                                "text": "नमुना कानुनी व्यवस्था पाठ।",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            import numpy as np

            mock_model = MagicMock()
            mock_model.encode.return_value = {
                "dense_vecs": np.zeros((1, 4), dtype=np.float32),
                "lexical_weights": [{"1": 0.5}],
            }
            mock_store = MagicMock()
            mock_store.upsert_chunks.return_value = 1
            mock_store.get_collection_info.return_value = {
                "name": "nepali_laws",
                "points_count": 1,
                "status": "green",
            }

            stdout_buf = io.StringIO()
            with (
                patch("src.embedding.embedder.BGEM3FlagModel", return_value=mock_model) as mock_bgem3,
                patch.object(ingest_cli, "QdrantVectorStore", return_value=mock_store),
                patch.object(ingest_cli, "EXTRACTED_JSONS_DIR", tmpdir),
                patch.dict(os.environ, {"EMBEDDING_MODEL": "checkpoints/ingest-tuned"}),
                patch.object(sys, "argv", ["ingest.py", "--force"]),
                redirect_stdout(stdout_buf),
            ):
                get_settings.cache_clear()
                ingest_cli.main()

            self.assertEqual(mock_bgem3.call_args.args[0], "checkpoints/ingest-tuned")
            self.assertIn("checkpoints/ingest-tuned", stdout_buf.getvalue())

    def test_search_and_rag_chat_clis_report_active_embedding_model(self) -> None:
        import src.cli.rag_chat as rag_chat_cli
        import src.cli.search as search_cli

        mock_model = MagicMock()
        import numpy as np

        mock_model.encode.return_value = {
            "dense_vecs": np.zeros((1, 4), dtype=np.float32),
            "lexical_weights": [{"1": 0.5}],
        }
        mock_store = MagicMock()
        mock_store.search.return_value = []

        search_out = io.StringIO()
        with (
            patch("src.embedding.embedder.BGEM3FlagModel", return_value=mock_model) as mock_bgem3,
            patch.object(search_cli, "QdrantVectorStore", return_value=mock_store),
            patch.dict(os.environ, {"EMBEDDING_MODEL": "checkpoints/search-tuned", "ENABLE_RERANK": "false"}),
            patch.object(sys, "argv", ["search.py", "-q", "कम्पनी दर्ता", "--no-rerank"]),
            redirect_stdout(search_out),
        ):
            get_settings.cache_clear()
            search_cli.main()

        self.assertEqual(mock_bgem3.call_args.args[0], "checkpoints/search-tuned")
        self.assertIn("checkpoints/search-tuned", search_out.getvalue())
        self.assertNotIn("BAAI/bge-m3", search_out.getvalue())

        mock_llm = MagicMock()
        mock_llm.model = "fake-llm"
        mock_pipeline = MagicMock()
        mock_pipeline.answer_stream.return_value = iter(["OK"])
        mock_pipeline._last_citations = []

        chat_out = io.StringIO()
        with (
            patch("src.embedding.embedder.BGEM3FlagModel", return_value=mock_model) as mock_bgem3,
            patch("src.embedding.vector_store.QdrantVectorStore", return_value=mock_store),
            patch("src.llm.llm_client.create_llm_client", return_value=mock_llm),
            patch.object(rag_chat_cli, "RAGPipeline", return_value=mock_pipeline),
            patch.dict(os.environ, {"EMBEDDING_MODEL": "checkpoints/chat-tuned"}),
            patch.object(sys, "argv", ["rag_chat.py", "-q", "कम्पनी दर्ता", "--no-graph"]),
            redirect_stdout(chat_out),
        ):
            get_settings.cache_clear()
            rag_chat_cli.main()

        self.assertEqual(mock_bgem3.call_args.args[0], "checkpoints/chat-tuned")
        self.assertIn("checkpoints/chat-tuned", chat_out.getvalue())
        self.assertNotIn("BGE-M3", chat_out.getvalue())

    def test_web_lifespan_honors_configured_embedding_model(self) -> None:
        import asyncio

        try:
            import web.main as web_main
        except ModuleNotFoundError:
            self.skipTest("fastapi not installed in current test environment")

        mock_store = MagicMock()
        mock_llm = MagicMock()
        mock_pipeline = MagicMock()
        mock_pipeline.graph_store = None
        mock_agent = MagicMock()

        async def _run_lifespan() -> None:
            async with web_main.lifespan(web_main.app):
                pass

        web_out = io.StringIO()
        with (
            patch("src.embedding.embedder.BGEM3FlagModel", return_value=MagicMock()) as mock_bgem3,
            patch("src.embedding.reranker.CrossEncoderReranker", side_effect=AssertionError("reranker should not load")),
            patch.object(web_main, "session_store", MagicMock()),
            patch.object(web_main, "QdrantVectorStore", return_value=mock_store),
            patch.object(web_main, "create_llm_client", return_value=mock_llm),
            patch.object(web_main, "create_helper_llm_client", return_value=mock_llm),
            patch.object(web_main, "RAGPipeline", return_value=mock_pipeline),
            patch.object(web_main, "LegalAgent", return_value=mock_agent),
            patch.dict(
                os.environ,
                {
                    "EMBEDDING_MODEL": "checkpoints/web-tuned",
                    "ENABLE_RERANK": "false",
                    "USE_GRAPH": "false",
                },
            ),
            redirect_stdout(web_out),
        ):
            get_settings.cache_clear()
            asyncio.run(_run_lifespan())

        self.assertEqual(mock_bgem3.call_args.args[0], "checkpoints/web-tuned")
        self.assertIn("checkpoints/web-tuned", web_out.getvalue())

    def test_web_lifespan_loads_reranker_only_when_enabled(self) -> None:
        import asyncio

        try:
            import web.main as web_main
        except ModuleNotFoundError:
            self.skipTest("fastapi not installed in current test environment")

        mock_store = MagicMock()
        mock_llm = MagicMock()
        mock_pipeline = MagicMock()
        mock_pipeline.graph_store = None
        mock_agent = MagicMock()
        mock_reranker = MagicMock()

        async def _run_lifespan() -> None:
            async with web_main.lifespan(web_main.app):
                pass

        with (
            patch("src.embedding.embedder.BGEM3FlagModel", return_value=MagicMock()),
            patch("src.embedding.reranker.CrossEncoderReranker", return_value=mock_reranker) as mock_ce,
            patch.object(web_main, "session_store", MagicMock()),
            patch.object(web_main, "QdrantVectorStore", return_value=mock_store),
            patch.object(web_main, "create_llm_client", return_value=mock_llm),
            patch.object(web_main, "create_helper_llm_client", return_value=mock_llm),
            patch.object(web_main, "RAGPipeline", return_value=mock_pipeline) as mock_rag_cls,
            patch.object(web_main, "LegalAgent", return_value=mock_agent),
            patch.dict(os.environ, {"ENABLE_RERANK": "true", "USE_GRAPH": "false"}),
        ):
            get_settings.cache_clear()
            asyncio.run(_run_lifespan())

        mock_ce.assert_called_once_with()
        self.assertIs(mock_rag_cls.call_args.kwargs["reranker"], mock_reranker)
        self.assertTrue(mock_rag_cls.call_args.kwargs["use_reranker"])


if __name__ == "__main__":
    unittest.main()
