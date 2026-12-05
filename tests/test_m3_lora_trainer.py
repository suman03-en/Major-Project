import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


class TestM3LoraPresets(unittest.TestCase):
    def test_free_pilot_and_pro_full_presets_match_spec(self) -> None:
        from src.training.m3_lora_trainer import PRESETS, TrainingPreset, resolve_preset

        self.assertIn("free_pilot", PRESETS)
        self.assertIn("pro_full", PRESETS)

        free = PRESETS["free_pilot"]
        self.assertIsInstance(free, TrainingPreset)
        self.assertEqual(free.train_group_size, 4)
        self.assertEqual(free.query_max_len, 128)
        self.assertEqual(free.passage_max_len, 384)
        self.assertEqual(free.per_device_train_batch_size, 2)
        self.assertEqual(free.gradient_accumulation_steps, 16)
        self.assertEqual(free.num_train_epochs, 2)
        self.assertAlmostEqual(free.learning_rate, 1e-4)
        self.assertAlmostEqual(free.temperature, 0.02)
        self.assertEqual(free.lora_r, 8)
        self.assertEqual(free.lora_alpha, 16)
        self.assertAlmostEqual(free.lora_dropout, 0.05)
        self.assertTrue(free.fp16)
        self.assertTrue(free.gradient_checkpointing)
        self.assertTrue(free.unified_finetuning)
        self.assertTrue(free.use_self_distill)
        self.assertEqual(free.sub_batch_size, 4)

        pro = PRESETS["pro_full"]
        self.assertEqual(pro.train_group_size, 8)
        self.assertEqual(pro.query_max_len, 128)
        self.assertEqual(pro.passage_max_len, 512)
        self.assertEqual(pro.per_device_train_batch_size, 4)
        self.assertEqual(pro.gradient_accumulation_steps, 8)
        self.assertEqual(pro.num_train_epochs, 4)
        self.assertAlmostEqual(pro.learning_rate, 5e-5)
        self.assertAlmostEqual(pro.temperature, 0.02)
        self.assertEqual(pro.lora_r, 16)
        self.assertEqual(pro.lora_alpha, 32)
        self.assertAlmostEqual(pro.lora_dropout, 0.05)
        self.assertTrue(pro.fp16)
        self.assertTrue(pro.gradient_checkpointing)
        self.assertTrue(pro.unified_finetuning)
        self.assertTrue(pro.use_self_distill)
        self.assertEqual(pro.sub_batch_size, 8)

        overridden = resolve_preset("free_pilot", learning_rate=3e-5, num_train_epochs=3, lora_r=12)
        self.assertAlmostEqual(overridden.learning_rate, 3e-5)
        self.assertEqual(overridden.num_train_epochs, 3)
        self.assertEqual(overridden.lora_r, 12)
        self.assertEqual(overridden.passage_max_len, 384)

        with self.assertRaises(ValueError):
            resolve_preset("unknown_preset")

        with self.assertRaises(ValueError):
            resolve_preset("free_pilot", train_group_size=1)

        with self.assertRaisesRegex(ValueError, "sub_batch_size"):
            resolve_preset("free_pilot", sub_batch_size=0)

        with self.assertRaisesRegex(ValueError, "sub_batch_size"):
            resolve_preset("free_pilot", sub_batch_size=-1)

        with self.assertRaisesRegex(ValueError, "warmup_ratio"):
            resolve_preset("free_pilot", warmup_ratio=-0.1)

        with self.assertRaisesRegex(ValueError, "warmup_ratio"):
            resolve_preset("free_pilot", warmup_ratio=1.2)

        # Boundary values should succeed
        from dataclasses import replace

        from src.training.m3_lora_trainer import _validate_preset

        _validate_preset(replace(free, sub_batch_size=None))
        self.assertAlmostEqual(resolve_preset("free_pilot", warmup_ratio=0.0).warmup_ratio, 0.0)
        self.assertAlmostEqual(resolve_preset("free_pilot", warmup_ratio=1.0).warmup_ratio, 1.0)


class TestFlagEmbeddingArgsAndDryRun(unittest.TestCase):
    def test_build_flagembedding_args_populates_real_m3_dataclasses(self) -> None:
        from FlagEmbedding.finetune.embedder.encoder_only.m3 import (
            EncoderOnlyEmbedderM3DataArguments,
            EncoderOnlyEmbedderM3ModelArguments,
            EncoderOnlyEmbedderM3TrainingArguments,
        )

        from src.training.m3_lora_trainer import (
            build_flagembedding_args,
            resolve_preset,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            train_file = Path(tmpdir) / "pilot_train.jsonl"
            train_file.write_text('{"query": "q", "pos": ["p"], "neg": ["n"]}\n', encoding="utf-8")
            out_dir = Path(tmpdir) / "out"

            preset = resolve_preset("free_pilot")
            model_args, data_args, training_args = build_flagembedding_args(
                preset,
                train_data=[str(train_file)],
                output_dir=str(out_dir),
            )

            self.assertIsInstance(model_args, EncoderOnlyEmbedderM3ModelArguments)
            self.assertIsInstance(data_args, EncoderOnlyEmbedderM3DataArguments)
            self.assertIsInstance(training_args, EncoderOnlyEmbedderM3TrainingArguments)

            self.assertEqual(model_args.model_name_or_path, "BAAI/bge-m3")
            self.assertEqual(data_args.train_data, [str(train_file)])
            self.assertEqual(data_args.train_group_size, 4)
            self.assertEqual(data_args.query_max_len, 128)
            self.assertEqual(data_args.passage_max_len, 384)
            self.assertTrue(training_args.unified_finetuning)
            self.assertTrue(training_args.use_self_distill)
            self.assertTrue(training_args.fp16)
            self.assertTrue(training_args.gradient_checkpointing)
            self.assertEqual(training_args.sub_batch_size, 4)
            self.assertEqual(training_args.per_device_train_batch_size, 2)
            self.assertEqual(training_args.gradient_accumulation_steps, 16)
            self.assertAlmostEqual(training_args.learning_rate, 1e-4)
            self.assertAlmostEqual(training_args.temperature, 0.02)

    def test_cli_dry_run_with_overrides_prints_json_without_loading_model(self) -> None:
        from src.training.m3_lora_trainer import main

        with tempfile.TemporaryDirectory() as tmpdir:
            train_file = Path(tmpdir) / "train.jsonl"
            train_file.write_text('{"query": "q", "pos": ["p"], "neg": ["n"]}\n', encoding="utf-8")
            out_dir = Path(tmpdir) / "checkpoints"

            buf = io.StringIO()
            argv = [
                "m3_lora_trainer.py",
                "--preset",
                "pro_full",
                "--train-data",
                str(train_file),
                "--output-dir",
                str(out_dir),
                "--learning-rate",
                "3e-5",
                "--epochs",
                "5",
                "--max-passage-len",
                "448",
                "--lora-r",
                "12",
                "--lora-alpha",
                "24",
                "--dry-run",
            ]
            with (
                patch("FlagEmbedding.finetune.embedder.encoder_only.m3.EncoderOnlyEmbedderM3Runner.get_model") as mock_get_model,
                patch.object(sys, "argv", argv),
                redirect_stdout(buf),
            ):
                main()

            mock_get_model.assert_not_called()
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["preset"]["name"], "pro_full")
            self.assertAlmostEqual(payload["training_args"]["learning_rate"], 3e-5)
            self.assertEqual(payload["training_args"]["num_train_epochs"], 5.0)
            self.assertEqual(payload["data_args"]["passage_max_len"], 448)
            self.assertEqual(payload["data_args"]["train_group_size"], 8)
            self.assertTrue(payload["training_args"]["unified_finetuning"])
            self.assertTrue(payload["training_args"]["use_self_distill"])
            self.assertEqual(payload["lora_config"]["r"], 12)
            self.assertEqual(payload["lora_config"]["lora_alpha"], 24)
            self.assertEqual(payload["lora_config"]["target_modules"], ["query", "key", "value", "dense"])

    def test_cli_dry_run_requires_and_validates_train_data(self) -> None:
        from src.training.m3_lora_trainer import main

        with tempfile.TemporaryDirectory() as tmpdir:
            missing_file = Path(tmpdir) / "does_not_exist.jsonl"
            with (
                patch.object(sys, "argv", ["m3_lora_trainer.py", "--dry-run"]),
                patch("sys.stderr", new_callable=io.StringIO),
                self.assertRaises(SystemExit) as ctx,
            ):
                main()
            self.assertEqual(ctx.exception.code, 2)

            with (
                patch.object(
                    sys,
                    "argv",
                    ["m3_lora_trainer.py", "--dry-run", "--train-data", str(missing_file)],
                ),
                self.assertRaises(FileNotFoundError),
            ):
                main()


class TestDistAndLoraWrapping(unittest.TestCase):
    def test_ensure_single_process_dist_initializes_only_when_needed(self) -> None:
        from src.training.m3_lora_trainer import ensure_single_process_dist

        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=False),
            patch("torch.distributed.init_process_group") as mock_init,
            patch("torch.cuda.is_available", return_value=False),
        ):
            initialized = ensure_single_process_dist()

        self.assertTrue(initialized)
        mock_init.assert_called_once()
        kwargs = mock_init.call_args.kwargs
        self.assertEqual(kwargs["backend"], "gloo")
        self.assertEqual(kwargs["rank"], 0)
        self.assertEqual(kwargs["world_size"], 1)

        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.init_process_group") as mock_init,
        ):
            initialized_again = ensure_single_process_dist()

        self.assertFalse(initialized_again)
        mock_init.assert_not_called()

    def test_apply_m3_lora_wraps_encoder_and_keeps_m3_heads_trainable(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import XLMRobertaConfig, XLMRobertaModel

        from src.training.m3_lora_trainer import apply_m3_lora, resolve_preset

        cfg = XLMRobertaConfig(
            vocab_size=64,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
        encoder = XLMRobertaModel(cfg)
        colbert_linear = torch.nn.Linear(16, 16)
        sparse_linear = torch.nn.Linear(16, 1)
        # Even if heads were frozen beforehand, apply_m3_lora must keep them trainable
        for p in colbert_linear.parameters():
            p.requires_grad = False

        base_model = {
            "model": encoder,
            "colbert_linear": colbert_linear,
            "sparse_linear": sparse_linear,
        }
        preset = resolve_preset("free_pilot", lora_r=4, lora_alpha=8)
        stats = apply_m3_lora(base_model, preset, unified_finetuning=True)

        self.assertIsInstance(base_model["model"], PeftModel)
        self.assertTrue(all(p.requires_grad for p in base_model["colbert_linear"].parameters()))
        self.assertTrue(all(p.requires_grad for p in base_model["sparse_linear"].parameters()))

        lora_trainable = [
            name for name, p in base_model["model"].named_parameters() if p.requires_grad
        ]
        self.assertTrue(lora_trainable)
        self.assertTrue(all("lora_" in name for name in lora_trainable))
        self.assertGreater(stats["lora_trainable_params"], 0)
        self.assertGreater(stats["head_trainable_params"], 0)
        self.assertEqual(
            stats["trainable_params"],
            stats["lora_trainable_params"] + stats["head_trainable_params"],
        )


def _create_tiny_local_m3_base(base_dir: Path) -> None:
    """Create a tiny local BGE-M3-compatible model + tokenizer without network downloads."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

    vocab = {
        "[CLS]": 0,
        "[PAD]": 1,
        "[SEP]": 2,
        "[UNK]": 3,
        "company": 4,
        "act": 5,
        "section": 6,
        "share": 7,
        "transfer": 8,
        "director": 9,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        cls_token="[CLS]",
        pad_token="[PAD]",
        sep_token="[SEP]",
        eos_token="[SEP]",
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(str(base_dir))

    cfg = XLMRobertaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        pad_token_id=1,
    )
    encoder = XLMRobertaModel(cfg)
    encoder.save_pretrained(str(base_dir))

    colbert_linear = torch.nn.Linear(16, 16)
    sparse_linear = torch.nn.Linear(16, 1)
    torch.save(colbert_linear.state_dict(), base_dir / "colbert_linear.pt")
    torch.save(sparse_linear.state_dict(), base_dir / "sparse_linear.pt")


class TestMergeValidationAndTrainingPipeline(unittest.TestCase):
    def test_validate_merged_checkpoint_dir_catches_missing_and_unmerged_files(self) -> None:
        from src.training.m3_lora_trainer import validate_merged_checkpoint_dir

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "merged"
            ckpt.mkdir()
            (ckpt / "config.json").write_text("{}", encoding="utf-8")
            (ckpt / "model.safetensors").write_bytes(b"weights")
            (ckpt / "tokenizer.json").write_text("{}", encoding="utf-8")
            (ckpt / "colbert_linear.pt").write_bytes(b"colbert")
            (ckpt / "sparse_linear.pt").write_bytes(b"sparse")

            report = validate_merged_checkpoint_dir(ckpt)
            self.assertTrue(report["valid"])
            self.assertEqual(report["weights_file"], "model.safetensors")

            # Missing sparse_linear.pt must fail loudly
            (ckpt / "sparse_linear.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                validate_merged_checkpoint_dir(ckpt)
            (ckpt / "sparse_linear.pt").write_bytes(b"sparse")

            # Unmerged adapter_config.json must fail loudly
            (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_merged_checkpoint_dir(ckpt)

    def test_train_m3_lora_and_merge_only_cli_produce_loadable_m3_checkpoint(self) -> None:
        import torch.distributed as dist
        from FlagEmbedding import BGEM3FlagModel

        from src.training import (
            main,
            merge_and_export_m3_checkpoint,
            train_m3_lora,
            validate_merged_checkpoint_dir,
        )
        from src.training.m3_lora_trainer import resolve_preset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base_dir = root / "tiny_base_m3"
            _create_tiny_local_m3_base(base_dir)

            train_file = root / "train.jsonl"
            rows = [
                {
                    "query": "company act section",
                    "pos": ["company act section share"],
                    "neg": ["director transfer"],
                },
                {
                    "query": "share transfer",
                    "pos": ["share transfer section"],
                    "neg": ["company director"],
                },
            ]
            train_file.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
            )

            adapter_dir = root / "adapter_out"
            merged_dir = root / "merged_out"

            preset = resolve_preset(
                "free_pilot",
                model_name_or_path=str(base_dir),
                train_group_size=2,
                query_max_len=16,
                passage_max_len=24,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=1,
                num_train_epochs=1,
                lora_r=4,
                lora_alpha=8,
                fp16=False,
                gradient_checkpointing=False,
                sub_batch_size=2,
                logging_steps=1,
                save_strategy="no",
            )

            try:
                result = train_m3_lora(
                    preset,
                    train_data=[str(train_file)],
                    output_dir=adapter_dir,
                    merged_output_dir=merged_dir,
                )
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()

            self.assertTrue((adapter_dir / "adapter_config.json").exists())
            self.assertTrue((adapter_dir / "colbert_linear.pt").exists())
            self.assertTrue((adapter_dir / "sparse_linear.pt").exists())
            self.assertEqual(result["merged_output_dir"], str(merged_dir))

            validation = validate_merged_checkpoint_dir(merged_dir)
            self.assertTrue(validation["valid"])

            # Verify BGEM3FlagModel loads and encodes from the merged directory
            flag_model = BGEM3FlagModel(str(merged_dir), use_fp16=False, device="cpu")
            encoded = flag_model.encode(
                ["company act section"],
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
            self.assertEqual(encoded["dense_vecs"].shape, (1, 16))
            self.assertEqual(len(encoded["lexical_weights"]), 1)

            # Verify standalone merge_and_export_m3_checkpoint and --merge-only CLI
            remerged_dir = root / "remerged_direct"
            merge_and_export_m3_checkpoint(
                adapter_dir=adapter_dir,
                output_dir=remerged_dir,
                base_model_name_or_path=str(base_dir),
            )
            self.assertTrue(validate_merged_checkpoint_dir(remerged_dir)["valid"])

            cli_merged_dir = root / "remerged_cli"
            cli_argv = [
                "m3_lora_trainer.py",
                "--merge-only",
                "--adapter-dir",
                str(adapter_dir),
                "--base-model",
                str(base_dir),
                "--output-dir",
                str(cli_merged_dir),
            ]
            buf = io.StringIO()
            with patch.object(sys, "argv", cli_argv), redirect_stdout(buf):
                cli_result = main()
            self.assertEqual(cli_result["merged_output_dir"], str(cli_merged_dir))
            self.assertTrue(validate_merged_checkpoint_dir(cli_merged_dir)["valid"])

            # --merge-only --no-unified-finetuning passes require_m3_heads=False
            no_heads_dir = root / "merged_no_heads"
            with patch(
                "src.training.m3_lora_trainer.validate_merged_checkpoint_dir",
                wraps=validate_merged_checkpoint_dir,
            ) as mock_validate:
                no_heads_argv = [
                    "m3_lora_trainer.py",
                    "--merge-only",
                    "--no-unified-finetuning",
                    "--adapter-dir",
                    str(adapter_dir),
                    "--base-model",
                    str(base_dir),
                    "--output-dir",
                    str(no_heads_dir),
                ]
                with patch.object(sys, "argv", no_heads_argv), redirect_stdout(io.StringIO()):
                    no_heads_result = main()
                self.assertTrue(no_heads_result["validation"]["valid"])
                mock_validate.assert_called_once_with(no_heads_dir, require_m3_heads=False)

    def test_train_m3_lora_with_gradient_checkpointing_enabled_end_to_end(self) -> None:
        import torch.distributed as dist

        from src.training import train_m3_lora
        from src.training.m3_lora_trainer import resolve_preset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base_dir = root / "tiny_base_m3"
            _create_tiny_local_m3_base(base_dir)

            train_file = root / "train.jsonl"
            rows = [
                {
                    "query": "company act section",
                    "pos": ["company act section share"],
                    "neg": ["director transfer"],
                },
                {
                    "query": "share transfer",
                    "pos": ["share transfer section"],
                    "neg": ["company director"],
                },
            ]
            train_file.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
            )

            adapter_dir = root / "adapter_gc"
            merged_dir = root / "merged_gc"
            preset = resolve_preset(
                "free_pilot",
                model_name_or_path=str(base_dir),
                train_group_size=2,
                query_max_len=16,
                passage_max_len=24,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=1,
                num_train_epochs=1,
                lora_r=4,
                lora_alpha=8,
                fp16=False,
                gradient_checkpointing=True,
                sub_batch_size=2,
                logging_steps=1,
                save_strategy="no",
            )

            try:
                result = train_m3_lora(
                    preset,
                    train_data=[str(train_file)],
                    output_dir=adapter_dir,
                    merged_output_dir=merged_dir,
                )
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()

            self.assertEqual(result["merged_output_dir"], str(merged_dir))
            self.assertTrue(result["validation"]["valid"])
            self.assertIn("train_loss", result["train_metrics"])


if __name__ == "__main__":
    unittest.main()
