"""Google Colab BGE-M3 LoRA contrastive trainer, checkpoint merger, and CLI.

Wraps FlagEmbedding 1.3.3 ``encoder_only.m3`` with explicit ``peft`` LoRA
adapters on the XLM-RoBERTa encoder while keeping ``colbert_linear`` and
``sparse_linear`` trainable, single-process ``torch.distributed`` setup, and
``merge_and_unload()`` export for drop-in loading via ``Settings.EMBEDDING_MODEL``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingPreset:
    """Hyperparameter and LoRA preset for BGE-M3 unified contrastive training."""

    name: str
    description: str
    model_name_or_path: str = "BAAI/bge-m3"
    train_group_size: int = 4
    query_max_len: int = 128
    passage_max_len: int = 384
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    num_train_epochs: float = 2
    learning_rate: float = 1e-4
    temperature: float = 0.02
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("query", "key", "value", "dense")
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    unified_finetuning: bool = True
    use_self_distill: bool = True
    self_distill_start_step: int = -1
    sub_batch_size: int | None = 4
    warmup_ratio: float = 0.1
    logging_steps: int = 10
    save_strategy: str = "epoch"
    save_total_limit: int = 2
    seed: int = 42
    kd_loss_type: str = "kl_div"
    sentence_pooling_method: str = "cls"
    normalize_embeddings: bool = True
    colbert_dim: int = -1

    def to_dict(self) -> dict[str, Any]:
        """Serialize preset fields to a JSON-compatible dictionary."""
        data = asdict(self)
        data["lora_target_modules"] = list(self.lora_target_modules)
        return data


PRESETS: dict[str, TrainingPreset] = {
    "free_pilot": TrainingPreset(
        name="free_pilot",
        description="Colab Free T4 (15 GB VRAM) fast pilot run over subsampled hard-negative data.",
        train_group_size=4,
        query_max_len=128,
        passage_max_len=384,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=16,
        num_train_epochs=2,
        learning_rate=1e-4,
        temperature=0.02,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        fp16=True,
        gradient_checkpointing=True,
        unified_finetuning=True,
        use_self_distill=True,
        sub_batch_size=4,
    ),
    "pro_full": TrainingPreset(
        name="pro_full",
        description="Colab Pro L4/A100 full-length contrastive fine-tuning run.",
        train_group_size=8,
        query_max_len=128,
        passage_max_len=512,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        num_train_epochs=4,
        learning_rate=5e-5,
        temperature=0.02,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        fp16=True,
        gradient_checkpointing=True,
        unified_finetuning=True,
        use_self_distill=True,
        sub_batch_size=8,
    ),
}


def resolve_preset(preset_name: str, **overrides: Any) -> TrainingPreset:
    """Return a named ``TrainingPreset`` with validated optional overrides."""
    if preset_name not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{preset_name}'. Expected one of: {valid}.")

    base = PRESETS[preset_name]
    filtered = {k: v for k, v in overrides.items() if v is not None}
    if "lora_target_modules" in filtered and isinstance(filtered["lora_target_modules"], list):
        filtered["lora_target_modules"] = tuple(filtered["lora_target_modules"])

    resolved = replace(base, **filtered) if filtered else base
    _validate_preset(resolved)
    return resolved


def _validate_preset(preset: TrainingPreset) -> None:
    if preset.train_group_size < 2:
        raise ValueError(f"train_group_size must be >= 2, got {preset.train_group_size}.")
    if preset.query_max_len < 1 or preset.passage_max_len < 1:
        raise ValueError("query_max_len and passage_max_len must be positive integers.")
    if preset.per_device_train_batch_size < 1 or preset.gradient_accumulation_steps < 1:
        raise ValueError("per_device_train_batch_size and gradient_accumulation_steps must be >= 1.")
    if preset.num_train_epochs <= 0:
        raise ValueError(f"num_train_epochs must be > 0, got {preset.num_train_epochs}.")
    if preset.learning_rate <= 0:
        raise ValueError(f"learning_rate must be > 0, got {preset.learning_rate}.")
    if preset.temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {preset.temperature}.")
    if preset.lora_r < 1 or preset.lora_alpha < 1:
        raise ValueError("lora_r and lora_alpha must be >= 1.")
    if not (0.0 <= preset.lora_dropout < 1.0):
        raise ValueError(f"lora_dropout must be in [0.0, 1.0), got {preset.lora_dropout}.")
    if preset.fp16 and preset.bf16:
        raise ValueError("fp16 and bf16 cannot both be True.")
    if not preset.lora_target_modules:
        raise ValueError("lora_target_modules must be non-empty.")
    if preset.sub_batch_size is not None and preset.sub_batch_size <= 0:
        raise ValueError(f"sub_batch_size must be > 0 when provided, got {preset.sub_batch_size}.")
    if not (0.0 <= preset.warmup_ratio <= 1.0):
        raise ValueError(f"warmup_ratio must be in [0.0, 1.0], got {preset.warmup_ratio}.")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _import_peft():
    """Import PEFT after pre-loading torch.distributed.tensor (torch 2.6 + peft 0.22 compat)."""
    try:
        import torch.distributed.tensor  # noqa: F401
    except ImportError:
        pass
    from peft import LoraConfig, PeftModel, get_peft_model

    return LoraConfig, PeftModel, get_peft_model


def ensure_single_process_dist(backend: str | None = None) -> bool:
    """Initialize a 1-rank ``torch.distributed`` group if needed by FlagEmbedding ``AbsDataset``.

    Returns ``True`` if this call initialized the process group, ``False`` if
    already initialized or distributed is unavailable.
    """
    import torch
    import torch.distributed as dist

    if not dist.is_available() or dist.is_initialized():
        return False

    chosen_backend = backend or (
        "nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo"
    )
    os.environ.setdefault("USE_LIBUV", "0")
    if os.environ.get("RANK") is not None and os.environ.get("WORLD_SIZE") is not None:
        dist.init_process_group(backend=chosen_backend, init_method="env://")
    else:
        port = _find_free_port()
        dist.init_process_group(
            backend=chosen_backend,
            init_method=f"tcp://127.0.0.1:{port}",
            rank=0,
            world_size=1,
        )
    return True


def apply_m3_lora(
    base_model: dict[str, Any],
    preset: TrainingPreset,
    *,
    unified_finetuning: bool = True,
) -> dict[str, int | float]:
    """Wrap ``base_model['model']`` with LoRA while keeping M3 projection heads trainable."""
    LoraConfig, _, get_peft_model = _import_peft()

    lora_config = LoraConfig(
        r=preset.lora_r,
        lora_alpha=preset.lora_alpha,
        lora_dropout=preset.lora_dropout,
        target_modules=list(preset.lora_target_modules),
        bias="none",
    )
    wrapped_encoder = get_peft_model(base_model["model"], lora_config)
    if preset.gradient_checkpointing and hasattr(wrapped_encoder, "enable_input_require_grads"):
        wrapped_encoder.enable_input_require_grads()
    base_model["model"] = wrapped_encoder

    head_trainable = 0
    head_total = 0
    if unified_finetuning:
        for head_name in ("colbert_linear", "sparse_linear"):
            head = base_model.get(head_name)
            if head is None:
                raise ValueError(f"base_model is missing '{head_name}' required for unified_finetuning=True.")
            for param in head.parameters():
                param.requires_grad = True
                head_trainable += param.numel()
                head_total += param.numel()

    lora_trainable = sum(p.numel() for p in wrapped_encoder.parameters() if p.requires_grad)
    encoder_total = sum(p.numel() for p in wrapped_encoder.parameters())
    trainable_params = lora_trainable + head_trainable
    total_params = encoder_total + head_total
    trainable_pct = round((trainable_params / total_params) * 100.0, 4) if total_params else 0.0

    return {
        "lora_trainable_params": lora_trainable,
        "head_trainable_params": head_trainable,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
    }


_WEIGHT_FILENAMES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
_TOKENIZER_FILENAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "sentencepiece.bpe.model",
)


def validate_merged_checkpoint_dir(
    checkpoint_dir: str | Path,
    *,
    require_m3_heads: bool = True,
) -> dict[str, Any]:
    """Validate that ``checkpoint_dir`` is a merged standalone BGE-M3 directory.

    Ensures ``BGEM3FlagModel(checkpoint_dir)`` / ``LegalChunkEmbedder(model_name=...)``
    can load merged encoder weights, tokenizer files, and trained M3 heads
    without falling back to randomly initialized heads or unmerged adapters.
    """
    ckpt_path = Path(checkpoint_dir)
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_path}")

    if (ckpt_path / "adapter_config.json").exists():
        raise ValueError(
            f"Checkpoint directory '{ckpt_path}' contains adapter_config.json (unmerged LoRA adapter). "
            "Export a merged checkpoint via merge_and_export_m3_checkpoint() or --merge-only."
        )

    if not (ckpt_path / "config.json").is_file():
        raise FileNotFoundError(f"Missing required config.json in {ckpt_path}")

    weights_file = next(
        (name for name in _WEIGHT_FILENAMES if (ckpt_path / name).is_file()),
        None,
    )
    if weights_file is None:
        expected = ", ".join(_WEIGHT_FILENAMES)
        raise FileNotFoundError(f"Missing model weights ({expected}) in {ckpt_path}")

    tokenizer_files = [name for name in _TOKENIZER_FILENAMES if (ckpt_path / name).is_file()]
    if not tokenizer_files:
        expected = ", ".join(_TOKENIZER_FILENAMES)
        raise FileNotFoundError(f"Missing tokenizer files ({expected}) in {ckpt_path}")

    has_colbert = (ckpt_path / "colbert_linear.pt").is_file()
    has_sparse = (ckpt_path / "sparse_linear.pt").is_file()
    if require_m3_heads:
        if not has_colbert:
            raise FileNotFoundError(f"Missing required colbert_linear.pt in {ckpt_path}")
        if not has_sparse:
            raise FileNotFoundError(f"Missing required sparse_linear.pt in {ckpt_path}")

    return {
        "valid": True,
        "checkpoint_dir": str(ckpt_path),
        "weights_file": weights_file,
        "tokenizer_files": tokenizer_files,
        "has_colbert_head": has_colbert,
        "has_sparse_head": has_sparse,
    }


def _cpu_state_dict(module: Any) -> dict[str, Any]:
    return {k: v.detach().clone().cpu() for k, v in module.state_dict().items()}


def _save_m3_heads(colbert_linear: Any, sparse_linear: Any, output_dir: Path) -> None:
    import torch

    if colbert_linear is not None:
        torch.save(_cpu_state_dict(colbert_linear), output_dir / "colbert_linear.pt")
    if sparse_linear is not None:
        torch.save(_cpu_state_dict(sparse_linear), output_dir / "sparse_linear.pt")


def merge_live_m3_model(
    model: Any,
    tokenizer: Any,
    output_dir: str | Path,
    *,
    validate: bool = True,
) -> Path:
    """Merge LoRA weights on an in-memory ``EncoderOnlyEmbedderM3Model`` and export it."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if hasattr(model.model, "merge_and_unload"):
        model.model = model.model.merge_and_unload()

    model.save(str(out_path))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(out_path))

    if validate:
        validate_merged_checkpoint_dir(
            out_path,
            require_m3_heads=bool(getattr(model, "unified_finetuning", True)),
        )
    return out_path


def merge_and_export_m3_checkpoint(
    adapter_dir: str | Path,
    output_dir: str | Path,
    *,
    base_model_name_or_path: str = "BAAI/bge-m3",
    colbert_dim: int = -1,
    trust_remote_code: bool = False,
    cache_dir: str | None = None,
    require_m3_heads: bool = True,
    validate: bool = True,
) -> Path:
    """Load a saved LoRA adapter checkpoint, merge into base weights, and export standalone M3."""
    import torch
    from FlagEmbedding.finetune.embedder.encoder_only.m3 import (
        EncoderOnlyEmbedderM3Runner,
    )
    from transformers import AutoTokenizer

    _, PeftModel, _ = _import_peft()

    adapter_path = Path(adapter_dir)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_path}")
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_path}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    base_model = EncoderOnlyEmbedderM3Runner.get_model(
        base_model_name_or_path,
        trust_remote_code=trust_remote_code,
        colbert_dim=colbert_dim,
        cache_dir=cache_dir,
    )
    peft_encoder = PeftModel.from_pretrained(base_model["model"], str(adapter_path))
    merged_encoder = peft_encoder.merge_and_unload()
    merged_encoder.save_pretrained(str(out_path), state_dict=_cpu_state_dict(merged_encoder))

    colbert_path = adapter_path / "colbert_linear.pt"
    sparse_path = adapter_path / "sparse_linear.pt"
    if colbert_path.is_file():
        base_model["colbert_linear"].load_state_dict(
            torch.load(colbert_path, map_location="cpu", weights_only=True)
        )
    if sparse_path.is_file():
        base_model["sparse_linear"].load_state_dict(
            torch.load(sparse_path, map_location="cpu", weights_only=True)
        )
    _save_m3_heads(base_model["colbert_linear"], base_model["sparse_linear"], out_path)

    has_adapter_tokenizer = any((adapter_path / name).is_file() for name in _TOKENIZER_FILENAMES)
    tokenizer_source = str(adapter_path) if has_adapter_tokenizer else base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        cache_dir=cache_dir,
        trust_remote_code=trust_remote_code,
    )
    tokenizer.save_pretrained(str(out_path))

    if validate:
        validate_merged_checkpoint_dir(out_path, require_m3_heads=require_m3_heads)
    return out_path


def train_m3_lora(
    preset: TrainingPreset,
    *,
    train_data: str | Sequence[str],
    output_dir: str | Path,
    merged_output_dir: str | Path | None = None,
    merge_after_train: bool = True,
    overwrite_output_dir: bool = True,
    resume_from_checkpoint: str | None = None,
    report_to: str | Sequence[str] = "none",
) -> dict[str, Any]:
    """Run unified Dense+Sparse LoRA contrastive training and optional merge export."""
    from FlagEmbedding.abc.finetune.embedder import (
        AbsEmbedderCollator,
        AbsEmbedderTrainDataset,
    )
    from FlagEmbedding.finetune.embedder.encoder_only.m3 import (
        EncoderOnlyEmbedderM3Model,
        EncoderOnlyEmbedderM3Runner,
        EncoderOnlyEmbedderM3Trainer,
    )
    from transformers import AutoTokenizer, set_seed

    ensure_single_process_dist()
    model_args, data_args, training_args = build_flagembedding_args(
        preset,
        train_data=train_data,
        output_dir=output_dir,
        overwrite_output_dir=overwrite_output_dir,
        resume_from_checkpoint=resume_from_checkpoint,
        report_to=report_to,
    )

    out_path = Path(training_args.output_dir)
    if (
        out_path.exists()
        and any(out_path.iterdir())
        and training_args.do_train
        and not training_args.overwrite_output_dir
        and not training_args.resume_from_checkpoint
    ):
        raise ValueError(
            f"Output directory ({out_path}) already exists and is not empty. "
            "Pass overwrite_output_dir=True or remove --no-overwrite."
        )

    set_seed(training_args.seed)

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )
    base_model = EncoderOnlyEmbedderM3Runner.get_model(
        model_args.model_name_or_path,
        trust_remote_code=model_args.trust_remote_code,
        colbert_dim=model_args.colbert_dim,
        cache_dir=model_args.cache_dir,
    )
    lora_stats = apply_m3_lora(
        base_model,
        preset,
        unified_finetuning=training_args.unified_finetuning,
    )
    logger.info(
        "Initialized BGE-M3 LoRA (%s): trainable=%d / %d (%.4f%%)",
        preset.name,
        lora_stats["trainable_params"],
        lora_stats["total_params"],
        lora_stats["trainable_pct"],
    )

    model = EncoderOnlyEmbedderM3Model(
        base_model,
        tokenizer=tokenizer,
        negatives_cross_device=training_args.negatives_cross_device,
        temperature=training_args.temperature,
        sub_batch_size=training_args.sub_batch_size,
        kd_loss_type=training_args.kd_loss_type,
        sentence_pooling_method=training_args.sentence_pooling_method,
        normalize_embeddings=training_args.normalize_embeddings,
        unified_finetuning=training_args.unified_finetuning,
        use_self_distill=training_args.use_self_distill,
        self_distill_start_step=training_args.self_distill_start_step,
    )
    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()

    train_dataset = AbsEmbedderTrainDataset(args=data_args, tokenizer=tokenizer)
    data_collator = AbsEmbedderCollator(
        tokenizer=tokenizer,
        query_max_len=data_args.query_max_len,
        passage_max_len=data_args.passage_max_len,
        sub_batch_size=training_args.sub_batch_size,
        pad_to_multiple_of=data_args.pad_to_multiple_of,
        padding=True,
        return_tensors="pt",
    )

    trainer = EncoderOnlyEmbedderM3Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    out_path.mkdir(parents=True, exist_ok=True)
    train_output = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(str(out_path))

    result: dict[str, Any] = {
        "preset": preset.name,
        "adapter_output_dir": str(out_path),
        "merged_output_dir": None,
        "lora_stats": lora_stats,
        "train_metrics": dict(train_output.metrics) if train_output and train_output.metrics else {},
        "validation": None,
    }

    if merge_after_train:
        resolved_merged = Path(merged_output_dir) if merged_output_dir else out_path / "merged"
        merge_live_m3_model(model, tokenizer, resolved_merged, validate=False)
        result["merged_output_dir"] = str(resolved_merged)
        result["validation"] = validate_merged_checkpoint_dir(
            resolved_merged,
            require_m3_heads=bool(training_args.unified_finetuning),
        )

    return result


def _normalize_train_data(train_data: str | Sequence[str]) -> list[str]:
    if isinstance(train_data, (str, Path)):
        return [str(train_data)]
    return [str(path) for path in train_data]


def build_flagembedding_args(
    preset: TrainingPreset,
    *,
    train_data: str | Sequence[str],
    output_dir: str | Path,
    overwrite_output_dir: bool = True,
    resume_from_checkpoint: str | None = None,
    report_to: str | Sequence[str] = "none",
    dataloader_num_workers: int = 0,
) -> tuple[Any, Any, Any]:
    """Build validated FlagEmbedding 1.3.3 M3 model, data, and training argument dataclasses."""
    from FlagEmbedding.finetune.embedder.encoder_only.m3 import (
        EncoderOnlyEmbedderM3DataArguments,
        EncoderOnlyEmbedderM3ModelArguments,
        EncoderOnlyEmbedderM3TrainingArguments,
    )
    from transformers import HfArgumentParser

    normalized_train_data = _normalize_train_data(train_data)
    if not normalized_train_data:
        raise ValueError("train_data must contain at least one JSON/JSONL file or directory.")

    arg_dict: dict[str, Any] = {
        # ModelArguments
        "model_name_or_path": preset.model_name_or_path,
        "colbert_dim": preset.colbert_dim,
        # DataArguments (explicitly overrides 32/128 defaults)
        "train_data": normalized_train_data,
        "train_group_size": preset.train_group_size,
        "query_max_len": preset.query_max_len,
        "passage_max_len": preset.passage_max_len,
        # TrainingArguments (explicitly enables unified_finetuning & self-distillation)
        "output_dir": str(output_dir),
        "overwrite_output_dir": overwrite_output_dir,
        "do_train": True,
        "learning_rate": preset.learning_rate,
        "num_train_epochs": preset.num_train_epochs,
        "per_device_train_batch_size": preset.per_device_train_batch_size,
        "gradient_accumulation_steps": preset.gradient_accumulation_steps,
        "fp16": preset.fp16,
        "bf16": preset.bf16,
        "gradient_checkpointing": preset.gradient_checkpointing,
        "unified_finetuning": preset.unified_finetuning,
        "use_self_distill": preset.use_self_distill,
        "self_distill_start_step": preset.self_distill_start_step,
        "temperature": preset.temperature,
        "sub_batch_size": preset.sub_batch_size,
        "kd_loss_type": preset.kd_loss_type,
        "sentence_pooling_method": preset.sentence_pooling_method,
        "normalize_embeddings": preset.normalize_embeddings,
        "warmup_ratio": preset.warmup_ratio,
        "logging_steps": preset.logging_steps,
        "save_strategy": preset.save_strategy,
        "save_total_limit": preset.save_total_limit,
        "seed": preset.seed,
        "dataloader_num_workers": dataloader_num_workers,
        "remove_unused_columns": False,
        "report_to": list(report_to) if not isinstance(report_to, str) else [report_to],
    }
    if resume_from_checkpoint:
        arg_dict["resume_from_checkpoint"] = str(resume_from_checkpoint)

    parser = HfArgumentParser(
        (
            EncoderOnlyEmbedderM3ModelArguments,
            EncoderOnlyEmbedderM3DataArguments,
            EncoderOnlyEmbedderM3TrainingArguments,
        )
    )
    model_args, data_args, training_args = parser.parse_dict(arg_dict, allow_extra_keys=False)
    return model_args, data_args, training_args


def build_training_config_summary(
    preset: TrainingPreset,
    *,
    train_data: str | Sequence[str] | None,
    output_dir: str | Path,
    merged_output_dir: str | Path | None = None,
    model_args: Any | None = None,
    data_args: Any | None = None,
    training_args: Any | None = None,
) -> dict[str, Any]:
    """Return a JSON-serializable summary of preset, FlagEmbedding args, and LoRA config."""
    normalized_train_data = _normalize_train_data(train_data) if train_data else []
    resolved_merged_dir = str(merged_output_dir) if merged_output_dir else str(Path(output_dir) / "merged")
    return {
        "preset": preset.to_dict(),
        "model_args": {
            "model_name_or_path": model_args.model_name_or_path if model_args else preset.model_name_or_path,
            "colbert_dim": model_args.colbert_dim if model_args else preset.colbert_dim,
        },
        "data_args": {
            "train_data": data_args.train_data if data_args else normalized_train_data,
            "train_group_size": data_args.train_group_size if data_args else preset.train_group_size,
            "query_max_len": data_args.query_max_len if data_args else preset.query_max_len,
            "passage_max_len": data_args.passage_max_len if data_args else preset.passage_max_len,
        },
        "training_args": {
            "output_dir": training_args.output_dir if training_args else str(output_dir),
            "merged_output_dir": resolved_merged_dir,
            "learning_rate": training_args.learning_rate if training_args else preset.learning_rate,
            "num_train_epochs": training_args.num_train_epochs if training_args else preset.num_train_epochs,
            "per_device_train_batch_size": (
                training_args.per_device_train_batch_size
                if training_args
                else preset.per_device_train_batch_size
            ),
            "gradient_accumulation_steps": (
                training_args.gradient_accumulation_steps
                if training_args
                else preset.gradient_accumulation_steps
            ),
            "fp16": training_args.fp16 if training_args else preset.fp16,
            "bf16": training_args.bf16 if training_args else preset.bf16,
            "gradient_checkpointing": (
                training_args.gradient_checkpointing if training_args else preset.gradient_checkpointing
            ),
            "unified_finetuning": (
                training_args.unified_finetuning if training_args else preset.unified_finetuning
            ),
            "use_self_distill": (
                training_args.use_self_distill if training_args else preset.use_self_distill
            ),
            "temperature": training_args.temperature if training_args else preset.temperature,
            "sub_batch_size": training_args.sub_batch_size if training_args else preset.sub_batch_size,
            "kd_loss_type": training_args.kd_loss_type if training_args else preset.kd_loss_type,
            "sentence_pooling_method": (
                training_args.sentence_pooling_method if training_args else preset.sentence_pooling_method
            ),
            "normalize_embeddings": (
                training_args.normalize_embeddings if training_args else preset.normalize_embeddings
            ),
            "warmup_ratio": training_args.warmup_ratio if training_args else preset.warmup_ratio,
            "seed": training_args.seed if training_args else preset.seed,
        },
        "lora_config": {
            "r": preset.lora_r,
            "lora_alpha": preset.lora_alpha,
            "lora_dropout": preset.lora_dropout,
            "target_modules": list(preset.lora_target_modules),
            "bias": "none",
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for Colab BGE-M3 LoRA training and checkpoint merging."""
    parser = argparse.ArgumentParser(
        description="Unified Dense+Sparse BGE-M3 LoRA fine-tuning and checkpoint export.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="free_pilot",
        help="Training preset ('free_pilot' for Colab T4, 'pro_full' for Colab Pro L4/A100).",
    )
    parser.add_argument(
        "--train-data",
        nargs="+",
        default=None,
        help="One or more FlagEmbedding M3 JSON/JSONL training files or directories.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/bge-m3-lora",
        help="Output directory for adapter checkpoints (or merged model in --merge-only mode).",
    )
    parser.add_argument(
        "--merged-output-dir",
        default=None,
        help="Output directory for merged HF + M3 head checkpoint (default: <output-dir>/merged).",
    )
    parser.add_argument(
        "--model-name-or-path",
        "--base-model",
        dest="model_name_or_path",
        default=None,
        help="Base HF model ID or local path (default: BAAI/bge-m3).",
    )
    parser.add_argument("--learning-rate", type=float, default=None, help="Override preset learning rate.")
    parser.add_argument("--epochs", type=float, default=None, help="Override preset num_train_epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per_device_train_batch_size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient_accumulation_steps.")
    parser.add_argument("--max-query-len", type=int, default=None, help="Override query_max_len.")
    parser.add_argument("--max-passage-len", type=int, default=None, help="Override passage_max_len.")
    parser.add_argument("--train-group-size", type=int, default=None, help="Override train_group_size.")
    parser.add_argument("--sub-batch-size", type=int, default=None, help="Override M3 sub_batch_size.")
    parser.add_argument("--temperature", type=float, default=None, help="Override contrastive temperature.")
    parser.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank r.")
    parser.add_argument("--lora-alpha", type=int, default=None, help="Override LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=None, help="Override LoRA dropout.")
    parser.add_argument("--warmup-ratio", type=float, default=None, help="Override warmup ratio.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--logging-steps", type=int, default=None, help="Override Trainer logging_steps.")
    parser.add_argument("--save-strategy", default=None, help="Override Trainer save_strategy.")
    parser.add_argument("--save-total-limit", type=int, default=None, help="Override save_total_limit.")
    parser.add_argument("--no-fp16", action="store_true", help="Disable fp16 mixed precision.")
    parser.add_argument("--bf16", action="store_true", help="Enable bf16 mixed precision (disables fp16).")
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing.",
    )
    parser.add_argument(
        "--no-unified-finetuning",
        action="store_true",
        help="Disable unified dense+sparse+colbert training.",
    )
    parser.add_argument(
        "--no-self-distill",
        action="store_true",
        help="Disable M3 self-distillation.",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Skip automatic LoRA merge_and_unload() export after training.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Optional Trainer checkpoint directory to resume from.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Fail if output_dir already contains checkpoints.",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Merge an existing LoRA adapter directory (--adapter-dir) with --base-model and export.",
    )
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="Path to saved LoRA adapter checkpoint directory (required with --merge-only).",
    )
    parser.add_argument(
        "--dry-run",
        "--print-config",
        dest="dry_run",
        action="store_true",
        help="Print resolved preset and FlagEmbedding arguments as JSON without loading model weights.",
    )
    return parser


def _resolve_preset_from_args(args: argparse.Namespace) -> TrainingPreset:
    fp16_override: bool | None = False if (args.no_fp16 or args.bf16) else None
    bf16_override: bool | None = True if args.bf16 else None
    return resolve_preset(
        args.preset,
        model_name_or_path=args.model_name_or_path,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        query_max_len=args.max_query_len,
        passage_max_len=args.max_passage_len,
        train_group_size=args.train_group_size,
        sub_batch_size=args.sub_batch_size,
        temperature=args.temperature,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_total_limit=args.save_total_limit,
        fp16=fp16_override,
        bf16=bf16_override,
        gradient_checkpointing=False if args.no_gradient_checkpointing else None,
        unified_finetuning=False if args.no_unified_finetuning else None,
        use_self_distill=False if args.no_self_distill else None,
    )


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for BGE-M3 LoRA training, dry-run inspection, and checkpoint merging."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    preset = _resolve_preset_from_args(args)

    if args.dry_run:
        if not args.train_data:
            parser.error("--train-data is required when using --dry-run.")
        model_args, data_args, training_args = build_flagembedding_args(
            preset,
            train_data=args.train_data,
            output_dir=args.output_dir,
            overwrite_output_dir=not args.no_overwrite,
            resume_from_checkpoint=args.resume_from_checkpoint,
        )
        summary = build_training_config_summary(
            preset,
            train_data=args.train_data,
            output_dir=args.output_dir,
            merged_output_dir=args.merged_output_dir,
            model_args=model_args,
            data_args=data_args,
            training_args=training_args,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary

    if args.merge_only:
        if not args.adapter_dir:
            parser.error("--adapter-dir is required when using --merge-only.")
        merged_dir = args.merged_output_dir or args.output_dir
        require_m3_heads = not args.no_unified_finetuning
        exported = merge_and_export_m3_checkpoint(
            adapter_dir=args.adapter_dir,
            output_dir=merged_dir,
            base_model_name_or_path=preset.model_name_or_path,
            colbert_dim=preset.colbert_dim,
            require_m3_heads=require_m3_heads,
            validate=False,
        )
        validation = validate_merged_checkpoint_dir(
            exported,
            require_m3_heads=require_m3_heads,
        )
        result = {
            "mode": "merge_only",
            "adapter_dir": str(args.adapter_dir),
            "merged_output_dir": str(exported),
            "validation": validation,
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return result

    if not args.train_data:
        parser.error("--train-data is required unless --merge-only is set.")

    result = train_m3_lora(
        preset,
        train_data=args.train_data,
        output_dir=args.output_dir,
        merged_output_dir=args.merged_output_dir,
        merge_after_train=not args.no_merge,
        overwrite_output_dir=not args.no_overwrite,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
