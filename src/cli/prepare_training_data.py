"""Prepare FlagEmbedding M3 contrastive training splits from external positive pairs.

Usage:
    python -m src.cli.prepare_training_data --input data/positive_pairs.jsonl
    python -m src.cli.prepare_training_data --input data/positive_pairs.json --output-dir data/training/bge_m3
"""

from __future__ import annotations

import argparse
import logging

from src.config import get_settings, setup_logging
from src.embedding.embedder import DEFAULT_MODEL_NAME
from src.training.contrastive_dataset import (
    DEFAULT_RESERVED_SECTIONS,
    BGEM3HybridScorer,
    LexicalFallbackScorer,
    build_contrastive_dataset,
)

logger = logging.getLogger("prepare_training_data")


def _build_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Build Section-grouped FlagEmbedding M3 JSONL splits with legal hard negatives.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to external positive pairs (.json array or .jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        default="data/training/bge_m3",
        help="Output directory for train/val/test/pilot_train JSONL and split_summary.json.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help=f"Act *_dataset.json files or directories (default: {settings.EXTRACTED_JSONS_DIR}).",
    )
    parser.add_argument(
        "--reserved-sections",
        nargs="*",
        default=list(DEFAULT_RESERVED_SECTIONS),
        help="Sections forced into test split (e.g. company_act_2063:3 sec13 sec43).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of non-reserved Sections assigned to validation (default: %(default)s).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Fraction of non-reserved Sections assigned to test (default: %(default)s).",
    )
    parser.add_argument(
        "--max-negs",
        type=int,
        default=7,
        help="Maximum hard negatives per query in full splits (default: %(default)s).",
    )
    parser.add_argument(
        "--pilot-size",
        type=int,
        default=400,
        help="Maximum stratified examples in pilot_train.jsonl (default: %(default)s).",
    )
    parser.add_argument(
        "--pilot-max-negs",
        type=int,
        default=3,
        help="Maximum hard negatives per query in pilot_train.jsonl (default: %(default)s).",
    )
    parser.add_argument(
        "--sibling-share",
        type=float,
        default=0.5,
        help="Target fraction of hard negatives drawn from same-Section siblings (default: %(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic Section-grouped splitting and pilot subsampling.",
    )
    parser.add_argument(
        "--scorer",
        choices=["bge-m3", "lexical"],
        default="bge-m3",
        help="Hard-negative scoring backend (default: %(default)s).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Optional BGE-M3 model name or local path (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device for BGE-M3 scorer (e.g. 'cpu', 'cuda'; default: auto-detect).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Encoding batch size for BGE-M3 scorer (default: %(default)s).",
    )
    parser.add_argument(
        "--allow-summary-positives",
        action="store_true",
        help="Allow section_summary Provisions as positive_id targets (disallowed by default).",
    )
    return parser


def main() -> None:
    setup_logging()
    args = _build_parser().parse_args()

    if args.scorer == "lexical":
        scorer = LexicalFallbackScorer()
        logger.info("Using lightweight lexical fallback scorer.")
    else:
        scorer = BGEM3HybridScorer(
            model_name=args.model,
            device=args.device,
            batch_size=args.batch_size,
            show_progress=True,
        )
        logger.info("Using BGE-M3 hybrid scorer (model=%s).", scorer.model_name)

    summary = build_contrastive_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        datasets_or_dir=args.datasets,
        scorer=scorer,
        reserved_sections=args.reserved_sections,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        max_negs=args.max_negs,
        pilot_size=args.pilot_size,
        pilot_max_negs=args.pilot_max_negs,
        sibling_share=args.sibling_share,
        seed=args.seed,
        allow_summary_positives=args.allow_summary_positives,
    )

    splits = summary["splits"]
    leakage = summary["leakage_check"]
    print(f"Prepared contrastive M3 datasets in: {args.output_dir}")
    print(
        f"  train={splits['train']['count']} ({splits['train']['unique_sections']} sections) | "
        f"val={splits['val']['count']} ({splits['val']['unique_sections']} sections) | "
        f"test={splits['test']['count']} ({splits['test']['unique_sections']} sections) | "
        f"pilot_train={splits['pilot_train']['count']}"
    )
    print(f"  Zero-leakage check: {leakage['zero_section_overlap']}")


if __name__ == "__main__":
    main()
