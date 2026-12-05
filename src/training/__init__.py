"""Contrastive dataset preparation, section-grouped splitting, and hard-negative mining."""

from src.training.contrastive_dataset import (
    DEFAULT_RESERVED_SECTIONS,
    BGEM3HybridScorer,
    HybridScorer,
    LexicalFallbackScorer,
    MinedExample,
    PositivePair,
    ProvisionIndex,
    ProvisionRecord,
    SplitResult,
    build_contrastive_dataset,
    load_positive_pairs,
    load_provision_index,
    mine_hard_negatives,
    split_positive_pairs,
    subsample_pilot_pairs,
    validate_positive_pairs,
)

__all__ = [
    "DEFAULT_RESERVED_SECTIONS",
    "BGEM3HybridScorer",
    "HybridScorer",
    "LexicalFallbackScorer",
    "MinedExample",
    "PositivePair",
    "ProvisionIndex",
    "ProvisionRecord",
    "SplitResult",
    "build_contrastive_dataset",
    "load_positive_pairs",
    "load_provision_index",
    "mine_hard_negatives",
    "split_positive_pairs",
    "subsample_pilot_pairs",
    "validate_positive_pairs",
]
