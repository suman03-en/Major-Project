"""Contrastive training dataset builder for Nepali statutory Provisions.

Builds leak-free, Section-grouped FlagEmbedding M3 datasets from externally
prepared ``(query, positive_id)`` pairs, formatting all passages identically to
Qdrant ingestion via ``LegalChunkEmbedder._build_embedding_text``.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.config import get_settings
from src.embedding.embedder import LegalChunkEmbedder, resolve_embedding_model_name

PREAMBLE_GROUP_KEY = "__preamble__"
DEFAULT_RESERVED_SECTIONS: tuple[str, ...] = (
    "company_act_2063:3",
    "company_act_2063:13",
    "company_act_2063:43",
)


def _normalize_sec_value(sec: Any) -> str:
    """Normalize a Section identifier (e.g. ``3``, ``'sec3'``, ``'3'``) to canonical text."""
    text = str(sec).strip()
    if text.lower().startswith("sec") and len(text) > 3:
        text = text[3:].strip()
    return text


@dataclass(frozen=True)
class ProvisionRecord:
    """Indexed statutory Provision with precomputed embedding text and group keys."""

    id: str
    type: str
    act_slug: str
    embedding_text: str
    is_summary: bool
    split_group_key: tuple[str, str]
    sibling_group_key: tuple[str, Any, str, str]
    chunk: dict[str, Any] = field(repr=False)


@dataclass
class ProvisionIndex:
    """In-memory index of Provisions loaded from one or more Act datasets."""

    provisions: dict[str, ProvisionRecord]
    acts: list[str]
    siblings_by_group: dict[tuple[str, Any, str, str], list[str]]
    total_chunks: int
    summary_count: int

    def get(self, provision_id: str) -> ProvisionRecord:
        if provision_id not in self.provisions:
            raise KeyError(f"Unknown Provision ID: {provision_id!r}")
        return self.provisions[provision_id]

    def __contains__(self, provision_id: str) -> bool:
        return provision_id in self.provisions

    def non_summary_ids(self) -> list[str]:
        return [pid for pid, rec in self.provisions.items() if not rec.is_summary]


@dataclass(frozen=True)
class PositivePair:
    """Validated external positive example."""

    query: str
    positive_id: str
    relevant_ids: tuple[str, ...] = ()
    query_type: str | None = None


def _resolve_dataset_files(datasets_or_dir: Path | str | Sequence[Path | str]) -> list[Path]:
    """Resolve a directory or explicit sequence of files/directories into ``*_dataset.json`` paths."""
    if isinstance(datasets_or_dir, (str, Path)):
        targets = [Path(datasets_or_dir)]
    else:
        targets = [Path(p) for p in datasets_or_dir]

    resolved: list[Path] = []
    seen: set[Path] = set()
    for target in targets:
        if not target.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {target}")
        if target.is_dir():
            files = sorted(target.glob("*_dataset.json"))
            if not files:
                raise FileNotFoundError(f"No *_dataset.json files found in directory: {target}")
            candidates = files
        else:
            candidates = [target]

        for filepath in candidates:
            norm = filepath.resolve()
            if norm not in seen:
                seen.add(norm)
                resolved.append(filepath)

    if not resolved:
        raise FileNotFoundError("No dataset files provided or discovered.")
    return resolved


def _build_group_keys(
    act_slug: str,
    chunk: dict[str, Any],
) -> tuple[tuple[str, str], tuple[str, Any, str, str]]:
    """Compute leak-free split key ``(act_slug, sec)`` and sibling key ``(act_slug, ch, sec, sec_suffix)``."""
    chunk_type = chunk.get("type", "")
    hierarchy = chunk.get("hierarchy") or {}
    if chunk_type == "preamble" or "sec" not in hierarchy:
        return (
            (act_slug, PREAMBLE_GROUP_KEY),
            (act_slug, PREAMBLE_GROUP_KEY, PREAMBLE_GROUP_KEY, ""),
        )

    sec_norm = _normalize_sec_value(hierarchy["sec"])
    ch_val = hierarchy.get("ch")
    sec_suffix = str(hierarchy.get("sec_suffix") or "").strip()
    return (
        (act_slug, sec_norm),
        (act_slug, ch_val, sec_norm, sec_suffix),
    )


def load_provision_index(datasets_or_dir: Path | str | Sequence[Path | str]) -> ProvisionIndex:
    """Discover and index Provisions from extracted Act JSON datasets."""
    files = _resolve_dataset_files(datasets_or_dir)
    provisions: dict[str, ProvisionRecord] = {}
    siblings_by_group: dict[tuple[str, Any, str, str], list[str]] = {}
    acts_seen: set[str] = set()
    summary_count = 0

    for filepath in files:
        with open(filepath, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or not isinstance(data.get("chunks"), list):
            raise TypeError(f"Invalid Act dataset format in {filepath}: expected dict with 'chunks' list.")

        metadata_slug = (data.get("act_metadata") or {}).get("act_slug")
        fallback_slug = filepath.stem.removesuffix("_dataset")

        for idx, chunk in enumerate(data["chunks"]):
            if not isinstance(chunk, dict):
                raise TypeError(f"Invalid chunk at index {idx} in {filepath}: expected object.")
            pid = chunk.get("id")
            if not isinstance(pid, str) or not pid.strip():
                raise ValueError(f"Chunk at index {idx} in {filepath} is missing a valid 'id'.")
            if pid in provisions:
                raise ValueError(f"Duplicate Provision ID {pid!r} encountered in {filepath}.")
            if "text" not in chunk or not isinstance(chunk["text"], str):
                raise ValueError(f"Provision {pid!r} in {filepath} is missing string 'text'.")

            act_slug = str(chunk.get("act_slug") or metadata_slug or fallback_slug).strip()
            acts_seen.add(act_slug)
            chunk_type = str(chunk.get("type", "")).strip()
            is_summary = chunk_type == "section_summary"
            if is_summary:
                summary_count += 1

            split_key, sibling_key = _build_group_keys(act_slug, chunk)
            embedding_text = LegalChunkEmbedder._build_embedding_text(chunk)

            record = ProvisionRecord(
                id=pid,
                type=chunk_type,
                act_slug=act_slug,
                embedding_text=embedding_text,
                is_summary=is_summary,
                split_group_key=split_key,
                sibling_group_key=sibling_key,
                chunk=chunk,
            )
            provisions[pid] = record
            if not is_summary:
                siblings_by_group.setdefault(sibling_key, []).append(pid)

    if not provisions:
        raise ValueError("Loaded datasets contain zero Provisions.")

    return ProvisionIndex(
        provisions=provisions,
        acts=sorted(acts_seen),
        siblings_by_group=siblings_by_group,
        total_chunks=len(provisions),
        summary_count=summary_count,
    )


def validate_positive_pairs(
    rows: Sequence[dict[str, Any]],
    index: ProvisionIndex,
    *,
    allow_summary_positives: bool = False,
) -> list[PositivePair]:
    """Validate external positive-pair records against the loaded Provision index."""
    if not rows:
        raise ValueError("Input positive pairs are empty.")

    validated: list[PositivePair] = []
    errors: list[str] = []

    for row_idx, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"Row {row_idx}: expected JSON object, got {type(row).__name__}.")
            continue

        query = row.get("query")
        if not isinstance(query, str) or not query.strip():
            errors.append(f"Row {row_idx}: 'query' must be a non-empty string.")
            continue

        positive_id = row.get("positive_id")
        if not isinstance(positive_id, str) or not positive_id.strip():
            errors.append(f"Row {row_idx}: 'positive_id' must be a non-empty string.")
            continue

        if positive_id not in index:
            errors.append(f"Row {row_idx}: positive_id {positive_id!r} not found in loaded Act datasets.")
            continue

        pos_record = index.get(positive_id)
        if pos_record.is_summary and not allow_summary_positives:
            errors.append(
                f"Row {row_idx}: positive_id {positive_id!r} has type 'section_summary', "
                "which is disallowed as a training positive by default."
            )
            continue

        raw_relevant = row.get("relevant_ids")
        relevant_ids: list[str] = []
        if raw_relevant is not None:
            if not isinstance(raw_relevant, list) or not all(isinstance(x, str) and x.strip() for x in raw_relevant):
                errors.append(f"Row {row_idx}: 'relevant_ids' must be a list of non-empty strings.")
                continue
            missing_rel = [rid for rid in raw_relevant if rid not in index]
            if missing_rel:
                errors.append(
                    f"Row {row_idx}: relevant_ids contain unknown Provision ID(s): {missing_rel}"
                )
                continue
            relevant_ids = list(dict.fromkeys(raw_relevant))

        raw_qtype = row.get("query_type")
        if raw_qtype is not None and not isinstance(raw_qtype, str):
            errors.append(f"Row {row_idx}: 'query_type' must be a string when provided.")
            continue

        validated.append(
            PositivePair(
                query=query.strip(),
                positive_id=positive_id,
                relevant_ids=tuple(relevant_ids),
                query_type=raw_qtype.strip() if isinstance(raw_qtype, str) and raw_qtype.strip() else None,
            )
        )

    if errors:
        preview = "\n  - ".join(errors[:10])
        extra = f"\n  ... and {len(errors) - 10} more error(s)." if len(errors) > 10 else ""
        raise ValueError(f"Positive-pair validation failed with {len(errors)} error(s):\n  - {preview}{extra}")

    return validated


def load_positive_pairs(
    path: Path | str,
    index: ProvisionIndex,
    *,
    allow_summary_positives: bool = False,
) -> list[PositivePair]:
    """Load and validate external JSON or JSONL positive pairs."""
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Positive pairs file not found: {filepath}")

    raw_text = filepath.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Positive pairs file is empty: {filepath}")

    if filepath.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON array in {filepath}, got {type(parsed).__name__}.")
        rows = parsed

    return validate_positive_pairs(rows, index, allow_summary_positives=allow_summary_positives)


@dataclass(frozen=True)
class SplitResult:
    """Section-grouped train/val/test positive pairs with zero-leakage metadata."""

    train: list[PositivePair]
    val: list[PositivePair]
    test: list[PositivePair]
    train_sections: list[tuple[str, str]]
    val_sections: list[tuple[str, str]]
    test_sections: list[tuple[str, str]]
    reserved_sections_matched: list[tuple[str, str]]


def _parse_reserved_specs(reserved_sections: Sequence[str]) -> list[tuple[str | None, str]]:
    """Parse specs like ``'company_act_2063:3'``, ``'sec13'``, or ``'43'``."""
    specs: list[tuple[str | None, str]] = []
    for raw in reserved_sections:
        entry = str(raw).strip()
        if not entry:
            continue
        if ":" in entry:
            act_part, sec_part = entry.split(":", 1)
            specs.append((act_part.strip() or None, _normalize_sec_value(sec_part)))
        else:
            specs.append((None, _normalize_sec_value(entry)))
    return specs


def _is_reserved_group(
    group_key: tuple[str, str],
    reserved_specs: Sequence[tuple[str | None, str]],
) -> bool:
    act_slug, sec_val = group_key
    for spec_act, spec_sec in reserved_specs:
        if sec_val != spec_sec:
            continue
        if spec_act is None or spec_act == act_slug:
            return True
    return False


def split_positive_pairs(
    pairs: Sequence[PositivePair],
    index: ProvisionIndex,
    *,
    reserved_sections: Sequence[str] = DEFAULT_RESERVED_SECTIONS,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> SplitResult:
    """Split positive pairs strictly by ``(act_slug, sec)`` with reserved holdouts forced to ``test``."""
    if not (0.0 <= val_ratio < 1.0) or not (0.0 <= test_ratio < 1.0) or (val_ratio + test_ratio >= 1.0):
        raise ValueError(
            f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}. "
            "Both must be >= 0 and their sum must be < 1.0."
        )

    reserved_specs = _parse_reserved_specs(reserved_sections)
    all_groups = sorted({index.get(pair.positive_id).split_group_key for pair in pairs})

    reserved_groups = [g for g in all_groups if _is_reserved_group(g, reserved_specs)]
    remaining_groups = [g for g in all_groups if not _is_reserved_group(g, reserved_specs)]

    rng = random.Random(seed)
    shuffled_remaining = list(remaining_groups)
    rng.shuffle(shuffled_remaining)

    n_rem = len(shuffled_remaining)
    n_val = round(n_rem * val_ratio) if val_ratio > 0 else 0
    n_test = round(n_rem * test_ratio) if test_ratio > 0 else 0

    if val_ratio > 0 and n_val == 0 and n_rem >= 2:
        n_val = 1
    if test_ratio > 0 and n_test == 0 and not reserved_groups and n_rem >= 3:
        n_test = 1

    while n_rem >= 1 and (n_val + n_test) >= n_rem:
        if n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break

    val_group_set = set(shuffled_remaining[:n_val])
    test_group_set = set(reserved_groups) | set(shuffled_remaining[n_val : n_val + n_test])
    train_group_set = set(shuffled_remaining[n_val + n_test :])

    train: list[PositivePair] = []
    val: list[PositivePair] = []
    test: list[PositivePair] = []

    for pair in pairs:
        g = index.get(pair.positive_id).split_group_key
        if g in train_group_set:
            train.append(pair)
        elif g in val_group_set:
            val.append(pair)
        elif g in test_group_set:
            test.append(pair)
        else:  # pragma: no cover - defensive invariant
            raise RuntimeError(f"Unassigned group {g!r} during split.")

    # Explicit zero-leakage verification over realized splits
    realized_train = {index.get(p.positive_id).split_group_key for p in train}
    realized_val = {index.get(p.positive_id).split_group_key for p in val}
    realized_test = {index.get(p.positive_id).split_group_key for p in test}

    if not (
        realized_train.isdisjoint(realized_val)
        and realized_train.isdisjoint(realized_test)
        and realized_val.isdisjoint(realized_test)
    ):
        raise RuntimeError("Section-grouped split invariant violated: overlapping (act_slug, sec) detected.")

    return SplitResult(
        train=train,
        val=val,
        test=test,
        train_sections=sorted(realized_train),
        val_sections=sorted(realized_val),
        test_sections=sorted(realized_test),
        reserved_sections_matched=sorted(reserved_groups),
    )


class HybridScorer(Protocol):
    """Scorer interface returning per-query ``{candidate_id: score}`` maps."""

    def score_queries(
        self,
        queries: Sequence[str],
        candidate_ids: Sequence[str],
        candidate_texts: Sequence[str],
    ) -> list[dict[str, float]]:
        ...


_TOKEN_RE = re.compile(r"[^\s,।.\-:;/()\[\]{}\"'?!]+")


def _tokenize_unicode(text: str) -> list[str]:
    """Tokenize Nepali/English text while keeping Devanagari vowel signs attached."""
    return _TOKEN_RE.findall(text.lower())


class LexicalFallbackScorer:
    """Lightweight pure-Python IDF-weighted lexical overlap scorer for offline/test runs."""

    def score_queries(
        self,
        queries: Sequence[str],
        candidate_ids: Sequence[str],
        candidate_texts: Sequence[str],
    ) -> list[dict[str, float]]:
        n_docs = max(len(candidate_texts), 1)
        doc_tokens: list[Counter[str]] = [Counter(_tokenize_unicode(t)) for t in candidate_texts]
        df: Counter[str] = Counter()
        for counts in doc_tokens:
            df.update(counts.keys())

        idf = {tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for tok, freq in df.items()}

        results: list[dict[str, float]] = []
        for query in queries:
            q_counts = Counter(_tokenize_unicode(query))
            q_norm = math.sqrt(sum((c * idf.get(t, 1.0)) ** 2 for t, c in q_counts.items())) or 1.0
            scores: dict[str, float] = {}
            for cid, d_counts in zip(candidate_ids, doc_tokens):
                shared = q_counts.keys() & d_counts.keys()
                if not shared:
                    scores[cid] = 0.0
                    continue
                dot = sum(
                    (q_counts[t] * idf.get(t, 1.0)) * (d_counts[t] * idf.get(t, 1.0))
                    for t in shared
                )
                d_norm = math.sqrt(sum((c * idf.get(t, 1.0)) ** 2 for t, c in d_counts.items())) or 1.0
                scores[cid] = dot / (q_norm * d_norm)
            results.append(scores)
        return results


def _lexical_dot(lw1: dict[str, float], lw2: dict[str, float]) -> float:
    """Compute dot product between two BGE-M3 sparse lexical weight dicts."""
    if len(lw1) > len(lw2):
        lw1, lw2 = lw2, lw1
    return float(sum(weight * lw2[tok] for tok, weight in lw1.items() if tok in lw2))


class BGEM3HybridScorer:
    """Hybrid Dense + Sparse scorer backed by ``LegalChunkEmbedder``."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        embedder: LegalChunkEmbedder | None = None,
        device: str | None = None,
        batch_size: int = 32,
        show_progress: bool = False,
        dense_weight: float = 1.0,
        sparse_weight: float = 0.3,
    ) -> None:
        self.model_name = resolve_embedding_model_name(model_name)
        self._embedder = embedder or LegalChunkEmbedder(
            model_name=self.model_name,
            device=device,
            batch_size=batch_size,
            show_progress=show_progress,
        )
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self._cached_cand_key: tuple[str, ...] | None = None
        self._cached_cand_dense: np.ndarray | None = None
        self._cached_cand_lex: list[dict[str, float]] | None = None

    def score_queries(
        self,
        queries: Sequence[str],
        candidate_ids: Sequence[str],
        candidate_texts: Sequence[str],
    ) -> list[dict[str, float]]:
        if not queries or not candidate_ids:
            return [{} for _ in queries]

        cand_key = tuple(candidate_ids)
        if self._cached_cand_key != cand_key:
            cand_emb = self._embedder.embed_texts(list(candidate_texts))
            self._cached_cand_key = cand_key
            self._cached_cand_dense = np.asarray(cand_emb["dense_vecs"], dtype=np.float32)
            self._cached_cand_lex = list(cand_emb["lexical_weights"])

        assert self._cached_cand_dense is not None
        assert self._cached_cand_lex is not None

        q_emb = self._embedder.embed_texts(list(queries))
        q_dense = np.asarray(q_emb["dense_vecs"], dtype=np.float32)
        q_lex = list(q_emb["lexical_weights"])

        dense_matrix = q_dense @ self._cached_cand_dense.T

        results: list[dict[str, float]] = []
        for q_idx in range(len(queries)):
            q_lw = q_lex[q_idx]
            row_scores: dict[str, float] = {}
            for c_idx, cid in enumerate(candidate_ids):
                d_score = float(dense_matrix[q_idx, c_idx])
                s_score = _lexical_dot(q_lw, self._cached_cand_lex[c_idx])
                row_scores[cid] = self.dense_weight * d_score + self.sparse_weight * s_score
            results.append(row_scores)
        return results


@dataclass(frozen=True)
class MinedExample:
    """FlagEmbedding M3 contrastive training record with provenance metadata."""

    query: str
    pos: list[str]
    neg: list[str]
    positive_id: str
    neg_ids: list[str]
    sibling_neg_count: int
    corpus_neg_count: int
    query_type: str | None = None

    def to_m3_record(self) -> dict[str, Any]:
        """Serialize to exact FlagEmbedding M3 JSONL schema."""
        return {
            "query": self.query,
            "pos": self.pos,
            "neg": self.neg,
        }


def mine_hard_negatives(
    pairs: Sequence[PositivePair],
    index: ProvisionIndex,
    scorer: HybridScorer,
    *,
    max_negs: int = 7,
    sibling_share: float = 0.5,
    precomputed_scores: Sequence[dict[str, float]] | None = None,
) -> list[MinedExample]:
    """Mine blended sibling + corpus top-K hard negatives with strict exclusion guardrails."""
    if max_negs < 1:
        raise ValueError(f"max_negs must be >= 1, got {max_negs}.")
    if not (0.0 <= sibling_share <= 1.0):
        raise ValueError(f"sibling_share must be in [0.0, 1.0], got {sibling_share}.")

    if not pairs:
        return []

    eligible_corpus_ids = index.non_summary_ids()
    if precomputed_scores is None:
        candidate_texts = [index.get(cid).embedding_text for cid in eligible_corpus_ids]
        score_rows = scorer.score_queries(
            [pair.query for pair in pairs],
            eligible_corpus_ids,
            candidate_texts,
        )
    else:
        score_rows = list(precomputed_scores)

    if len(score_rows) != len(pairs):
        raise ValueError(
            f"Scorer returned {len(score_rows)} score maps for {len(pairs)} queries."
        )

    mined: list[MinedExample] = []
    for pair, score_map in zip(pairs, score_rows):
        pos_rec = index.get(pair.positive_id)
        excluded_ids = {pair.positive_id} | set(pair.relevant_ids)

        sibling_candidates = [
            cid
            for cid in index.siblings_by_group.get(pos_rec.sibling_group_key, ())
            if cid not in excluded_ids and not index.get(cid).is_summary
        ]
        sibling_candidates.sort(key=lambda cid: (-float(score_map.get(cid, 0.0)), cid))
        sibling_set = set(sibling_candidates)

        corpus_candidates = [
            cid
            for cid in eligible_corpus_ids
            if cid not in excluded_ids and not index.get(cid).is_summary
        ]
        if not corpus_candidates:
            raise ValueError(
                f"No eligible non-summary negative candidates in corpus for positive_id={pair.positive_id!r}."
            )
        corpus_candidates.sort(key=lambda cid: (-float(score_map.get(cid, 0.0)), cid))

        sibling_quota = (
            min(len(sibling_candidates), max(1, int(max_negs * sibling_share)))
            if sibling_candidates and sibling_share > 0.0
            else 0
        )

        selected_ids: list[str] = list(sibling_candidates[:sibling_quota])
        selected_set = set(selected_ids)

        # Fill remaining slots from top-K corpus false positives (non-siblings first for diversity,
        # then backfill with any remaining siblings or corpus candidates to guarantee non-empty/full neg).
        for cid in corpus_candidates:
            if len(selected_ids) >= max_negs:
                break
            if cid not in selected_set and cid not in sibling_set:
                selected_ids.append(cid)
                selected_set.add(cid)

        if len(selected_ids) < max_negs:
            for cid in corpus_candidates:
                if len(selected_ids) >= max_negs:
                    break
                if cid not in selected_set:
                    selected_ids.append(cid)
                    selected_set.add(cid)

        sibling_neg_count = sum(1 for cid in selected_ids if cid in sibling_set)
        corpus_neg_count = len(selected_ids) - sibling_neg_count

        mined.append(
            MinedExample(
                query=pair.query,
                pos=[pos_rec.embedding_text],
                neg=[index.get(cid).embedding_text for cid in selected_ids],
                positive_id=pair.positive_id,
                neg_ids=selected_ids,
                sibling_neg_count=sibling_neg_count,
                corpus_neg_count=corpus_neg_count,
                query_type=pair.query_type,
            )
        )

    return mined


def _select_pilot_indices(
    train_pairs: Sequence[PositivePair],
    *,
    pilot_size: int = 400,
    seed: int = 42,
) -> list[int]:
    """Select stratified deterministic indices from ``train_pairs`` capped at ``pilot_size``."""
    if pilot_size < 0:
        raise ValueError(f"pilot_size must be >= 0, got {pilot_size}.")
    total = len(train_pairs)
    if pilot_size == 0 or total == 0:
        return []
    if total <= pilot_size:
        return list(range(total))

    strata: dict[str, list[int]] = {}
    for idx, pair in enumerate(train_pairs):
        key = pair.query_type or "__unspecified__"
        strata.setdefault(key, []).append(idx)

    rng = random.Random(seed)
    for key in sorted(strata):
        rng.shuffle(strata[key])

    sorted_keys = sorted(strata)
    allocations: dict[str, int] = {k: 0 for k in sorted_keys}

    if len(sorted_keys) <= pilot_size:
        for k in sorted_keys:
            allocations[k] = 1
        remaining = pilot_size - len(sorted_keys)
    else:
        remaining = pilot_size

    if remaining > 0 and len(sorted_keys) <= pilot_size:
        # Proportional remainder allocation weighted by remaining capacity
        capacities = {k: len(strata[k]) - allocations[k] for k in sorted_keys}
        cap_total = sum(capacities.values())
        if cap_total > 0:
            raw_shares = {k: (capacities[k] / cap_total) * remaining for k in sorted_keys}
            for k in sorted_keys:
                extra = min(capacities[k], math.floor(raw_shares[k]))
                allocations[k] += extra
            leftover = pilot_size - sum(allocations.values())
            if leftover > 0:
                by_rem = sorted(
                    sorted_keys,
                    key=lambda k: (-(raw_shares[k] - math.floor(raw_shares[k])), k),
                )
                for k in by_rem:
                    if leftover == 0:
                        break
                    if allocations[k] < len(strata[k]):
                        allocations[k] += 1
                        leftover -= 1
    elif len(sorted_keys) > pilot_size:
        picked_keys = list(sorted_keys)
        rng.shuffle(picked_keys)
        for k in picked_keys[:pilot_size]:
            allocations[k] = 1

    chosen: list[int] = []
    for k in sorted_keys:
        chosen.extend(strata[k][: allocations[k]])
    chosen.sort()
    return chosen


def subsample_pilot_pairs(
    train_pairs: Sequence[PositivePair],
    *,
    pilot_size: int = 400,
    seed: int = 42,
) -> list[PositivePair]:
    """Return a stratified, deterministic subset of ``train_pairs`` capped at ``pilot_size``."""
    indices = _select_pilot_indices(train_pairs, pilot_size=pilot_size, seed=seed)
    return [train_pairs[i] for i in indices]


def _write_m3_jsonl(path: Path, examples: Sequence[MinedExample]) -> None:
    lines = [json.dumps(ex.to_m3_record(), ensure_ascii=False) for ex in examples]
    content = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(content, encoding="utf-8")


def _summarize_split(
    examples: Sequence[MinedExample],
    sections: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    neg_counts = [len(ex.neg) for ex in examples]
    sibling_counts = [ex.sibling_neg_count for ex in examples]
    corpus_counts = [ex.corpus_neg_count for ex in examples]
    count = len(examples)
    return {
        "count": count,
        "unique_sections": len(sections),
        "sections": [f"{act}:{sec}" for act, sec in sections],
        "min_negs": min(neg_counts) if neg_counts else 0,
        "avg_negs": round(sum(neg_counts) / count, 3) if count else 0.0,
        "max_negs": max(neg_counts) if neg_counts else 0,
        "avg_sibling_negs": round(sum(sibling_counts) / count, 3) if count else 0.0,
        "avg_corpus_negs": round(sum(corpus_counts) / count, 3) if count else 0.0,
    }


def build_contrastive_dataset(
    *,
    input_path: Path | str,
    output_dir: Path | str,
    datasets_or_dir: Path | str | Sequence[Path | str] | None = None,
    scorer: HybridScorer | None = None,
    reserved_sections: Sequence[str] = DEFAULT_RESERVED_SECTIONS,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    max_negs: int = 7,
    pilot_size: int = 400,
    pilot_max_negs: int = 3,
    sibling_share: float = 0.5,
    seed: int = 42,
    allow_summary_positives: bool = False,
) -> dict[str, Any]:
    """Run the full Act indexing, validation, section split, hard-negative mining, and M3 export pipeline."""
    dataset_source = datasets_or_dir if datasets_or_dir is not None else get_settings().EXTRACTED_JSONS_DIR
    index = load_provision_index(dataset_source)
    pairs = load_positive_pairs(
        input_path,
        index,
        allow_summary_positives=allow_summary_positives,
    )
    split = split_positive_pairs(
        pairs,
        index,
        reserved_sections=reserved_sections,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    active_scorer = scorer if scorer is not None else BGEM3HybridScorer()
    eligible_corpus_ids = index.non_summary_ids()
    candidate_texts = [index.get(cid).embedding_text for cid in eligible_corpus_ids]

    all_pairs = [*split.train, *split.val, *split.test]
    all_scores = (
        active_scorer.score_queries(
            [pair.query for pair in all_pairs],
            eligible_corpus_ids,
            candidate_texts,
        )
        if all_pairs
        else []
    )

    n_train = len(split.train)
    n_val = len(split.val)
    train_scores = all_scores[:n_train]
    val_scores = all_scores[n_train : n_train + n_val]
    test_scores = all_scores[n_train + n_val :]

    train_mined = mine_hard_negatives(
        split.train,
        index,
        active_scorer,
        max_negs=max_negs,
        sibling_share=sibling_share,
        precomputed_scores=train_scores,
    )
    val_mined = mine_hard_negatives(
        split.val,
        index,
        active_scorer,
        max_negs=max_negs,
        sibling_share=sibling_share,
        precomputed_scores=val_scores,
    )
    test_mined = mine_hard_negatives(
        split.test,
        index,
        active_scorer,
        max_negs=max_negs,
        sibling_share=sibling_share,
        precomputed_scores=test_scores,
    )

    pilot_indices = _select_pilot_indices(split.train, pilot_size=pilot_size, seed=seed)
    pilot_pairs = [split.train[i] for i in pilot_indices]
    pilot_scores = [train_scores[i] for i in pilot_indices]
    pilot_mined = mine_hard_negatives(
        pilot_pairs,
        index,
        active_scorer,
        max_negs=pilot_max_negs,
        sibling_share=sibling_share,
        precomputed_scores=pilot_scores,
    )
    pilot_sections = sorted({index.get(p.positive_id).split_group_key for p in pilot_pairs})

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_file = out_path / "train.jsonl"
    val_file = out_path / "val.jsonl"
    test_file = out_path / "test.jsonl"
    pilot_file = out_path / "pilot_train.jsonl"
    summary_file = out_path / "split_summary.json"

    _write_m3_jsonl(train_file, train_mined)
    _write_m3_jsonl(val_file, val_mined)
    _write_m3_jsonl(test_file, test_mined)
    _write_m3_jsonl(pilot_file, pilot_mined)

    train_sec_set = set(split.train_sections)
    val_sec_set = set(split.val_sections)
    test_sec_set = set(split.test_sections)

    query_type_counts = Counter(p.query_type or "unspecified" for p in pairs)
    summary: dict[str, Any] = {
        "config": {
            "seed": seed,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "max_negs": max_negs,
            "pilot_size": pilot_size,
            "pilot_max_negs": pilot_max_negs,
            "sibling_share": sibling_share,
            "allow_summary_positives": allow_summary_positives,
            "reserved_sections": list(reserved_sections),
        },
        "corpus": {
            "acts": index.acts,
            "total_provisions": index.total_chunks,
            "non_summary_provisions": len(eligible_corpus_ids),
            "excluded_summary_provisions": index.summary_count,
        },
        "input": {
            "total_positive_pairs": len(pairs),
            "query_type_counts": dict(sorted(query_type_counts.items())),
        },
        "splits": {
            "train": _summarize_split(train_mined, split.train_sections),
            "val": _summarize_split(val_mined, split.val_sections),
            "test": _summarize_split(test_mined, split.test_sections),
            "pilot_train": _summarize_split(pilot_mined, pilot_sections),
        },
        "held_out": {
            "reserved_sections_matched": [f"{a}:{s}" for a, s in split.reserved_sections_matched],
            "val_sections": [f"{a}:{s}" for a, s in split.val_sections],
            "test_sections": [f"{a}:{s}" for a, s in split.test_sections],
        },
        "leakage_check": {
            "zero_section_overlap": (
                train_sec_set.isdisjoint(val_sec_set)
                and train_sec_set.isdisjoint(test_sec_set)
                and val_sec_set.isdisjoint(test_sec_set)
            ),
            "train_val_overlap": [f"{a}:{s}" for a, s in sorted(train_sec_set & val_sec_set)],
            "train_test_overlap": [f"{a}:{s}" for a, s in sorted(train_sec_set & test_sec_set)],
            "val_test_overlap": [f"{a}:{s}" for a, s in sorted(val_sec_set & test_sec_set)],
        },
        "artifacts": {
            "train": str(train_file),
            "val": str(val_file),
            "test": str(test_file),
            "pilot_train": str(pilot_file),
            "split_summary": str(summary_file),
        },
    }

    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
