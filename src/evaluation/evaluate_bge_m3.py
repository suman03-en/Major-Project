"""
BGE-M3 Retrieval Evaluation Script
===================================
Evaluates Dense, Sparse, Hybrid, and Reranker retrieval methods
using the golden dataset against the Nepal Company Act corpus.

Metrics computed: Recall@K (K=1,3,5,10) plus MRR@K and NDCG@K at max(K_VALUES) (K=10).
Recall@1 is reported once and serves as Top-1 Accuracy for single-gold evaluation.

Usage:
    python src/evaluation/evaluate_bge_m3.py
"""

import argparse
import collections
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import get_settings
from src.embedding.embedder import (
    LegalChunkEmbedder,
    compute_lexical_score,
    resolve_embedding_model_name,
)
from src.utils import discover_dataset_files

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
K_VALUES = [1, 3, 5, 10]
HYBRID_DENSE_WEIGHT = 1.0
HYBRID_SPARSE_WEIGHT = 0.3
RERANKER_TOP_N = 100  # Re-rank top-N results from hybrid
SKIP_RERANKER = False  # Set to False to enable reranker (slow on CPU)


# ---------------------------------------------------------------------------
# Device & Hardware Detection
# ---------------------------------------------------------------------------
def detect_device():
    """Auto-detect GPU availability and return device config."""
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        total_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))
        gpu_mem = total_bytes / (1024**3)
        use_fp16 = True
        batch_size = 32
        print(f"  GPU detected: {gpu_name} ({gpu_mem:.1f} GB)")
        print(f"  Using FP16: {use_fp16}, Batch size: {batch_size}")
    else:
        device = "cpu"
        use_fp16 = False
        batch_size = 4
        print("  No GPU detected. Running on CPU.")
        print(f"  Using FP16: {use_fp16}, Batch size: {batch_size}")

    return {
        "device": device,
        "use_fp16": use_fp16,
        "batch_size": batch_size,
    }


# ---------------------------------------------------------------------------
# Data Loading & Validation
# ---------------------------------------------------------------------------
def resolve_corpus_paths(
    corpus_path: Path | str | None = None,
    extracted_jsons_dir: Path | str | None = None,
) -> list[Path]:
    """Resolve one or more ``*_dataset.json`` Act datasets."""
    if corpus_path is not None:
        return discover_dataset_files(corpus_path)

    base_dir = (
        Path(extracted_jsons_dir)
        if extracted_jsons_dir is not None
        else Path(get_settings().EXTRACTED_JSONS_DIR)
    )
    return discover_dataset_files(base_dir)


def load_data(
    project_root: Path | None = None,
    *,
    corpus_path: Path | str | None = None,
    gold_path: Path | str | None = None,
    use_enriched_text: bool = True,
    extracted_jsons_dir: Path | str | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    """Load corpus, queries, and qrels from the project files without mutating gold data."""
    root = project_root or Path(__file__).resolve().parent.parent.parent
    corpus_files = resolve_corpus_paths(
        corpus_path=corpus_path,
        extracted_jsons_dir=extracted_jsons_dir,
    )

    corpus: dict[str, str] = {}
    for path in corpus_files:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for chunk in data.get("chunks", []):
            corpus[chunk["id"]] = (
                LegalChunkEmbedder.build_embedding_text(chunk)
                if use_enriched_text
                else chunk["text"]
            )
    print(f"  Corpus loaded: {len(corpus)} Provisions from {len(corpus_files)} Act dataset(s)")

    # --- Load Golden Dataset ---
    gold_ds_path = (
        Path(gold_path)
        if gold_path is not None
        else root / "src" / "evaluation" / "gold_dataset.json"
    )
    if not gold_ds_path.exists():
        raise FileNotFoundError(f"Golden dataset not found at {gold_ds_path}")

    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = collections.defaultdict(dict)
    skipped: list[str] = []

    with open(gold_ds_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)

    for item in gold_data:
        docid = item["relevant_part_in_doc"]

        # Validate that the document ID exists in the corpus (never mutate gold file)
        if docid not in corpus:
            skipped.append(docid)
            continue

        qid = f"q_{len(queries)}"
        queries[qid] = item["query"]
        qrels[qid][docid] = 1

    print(f"  Golden dataset loaded: {len(queries)} valid queries")

    if skipped:
        logger.warning(
            "%d gold queries had Provision IDs not found in corpus and were skipped in memory",
            len(skipped),
        )
        print(f"  WARNING: {len(skipped)} queries had Provision IDs not found in corpus (skipped in memory)")
        for uid in skipped[:5]:
            print(f"    - {uid}")
        if len(skipped) > 5:
            print(f"    ... and {len(skipped) - 5} more")

    return corpus, queries, qrels


class RetrievalEncoder(Protocol):
    """Abstract encoder interface matching BGEM3FlagModel.encode."""

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = ...,
        max_length: int = ...,
        return_dense: bool = ...,
        return_sparse: bool = ...,
        return_colbert_vecs: bool = ...,
    ) -> dict[str, Any]: ...


RerankFn = Callable[[str, list[str]], Sequence[float]]


def evaluate_retrieval(
    corpus: dict[str, str],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    encoder: RetrievalEncoder,
    *,
    reranker: RerankFn | None = None,
    k_values: Sequence[int] = K_VALUES,
    batch_size: int = 32,
    max_length: int = 512,
    hybrid_dense_weight: float = HYBRID_DENSE_WEIGHT,
    hybrid_sparse_weight: float = HYBRID_SPARSE_WEIGHT,
    reranker_top_n: int = RERANKER_TOP_N,
) -> dict[str, dict[str, float]]:
    """Run Dense, Sparse, Hybrid, and optional Reranker evaluation over an abstract encoder."""
    if not corpus or not queries:
        raise ValueError("Corpus and queries must be non-empty for evaluation.")
    if reranker_top_n <= 0:
        raise ValueError(f"reranker_top_n must be > 0, got {reranker_top_n}.")

    corpus_ids = list(corpus.keys())
    corpus_texts = [corpus[cid] for cid in corpus_ids]
    query_ids = list(queries.keys())
    query_texts = [queries[qid] for qid in query_ids]
    k_list = list(k_values)

    corpus_embeddings = encoder.encode(
        corpus_texts,
        batch_size=batch_size,
        max_length=max_length,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    query_embeddings = encoder.encode(
        query_texts,
        batch_size=batch_size,
        max_length=max_length,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    dense_q = np.asarray(query_embeddings["dense_vecs"], dtype=float)
    dense_c = np.asarray(corpus_embeddings["dense_vecs"], dtype=float)
    dense_scores_matrix = dense_q @ dense_c.T

    dense_run: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for q_idx, qid in enumerate(query_ids):
        for c_idx, cid in enumerate(corpus_ids):
            dense_run[qid][cid] = float(dense_scores_matrix[q_idx][c_idx])
    dense_metrics = compute_all_metrics(dense_run, qrels, k_list)

    sparse_run: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for q_idx, qid in enumerate(query_ids):
        q_weights = query_embeddings["lexical_weights"][q_idx]
        for c_idx, cid in enumerate(corpus_ids):
            c_weights = corpus_embeddings["lexical_weights"][c_idx]
            sparse_run[qid][cid] = compute_lexical_score(q_weights, c_weights)
    sparse_metrics = compute_all_metrics(sparse_run, qrels, k_list)

    hybrid_run: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for qid in query_ids:
        for cid in corpus_ids:
            hybrid_run[qid][cid] = (
                hybrid_dense_weight * dense_run[qid][cid]
                + hybrid_sparse_weight * sparse_run[qid][cid]
            )
    hybrid_metrics = compute_all_metrics(hybrid_run, qrels, k_list)

    results_data: dict[str, dict[str, float]] = {
        "dense": dense_metrics,
        "sparse": sparse_metrics,
        "hybrid": hybrid_metrics,
    }

    if reranker is not None:
        reranker_run: dict[str, dict[str, float]] = collections.defaultdict(dict)
        for qid in query_ids:
            sorted_docs = sorted(hybrid_run[qid].items(), key=lambda x: x[1], reverse=True)
            top_n_ids = [docid for docid, _ in sorted_docs[:reranker_top_n]]
            top_n_texts = [corpus[docid] for docid in top_n_ids]
            scores = reranker(queries[qid], top_n_texts)
            for docid, score in zip(top_n_ids, scores):
                reranker_run[qid][docid] = float(score)
        results_data["reranker"] = compute_all_metrics(reranker_run, qrels, k_list)

    return results_data


# ---------------------------------------------------------------------------
# Metrics Computation
# ---------------------------------------------------------------------------
def compute_all_metrics(run, qrels, k_values):
    """
    Compute Recall@K for each K in k_values, plus MRR@K and NDCG@K at max(k_values).

    For single-gold binary relevance, Recall@1 equals Top-1 Accuracy, so MRR and NDCG
    are only emitted at the largest cutoff (default K=10) to avoid redundant metrics.
    HitRate, MAP, and Precision are omitted for single-gold binary evaluation.

    Args:
        run: dict[qid -> dict[docid -> score]]
        qrels: dict[qid -> dict[docid -> relevance]]
        k_values: non-empty sequence of positive integer K cutoffs

    Returns:
        dict with metric names as keys and float values
    """
    k_list = sorted({int(k) for k in k_values})
    if not k_list or any(k <= 0 for k in k_list):
        raise ValueError(f"k_values must be a non-empty sequence of positive integers, got {list(k_values)!r}.")
    ranking_k = k_list[-1]

    metrics = {}
    recall_sums = {k: 0.0 for k in k_list}
    mrr_sum = 0.0
    ndcg_sum = 0.0
    num_queries = 0

    for qid, doc_scores in run.items():
        if qid not in qrels:
            continue

        num_queries += 1
        relevant_docs = {did for did, rel in qrels[qid].items() if rel > 0}
        num_relevant = len(relevant_docs)

        # Sort docs by score descending once per query
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        top_rank_docs = [docid for docid, _ in sorted_docs[:ranking_k]]

        # --- Recall@K ---
        for k in k_list:
            top_k_docs = top_rank_docs[:k]
            retrieved_relevant = len(set(top_k_docs) & relevant_docs)
            recall_sums[k] += (retrieved_relevant / num_relevant) if num_relevant > 0 else 0.0

        # --- MRR@ranking_k ---
        mrr = 0.0
        for rank, docid in enumerate(top_rank_docs, 1):
            if docid in relevant_docs:
                mrr = 1.0 / rank
                break
        mrr_sum += mrr

        # --- NDCG@ranking_k ---
        dcg = 0.0
        for rank, docid in enumerate(top_rank_docs, 1):
            rel = qrels[qid].get(docid, 0)
            dcg += (2**rel - 1) / np.log2(rank + 1)

        ideal_rels = sorted(qrels[qid].values(), reverse=True)
        idcg = 0.0
        for rank, rel in enumerate(ideal_rels[:ranking_k], 1):
            idcg += (2**rel - 1) / np.log2(rank + 1)

        ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0

    # Average over all queries
    n = max(num_queries, 1)
    for k in k_list:
        metrics[f"Recall@{k}"] = round(recall_sums[k] / n, 6)
    metrics[f"MRR@{ranking_k}"] = round(mrr_sum / n, 6)
    metrics[f"NDCG@{ranking_k}"] = round(ndcg_sum / n, 6)

    return metrics


# ---------------------------------------------------------------------------
# Reranker (Direct HuggingFace — bypasses FlagReranker crash)
# ---------------------------------------------------------------------------
def load_reranker(model_name, hw_config):
    """Load reranker model and tokenizer directly from HuggingFace."""
    device = hw_config["device"]
    print(f"  Loading reranker tokenizer and model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()

    if device == "cuda" and hw_config["use_fp16"]:
        model = model.half()

    model = model.to(device)
    return tokenizer, model


def rerank_pairs(tokenizer, model, query_text, doc_texts, hw_config, max_length=512):
    """
    Score query-document pairs using the reranker model directly.
    Returns a list of float scores aligned with doc_texts.
    """
    device = hw_config["device"]
    batch_size = hw_config["batch_size"]

    # Build sentence pairs
    pairs = [[query_text, doc] for doc in doc_texts]
    all_scores = []

    # Process in batches
    for start_idx in range(0, len(pairs), batch_size):
        batch_pairs = pairs[start_idx : start_idx + batch_size]
        queries_batch = [p[0] for p in batch_pairs]
        docs_batch = [p[1] for p in batch_pairs]

        with torch.no_grad():
            inputs = tokenizer(
                queries_batch,
                docs_batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)

            outputs = model(**inputs)
            # The reranker outputs logits; take the raw score
            scores = outputs.logits.view(-1).float().cpu().numpy()
            all_scores.extend(scores.tolist())

    return all_scores


# ---------------------------------------------------------------------------
# Baseline Comparison & Reporting
# ---------------------------------------------------------------------------
def load_baseline_results(baseline_path: Path | str) -> dict[str, dict[str, float]]:
    """Load and validate a baseline evaluation report JSON file."""
    path = Path(baseline_path)
    if not path.exists():
        raise FileNotFoundError(f"Baseline report not found at {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed baseline JSON in {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise TypeError(f"Malformed baseline report in {path}: expected a JSON object.")

    results = payload.get("results", payload)
    if not isinstance(results, dict) or not results:
        raise ValueError(
            f"Malformed baseline report in {path}: expected a non-empty 'results' mapping."
        )
    for method, metrics in results.items():
        if not isinstance(metrics, dict):
            raise TypeError(
                f"Malformed baseline report in {path}: metrics for method {method!r} must be an object."
            )
    return results


def compute_baseline_deltas(
    current_results: dict[str, dict[str, float]],
    baseline_results: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Compute signed metric deltas (current - baseline) across shared retrieval methods."""
    deltas: dict[str, dict[str, float]] = {}
    for method, current_metrics in current_results.items():
        if method not in baseline_results:
            continue
        base_metrics = baseline_results[method]
        method_deltas: dict[str, float] = {}
        for metric_key, current_val in current_metrics.items():
            if metric_key in base_metrics:
                method_deltas[metric_key] = round(float(current_val) - float(base_metrics[metric_key]), 6)
        if method_deltas:
            deltas[method] = method_deltas
    return deltas


def _print_section_table(
    title: str,
    section_data: dict[str, dict[str, float]],
    k_values: Sequence[int],
    method_labels: dict[str, str],
    *,
    signed: bool = False,
) -> None:
    """Print a compact summary metric or delta table for each retrieval method."""
    k_list = sorted({int(k) for k in k_values})
    if not k_list:
        return
    ranking_k = k_list[-1]
    columns: list[tuple[str, str]] = [
        (f"Recall@{k}", "Recall@1 (Top-1)" if k == 1 else f"Recall@{k}") for k in k_list
    ]
    columns.extend(
        [
            (f"MRR@{ranking_k}", f"MRR@{ranking_k}"),
            (f"NDCG@{ranking_k}", f"NDCG@{ranking_k}"),
        ]
    )

    print("\n" + "=" * 96)
    print(f"  {title}")
    print("=" * 96)

    header = f"{'Method':<22}"
    for _, col_label in columns:
        header += f" | {col_label:>{max(10, len(col_label))}}"
    print(f"\n  {header}")
    print(f"  {'-' * len(header)}")

    for method_key, method_metrics in section_data.items():
        label = method_labels.get(method_key, method_key.capitalize())
        row = f"  {label:<22}"
        for metric_key, col_label in columns:
            width = max(10, len(col_label))
            if signed:
                cell = f"{method_metrics[metric_key]:>+{width}.4f}" if metric_key in method_metrics else f"{'n/a':>{width}}"
            else:
                cell = f"{method_metrics.get(metric_key, 0.0):>{width}.4f}"
            row += f" | {cell}"
        print(row)


def _print_metric_tables(
    results_data: dict[str, dict[str, float]],
    k_values: Sequence[int],
    *,
    reranker_top_n: int,
    delta_vs_baseline: dict[str, dict[str, float]] | None = None,
) -> None:
    """Print formatted evaluation metrics and optional baseline delta tables."""
    method_labels = {
        "dense": "Dense",
        "sparse": "Sparse",
        "hybrid": "Hybrid",
        "reranker": f"Reranker (Top-{reranker_top_n})",
    }
    _print_section_table("FINAL EVALUATION REPORT", results_data, k_values, method_labels)
    if delta_vs_baseline:
        _print_section_table(
            "DELTA VS BASELINE (Current - Baseline)",
            delta_vs_baseline,
            k_values,
            method_labels,
            signed=True,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for BGE-M3 retrieval evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate BGE-M3 retrieval (Dense, Sparse, Hybrid, optional Reranker)."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Embedding model name or checkpoint path (defaults to Settings.EMBEDDING_MODEL).",
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="Path to an Act *_dataset.json or directory (defaults to Settings.EXTRACTED_JSONS_DIR).",
    )
    parser.add_argument(
        "--gold",
        default=None,
        help="Path to gold evaluation JSON file (defaults to src/evaluation/gold_dataset.json).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to write evaluation JSON report (defaults to src/evaluation/evaluation_results.json).",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Optional baseline evaluation JSON report to compute delta_vs_baseline.",
    )
    parser.add_argument(
        "--skip-reranker",
        "--no-rerank",
        action="store_true",
        dest="skip_reranker",
        help="Skip cross-encoder reranker evaluation.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=RERANKER_TOP_N,
        help=f"Number of Hybrid candidates to rerank (default: {RERANKER_TOP_N}).",
    )
    parser.add_argument(
        "--raw-text",
        action="store_true",
        help="Use raw Provision 'text' instead of LegalChunkEmbedder.build_embedding_text(provision).",
    )
    return parser


# ---------------------------------------------------------------------------
# Main Evaluation Pipeline
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parent.parent.parent
    eval_output_dir = project_root / "src" / "evaluation"
    embedding_model_name = resolve_embedding_model_name(args.model)
    use_enriched_text = not args.raw_text
    skip_reranker = args.skip_reranker or SKIP_RERANKER
    reranker_top_n = args.top_n
    if reranker_top_n <= 0:
        raise ValueError(f"reranker_top_n must be > 0, got {reranker_top_n}.")

    print("=" * 60)
    print("  BGE-M3 Retrieval Evaluation Pipeline")
    print("=" * 60)

    # --- Hardware Detection ---
    print("\n[1/6] Detecting hardware...")
    hw_config = detect_device()

    # --- Data Loading ---
    print("\n[2/6] Loading data...")
    try:
        corpus, queries, qrels = load_data(
            project_root,
            corpus_path=args.corpus,
            gold_path=args.gold,
            use_enriched_text=use_enriched_text,
        )
        baseline_results = load_baseline_results(args.baseline) if args.baseline else None
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(f"  ERROR: {exc}")
        sys.exit(1)

    if not queries:
        print("  ERROR: No valid evaluation queries matched the loaded corpus.")
        sys.exit(1)

    print(f"  Corpus size: {len(corpus)} Provisions (enriched_text={use_enriched_text})")
    print(f"  Query count: {len(queries)} queries")

    # --- Load Embedding Model ---
    print(f"\n[3/6] Loading BGE-M3 embedding model: {embedding_model_name}")
    model = LegalChunkEmbedder(
        model_name=embedding_model_name,
        device=hw_config["device"],
        batch_size=hw_config["batch_size"],
        show_progress=False,
    )

    # --- Optional Reranker ---
    reranker_fn: RerankFn | None = None
    if skip_reranker:
        print("\n[4/6] Reranker SKIPPED (--skip-reranker).")
    else:
        print(f"\n[4/6] Loading Reranker (top-{reranker_top_n} from Hybrid)...")
        reranker_tokenizer, reranker_model = load_reranker(RERANKER_MODEL_NAME, hw_config)

        def _rerank(query_text: str, doc_texts: list[str]) -> list[float]:
            return rerank_pairs(
                reranker_tokenizer,
                reranker_model,
                query_text,
                doc_texts,
                hw_config,
            )

        reranker_fn = _rerank

    # --- Evaluate Retrieval ---
    print("\n[5/6] Encoding and evaluating retrieval methods...")
    t_start = time.time()
    results_data = evaluate_retrieval(
        corpus,
        queries,
        qrels,
        model,
        reranker=reranker_fn,
        k_values=K_VALUES,
        batch_size=hw_config["batch_size"],
        max_length=512,
        hybrid_dense_weight=HYBRID_DENSE_WEIGHT,
        hybrid_sparse_weight=HYBRID_SPARSE_WEIGHT,
        reranker_top_n=reranker_top_n,
    )
    print(f"  Evaluation completed in {time.time() - t_start:.1f}s")

    # --- Baseline Comparison ---
    delta_vs_baseline: dict[str, dict[str, float]] | None = None
    if baseline_results is not None:
        delta_vs_baseline = compute_baseline_deltas(results_data, baseline_results)

    # --- Final Report & Save ---
    print("\n[6/6] Generating report...")
    all_results: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "embedding_model": embedding_model_name,
            "reranker_model": RERANKER_MODEL_NAME,
            "reranker_skipped": skip_reranker,
            "use_enriched_text": use_enriched_text,
            "device": hw_config["device"],
            "use_fp16": hw_config["use_fp16"],
            "batch_size": hw_config["batch_size"],
            "hybrid_dense_weight": HYBRID_DENSE_WEIGHT,
            "hybrid_sparse_weight": HYBRID_SPARSE_WEIGHT,
            "reranker_top_n": reranker_top_n,
            "corpus_size": len(corpus),
            "num_queries": len(queries),
            "k_values": K_VALUES,
        },
        "results": results_data,
    }
    if delta_vs_baseline is not None:
        all_results["config"]["baseline_report"] = str(args.baseline)
        all_results["delta_vs_baseline"] = delta_vs_baseline

    results_path = Path(args.output) if args.output else eval_output_dir / "evaluation_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"  Results saved to: {results_path}")

    _print_metric_tables(
        results_data,
        K_VALUES,
        reranker_top_n=reranker_top_n,
        delta_vs_baseline=delta_vs_baseline,
    )

    if skip_reranker:
        print("\n  NOTE: Reranker was skipped. Omit --skip-reranker to enable it.")

    print("\n" + "=" * 90)
    print("  Evaluation complete!")
    print("=" * 90)
    return all_results


if __name__ == "__main__":
    main()
