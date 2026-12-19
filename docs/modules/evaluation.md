# Evaluation Module (`src/evaluation/`)

This module benchmarks retrieval accuracy across embedding/reranking strategies and validates end-to-end grounded Legal QA Citations against golden datasets.

---

## 1. Retrieval Benchmark (`evaluate_bge_m3.py`)

**Purpose**: Computes Information Retrieval metrics (**Recall@K** at `K_VALUES = [1, 3, 5, 10]`, plus **MRR@K** and **NDCG@K** at `max(K_VALUES)`, default `K=10`) for **Dense**, **Sparse**, **Hybrid** (`HYBRID_DENSE_WEIGHT=1.0`, `HYBRID_SPARSE_WEIGHT=0.3`), and optional **Reranker** (`BAAI/bge-reranker-v2-m3`, top `RERANKER_TOP_N=100` from Hybrid) retrieval via `evaluate_retrieval()` and `compute_all_metrics()`. `Recall@1` is reported once and serves as Top-1 Accuracy.

**Workflow**:
1. **Loads Data (`load_data`)**: Discovers `*_dataset.json` Act corpora via `resolve_corpus_paths()` (defaulting to `Settings.EXTRACTED_JSONS_DIR`) and loads `src/evaluation/gold_dataset.json`, validating that every `relevant_part_in_doc` Provision ID exists in the corpus without mutating the gold file.
2. **Encodes**: Encodes queries and Provisions through `LegalChunkEmbedder` (using `LegalChunkEmbedder.build_embedding_text()` by default, or raw `Provision` `text` with `--raw-text`).
3. **Evaluates**:
   - **Dense** cosine similarity (`dense_vecs`).
   - **Sparse** lexical overlap (`compute_lexical_score` over `lexical_weights`).
   - **Hybrid** weighted sum (`1.0 * dense + 0.3 * sparse`).
   - **Reranker** [Optional]: Scores the top-N Hybrid candidates (`--top-n`, default `100`) using `BAAI/bge-reranker-v2-m3` unless `--skip-reranker` / `--no-rerank` is passed.
4. **Output & Baseline Deltas**: Prints a compact summary metric table (plus signed deltas if `--baseline` is supplied) with `Recall@1 (Top-1)`, `Recall@3`, `Recall@5`, `Recall@10`, `MRR@10`, and `NDCG@10`, and writes `timestamp`, `config`, `results`, and optional `delta_vs_baseline` to `src/evaluation/evaluation_results.json` (or `--output`).

**CLI Usage & Flags**:
```bash
python -m src.evaluation.evaluate_bge_m3 [OPTIONS]
```
- `--model`: Embedding model name or checkpoint path (defaults to `Settings.EMBEDDING_MODEL`, `BAAI/bge-m3`).
- `--corpus`: Path to an Act `*_dataset.json` or directory (defaults to `Settings.EXTRACTED_JSONS_DIR`).
- `--gold`: Path to gold evaluation JSON file (defaults to `src/evaluation/gold_dataset.json`).
- `--output`: Path to write the JSON report (defaults to `src/evaluation/evaluation_results.json`).
- `--baseline`: Optional baseline report JSON used to compute `delta_vs_baseline`.
- `--skip-reranker`, `--no-rerank`: Skip cross-encoder reranker evaluation.
- `--top-n`: Number of Hybrid candidates to rerank (default `100`).
- `--raw-text`: Evaluate raw Provision `text` instead of enriched `LegalChunkEmbedder.build_embedding_text()`.

---

## 2. End-to-End Legal QA Evaluation (`evaluate_legal_qa.py`)

**Purpose**: Evaluates full `RAGPipeline.answer()` output, exact Section/Subsection Citation grounding, and `VerificationLayer` pass rate against `src/evaluation/legal_qa_eval.json`.

**Scoring (`score_eval_case`)**:
- Runs `VerificationLayer.verify(answer, chunks=chunks)` (`verifier_valid`).
- Computes `sub_recall` (fraction of `expected_subsections` retrieved under `expected_section`).
- Requires every `expected_subsections` entry to be cited and zero `forbidden_subsections` to be cited in the generated answer.
- Prints per-case `[PASS]` / `[FAIL]` status, `sub_recall`, `cited`, `expected`, and `ungrounded` citations, followed by an overall pass summary.

**Usage**:
```bash
python -m src.evaluation.evaluate_legal_qa
```

---

## 3. Chart Generation (`plot_results.py`)

Reads `src/evaluation/evaluation_results.json` and generates charts in `src/evaluation/charts/` comparing all evaluated methods: a grouped bar chart for `Recall@K` (`recall_comparison.png`, labeling `K=1` as Top-1 Accuracy) and single-cutoff comparison bar charts at `max(k_values)` (default `K=10`) for `MRR` and `NDCG` (`mrr_comparison.png`, `ndcg_comparison.png`).

```bash
python -m src.evaluation.plot_results
```

---

## 4. Metrics Explained

When reviewing `evaluation_results.json`, the retrieval metrics measure:

- **MRR@10 (Mean Reciprocal Rank)**: Evaluates how high the *first* relevant Provision appears in the top-10 search results (`1.0` means the target Provision is always rank #1).
- **NDCG@10 (Normalized Discounted Cumulative Gain)**: Evaluates overall top-10 ranking quality, penalizing relevant Provisions placed lower in the list. Ready for graded/multi-gold relevance if `gold_dataset.json` is expanded beyond single-gold binary labels.
- **Recall@K (`K=1, 3, 5, 10`)**: Fraction of relevant Provisions retrieved in the top K results. For single-gold evaluation, `Recall@1` is identical to **Top-1 Accuracy**.

> **Removed for single-gold binary evaluation**: `HitRate@K` (identical to `Recall@K`), `MAP@K` (identical to `MRR@K`), `Precision@K` (capped at `1/K`), `K=7` (redundant intermediate cutoff), and duplicate `@1` ranking metrics.

---

## 5. Golden Datasets (`gold_dataset.json` & `legal_qa_eval.json`)

- **`gold_dataset.json`**: Retrieval ground truth mapping Nepali queries to exact Provision IDs:
```json
{
  "query": "कम्पनी संस्थापना गर्न चाहने व्यक्तिले प्रस्तावित नाम स्वीकृतिको लागि कहाँ र कसरी निवेदन दिनुपर्छ?",
  "relevant_part_in_doc": "company_act_2063-2063-ch2-sec4-sub1"
}
```
- **`legal_qa_eval.json`**: End-to-end Legal QA test cases specifying `id`, `query`, `expected_act_slug`, `expected_section`, `expected_subsections`, `forbidden_subsections`, and `notes` (covering Section 43 share transfer exceptions, Section 3 incorporation, and Section 13 private-to-public conversion).
